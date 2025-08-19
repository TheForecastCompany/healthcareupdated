from __future__ import annotations
import os
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
import logging

from .config import (
    CSV_PATH, FREQ, TARGET_COLUMNS, METRIC, N_SPLITS,
    MODEL_DIR, FORECAST_WEEKS
)
from .utils.data_prep import auto_format_csv, create_features_combined
from .core.cross_validation import time_series_cv_predict
from .core.meta_ensemble import run_meta_ensemble, select_best
from .utils.save_load import save_model, load_model
from .core.forecast import predict_multi_target_next_n_weeks

# Model backends
from .models.xgboost_model import run_xgboost
from .models.lightgbm_model import run_lightgbm
from .models.sarimax_model import run_sarimax, run_arima
from .models.lstm_model import run_lstm
from .models.hybrid_model import run_hybrid_model

# Set up logging
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')

try:
    from xgboost import XGBRegressor
except Exception as e:
    logging.warning(f"Failed to import XGBRegressor: {e}")
    XGBRegressor = None

try:
    from lightgbm import LGBMRegressor
except Exception as e:
    logging.warning(f"Failed to import LGBMRegressor: {e}")
    LGBMRegressor = None

MODEL_FUNCS = {
    "XGBoost": run_xgboost if XGBRegressor is not None else None,
    "LightGBM": run_lightgbm if LGBMRegressor is not None else None,
    "SARIMAX": run_sarimax,
    # "ARIMA": run_arima,
    "LSTM": run_lstm,
    "Hybrid SARIMAX+XGB Residuals": run_hybrid_model,
}

def _train_for_target(df_numeric: pd.DataFrame, target: str):
    """Train models for a single target and select the best."""
    # Validate inputs
    if not isinstance(df_numeric, pd.DataFrame):
        logging.error(f"Invalid df_numeric type: expected DataFrame, got {type(df_numeric)}")
        raise ValueError("df_numeric must be a pandas DataFrame")
    if not isinstance(target, str):
        logging.error(f"Invalid target type: expected str, got {type(target)}")
        raise ValueError("target must be a string")
    if target not in df_numeric.columns:
        logging.error(f"Target {target} not found in df_numeric columns")
        raise ValueError(f"Target {target} not found in df_numeric columns")

    # Check for NaNs
    if df_numeric.isna().any().any():
        logging.warning(f"NaNs detected in df_numeric for {target}, applying imputation")
        imputer = SimpleImputer(strategy='mean')
        df_numeric = pd.DataFrame(imputer.fit_transform(df_numeric), columns=df_numeric.columns, index=df_numeric.index)

    results = {}
    oof_by_model = {}
    model_objs = {}
    metrics_by_model = {}

    logging.info(f"\n=== Training target: {target} ===")

    # Generate features for this target
    try:
        train_feat, _, feature_names = create_features_combined(
            df_numeric, df_numeric.iloc[[-1]],
            targets=TARGET_COLUMNS, all_numeric_cols=list(df_numeric.columns)
        )
        # Validate feature count (expected 112 from log)
        expected_features = 112
        if len(feature_names) != expected_features:
            logging.warning(f"Feature count mismatch for {target}: expected {expected_features}, got {len(feature_names)}")
        logging.debug(f"Features for {target}: {feature_names}")
    except Exception as e:
        logging.error(f"Feature generation failed for {target}: {e}")
        mean_value = float(df_numeric[target].mean()) if np.isfinite(df_numeric[target].mean()) else 0.0
        return None, None, pd.Series(np.full(len(df_numeric), mean_value), index=df_numeric.index), {}, {}, None, {}

    for name, fn in MODEL_FUNCS.items():
        if fn is None:
            logging.warning(f"Skipping {name} as it is not available")
            continue

        logging.info(f"\n--- Running model: {name} ---")
        try:
            metrics, oof_pred, oof_true, models, cv_splits = time_series_cv_predict(
                fn, df_numeric, features=feature_names, target=target,
                targets_all=TARGET_COLUMNS, n_splits=N_SPLITS,
                return_splits=True
            )

            # Debug: print fold ranges
            if cv_splits:
                for fold_num, (train_idx, val_idx) in enumerate(cv_splits, start=1):
                    train_start = df_numeric.index[train_idx[0]] if train_idx.size > 0 else None
                    train_end = df_numeric.index[train_idx[-1]] if train_idx.size > 0 else None
                    val_start = df_numeric.index[val_idx[0]] if val_idx.size > 0 else None
                    val_end = df_numeric.index[val_idx[-1]] if val_idx.size > 0 else None
                    logging.debug(
                        f"Fold {fold_num}: "
                        f"Train {train_start} → {train_end} ({len(train_idx)} rows) | "
                        f"Val {val_start} → {val_end} ({len(val_idx)} rows)"
                    )

            # Debug: print sample predictions
            debug_df = pd.DataFrame({
                "actual": oof_true.head(10),
                "predicted": oof_pred.head(10)
            })
            logging.debug(f"Sample predictions for {name}:\n{debug_df}")

            # Store results
            results[name] = (metrics, oof_pred, oof_true, models)
            oof_by_model[name] = oof_pred
            model_objs[name] = models[-1] if models else None
            metrics_by_model[name] = metrics
        except Exception as e:
            logging.error(f"Model {name} failed for {target}: {e}")
            mean_value = float(df_numeric[target].mean()) if np.isfinite(df_numeric[target].mean()) else 0.0
            results[name] = ({}, pd.Series(np.full(len(df_numeric), mean_value), index=df_numeric.index), None, [])
            oof_by_model[name] = pd.Series(np.full(len(df_numeric), mean_value), index=df_numeric.index)
            model_objs[name] = None
            metrics_by_model[name] = {}

    # Meta-Ensemble
    try:
        meta_metrics, meta_oof_pred, meta_model, _ = run_meta_ensemble(
            {k: v for k, (m, v, *_rest) in results.items()},
            next(iter(results.values()))[2]
        )
        results["Meta-Ensemble"] = (meta_metrics, meta_oof_pred, None, [meta_model])
        metrics_by_model["Meta-Ensemble"] = meta_metrics
        model_objs["Meta-Ensemble"] = meta_model
    except Exception as e:
        logging.error(f"Meta-Ensemble failed for {target}: {e}")
        mean_value = float(df_numeric[target].mean()) if np.isfinite(df_numeric[target].mean()) else 0.0
        results["Meta-Ensemble"] = ({}, pd.Series(np.full(len(df_numeric), mean_value), index=df_numeric.index), None, [])
        metrics_by_model["Meta-Ensemble"] = {}
        model_objs["Meta-Ensemble"] = None

    # Select best model
    try:
        best_name, (best_metrics, best_oof_series) = select_best(
            {k: (v[0], v[1]) for k, v in results.items()}, METRIC
        )
        logging.info(f"[{target}] Best model: {best_name}")
        for k, v in best_metrics.items():
            logging.info(f"[{target}] {k.upper()}: {v:.4f}")
    except Exception as e:
        logging.error(f"Best model selection failed for {target}: {e}")
        mean_value = float(df_numeric[target].mean()) if np.isfinite(df_numeric[target].mean()) else 0.0
        best_name, best_metrics, best_oof_series = "None", {}, pd.Series(np.full(len(df_numeric), mean_value), index=df_numeric.index)

    best_model_obj = model_objs.get(best_name, None)
    return (
        best_name,
        best_model_obj,
        best_oof_series,
        oof_by_model,
        model_objs,
        model_objs.get("Meta-Ensemble", None),
        best_metrics
    )

def _train_direct_tree_models(X: pd.DataFrame, y: pd.Series, horizon: int, algo: str):
    """Train a tree-based model for a specific forecast horizon."""
    try:
        if not isinstance(X, pd.DataFrame) or not isinstance(y, pd.Series):
            logging.error(f"Invalid input types: X={type(X)}, y={type(y)}")
            raise ValueError("X must be a DataFrame, y must be a Series")
        
        y_h = y.shift(-horizon)
        valid_idx = y_h.dropna().index
        if len(valid_idx) == 0:
            logging.error(f"No valid rows for horizon {horizon}")
            raise ValueError(f"No valid rows for horizon {horizon}")

        X_h = X.loc[valid_idx]
        y_h = y_h.loc[valid_idx]

        if algo == "XGBoost" and XGBRegressor is not None:
            model = XGBRegressor(
                n_estimators=400, max_depth=6, learning_rate=0.05,
                subsample=0.9, colsample_bytree=0.9, random_state=42, n_jobs=-1
            )
        elif algo == "LightGBM" and LGBMRegressor is not None:
            model = LGBMRegressor(
                n_estimators=600, num_leaves=64, learning_rate=0.05,
                subsample=0.9, colsample_bytree=0.9, random_state=42
            )
        else:
            logging.error(f"Direct multi-horizon not available for {algo}")
            raise RuntimeError(f"Direct multi-horizon not available for {algo}")

        model.fit(X_h, y_h)
        logging.debug(f"Trained {algo} model for horizon {horizon}")
        return model
    except Exception as e:
        logging.error(f"Failed to train {algo} for horizon {horizon}: {e}")
        raise

def _direct_multi_horizon_forecast_tree(best_algo: str, df: pd.DataFrame, target: str,
                                       feature_names: list[str], n_steps: int) -> pd.Series:
    """Generate multi-horizon forecasts using tree-based models."""
    try:
        if not isinstance(df, pd.DataFrame):
            logging.error(f"Invalid df type: expected DataFrame, got {type(df)}")
            raise ValueError("df must be a pandas DataFrame")
        if not feature_names:
            logging.error(f"No feature names provided for {target}")
            raise ValueError("feature_names cannot be empty")
        
        X_full, _, _ = create_features_combined(
            df, df.iloc[[-1]], targets=TARGET_COLUMNS, all_numeric_cols=list(df.columns)
        )
        y_full = df[target].loc[X_full.index]
        X_last = X_full.iloc[[-1]][feature_names]

        preds = []
        for h in range(1, n_steps + 1):
            m = _train_direct_tree_models(X_full[feature_names], y_full, h, best_algo)
            pred = float(m.predict(X_last)[0])
            preds.append(pred)
            logging.debug(f"Forecast for {target}, horizon {h}: {pred}")

        start = (df.index.max() + pd.Timedelta(weeks=1)
                 if FREQ.upper().startswith("W")
                 else pd.date_range(df.index.max(), periods=2, freq=FREQ)[1])
        future_idx = pd.date_range(start=start, periods=n_steps, freq=FREQ)
        forecast = pd.Series(preds, index=future_idx, name=target)
        forecast = forecast.clip(lower=0)  # Ensure non-negative ER admissions
        logging.debug(f"Multi-horizon forecast for {target}: {forecast}")
        return forecast
    except Exception as e:
        logging.error(f"Multi-horizon forecast failed for {target}: {e}")
        mean_value = float(df[target].mean()) if np.isfinite(df[target].mean()) else 0.0
        future_idx = pd.date_range(start=df.index.max() + pd.Timedelta(weeks=1), periods=n_steps, freq=FREQ)
        return pd.Series(np.full(n_steps, mean_value), index=future_idx, name=target)

def main():
    """Main function to run the ER admissions forecasting pipeline."""
    logging.info(f">>> Running main from: {__file__}")
    
    try:
        os.makedirs(MODEL_DIR, exist_ok=True)
        logging.info(f"Ensured MODEL_DIR exists: {MODEL_DIR}")

        # Load and preprocess data
        logging.info(f"Loading CSV: {CSV_PATH}")
        df = auto_format_csv(CSV_PATH, freq=FREQ).sort_index()
        if df.empty:
            logging.error("Loaded DataFrame is empty")
            raise ValueError("Loaded DataFrame is empty")
        logging.debug(f"Loaded DataFrame: shape={df.shape}, columns={df.columns.tolist()}")

        # Check for NaNs in df
        if df.isna().any().any():
            logging.warning("NaNs detected in loaded DataFrame, applying imputation")
            imputer = SimpleImputer(strategy='mean')
            df = pd.DataFrame(imputer.fit_transform(df), columns=df.columns, index=df.index)

        final_metrics = {}
        oof_predictions = {}
        best_models = {}
        features_by_target = {}
        meta_info = {}

        # Build unified feature matrix
        try:
            full_train, _, feature_names = create_features_combined(
                df, df.iloc[[-1]],
                targets=TARGET_COLUMNS, all_numeric_cols=list(df.columns)
            )
            # Validate feature count
            expected_features = 112
            if len(feature_names) != expected_features:
                logging.warning(f"Unified feature matrix: expected {expected_features} features, got {len(feature_names)}")
            for t in TARGET_COLUMNS:
                if t in df.columns:
                    full_train[t] = df[t].loc[full_train.index]
            logging.debug(f"Unified feature matrix: shape={full_train.shape}, columns={full_train.columns.tolist()}")
        except Exception as e:
            logging.error(f"Failed to create unified feature matrix: {e}")
            raise

        # Train models for each target
        for target in TARGET_COLUMNS:
            if target not in df.columns:
                logging.warning(f"Target '{target}' not found in DataFrame; skipping")
                continue

            try:
                (
                    best_name, best_model, best_oof,
                    oof_by_model, model_objs, meta_model,
                    best_metrics
                ) = _train_for_target(full_train, target)

                final_metrics[target] = best_metrics
                oof_predictions[target] = (
                    df[target].loc[best_oof.index],
                    best_oof
                )

                # Store features for this target
                features_by_target[target] = feature_names

                if best_model is not None:
                    save_model(target, best_name, best_model, feature_names)
                else:
                    logging.warning(f"No valid model for {target}, skipping save")

                best_models[target] = (best_name, best_model)
                if best_name == "Meta-Ensemble":
                    meta_info[target] = (
                        {m: model_objs[m] for m in oof_by_model if model_objs[m] is not None},
                        meta_model
                    )
            except Exception as e:
                logging.error(f"Training failed for {target}: {e}")
                continue

        # Generate multi-target forecasts
        try:
            forecast_df, metrics_dict = predict_multi_target_next_n_weeks(
                best_models=best_models,
                df_with_feats=full_train,
                base_df=df,
                features_by_target=features_by_target,
                n_weeks=FORECAST_WEEKS,
                meta_info=meta_info,
                oof_predictions=oof_predictions
            )

            out_path = os.path.join(MODEL_DIR, "next_forecasts_all_targets.csv")
            forecast_df.to_csv(out_path)
            logging.info("\nNext forecasts (all targets):")
            logging.info(f"{forecast_df}")
            logging.info(f"Saved combined forecasts to {out_path}")
        except Exception as e:
            logging.error(f"Forecasting failed: {e}")
            forecast_df = pd.DataFrame()
            metrics_dict = {}

        # Log final metrics
        try:
            logging.info("\n=== Final Validation Metrics ===")
            metrics_df = pd.DataFrame(final_metrics).T
            logging.info(f"{metrics_df}")

            if metrics_dict:
                logging.info("\n=== Additional Error Metrics from OOF ===")
                logging.info(f"{pd.DataFrame(metrics_dict).T}")
        except Exception as e:
            logging.error(f"Failed to log metrics: {e}")

    except Exception as e:
        logging.error(f"Main pipeline failed: {e}")
        raise

if __name__ == "__main__":
    main()