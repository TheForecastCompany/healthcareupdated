from __future__ import annotations
import os
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
import logging
from tensorflow.keras.models import Model as KerasModel

from .config import (
    CSV_PATH, FREQ, TARGET_COLUMNS, METRIC, N_SPLITS,
    MODEL_DIR, FORECAST_WEEKS
)
from .utils.data_prep import auto_format_csv, create_features_combined
from .core.cross_validation import time_series_cv_predict
from .core.meta_ensemble import run_meta_ensemble, select_best
from .utils.save_load import save_model, load_model
from .core.forecast import forecast_with_saved_models
from .core.build_models import build_best_models

# Model backends
from .models.xgboost_model import run_xgboost
from .models.lightgbm_model import run_lightgbm
from .models.sarimax_model import run_sarimax, run_arima
from .models.lstm_model import run_lstm
from .models.hybrid_model import run_hybrid_model

from .models.wrappers import (
    wrap_arima,
    wrap_sarimax,
    wrap_xgboost,
    wrap_lightgbm,
    wrap_lstm,
    wrap_meta,
    wrap_hybrid
)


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
    "ARIMA": wrap_arima,
    "SARIMAX": wrap_sarimax,
    "XGBoost": wrap_xgboost,
    "LightGBM": wrap_lightgbm,
    "LSTM": wrap_lstm,
    "Hybrid_XGB": lambda *a, **k: wrap_hybrid(*a, residual_model="xgb", **k),
    "Hybrid_LGBM": lambda *a, **k: wrap_hybrid(*a, residual_model="lgbm", **k),
    "Hybrid_LSTM": lambda *a, **k: wrap_hybrid(*a, residual_model="lstm", **k),
    "Meta-Ensemble": wrap_meta,   # ✅ new addition
}


def _train_for_target(
    df_numeric: pd.DataFrame,
    target: str,
    hybrid_residual_models: list[str] = ["xgb", "lgbm", "lstm"]
):
    import logging
    import os
    import numpy as np
    from sklearn.impute import SimpleImputer

    logging.info(f"\n=== START TRAINING TARGET: {target} ===")
    if target not in df_numeric.columns:
        raise ValueError(f"Target '{target}' not found in DataFrame columns")

    results, oof_by_model, model_objs, metrics_by_model = {}, {}, {}, {}

    # -----------------------------
    # Step 1: Feature generation
    # -----------------------------
    try:
        X_full, _, y_full, _, feature_names = create_features_combined(
            train_df=df_numeric,
            test_df=df_numeric.iloc[[-1]],
            targets=[target]
        )
        X_full = X_full.reindex(columns=feature_names, fill_value=np.nan)
        X_full = X_full.reindex(df_numeric.index)  # Align rows
        y_full = y_full[target].reindex(X_full.index)

        if X_full.isna().any().any():
            logging.warning(f"[{target}] NaNs detected in features, applying mean imputation")
            imputer = SimpleImputer(strategy="mean")
            X_full = pd.DataFrame(
                imputer.fit_transform(X_full),
                columns=X_full.columns,
                index=X_full.index
            )
    except Exception as e:
        logging.critical(f"[{target}] Feature generation failed: {e}", exc_info=True)
        raise RuntimeError(f"Feature generation failed for target '{target}'") from e

    other_targets = [col for col in df_numeric.columns if col in TARGET_COLUMNS and col != target]

    # -----------------------------
    # Step 2: Model loop
    # -----------------------------
    for name, fn in MODEL_FUNCS.items():
        if fn is None:
            continue
        try:
            logging.info(f"[{target}] Training model: {name}")

            # --- Hybrid models special handling ---
            if "Hybrid" in name:
                best_metrics, best_preds, best_model = None, None, None
                for residual_model in hybrid_residual_models:
                    try:
                        model_obj, preds, metrics = wrap_hybrid(
                            X_full, X_full, y_full, y_full,
                            feature_names, target, residual_model=residual_model
                        )
                        if metrics and (best_metrics is None or
                                        metrics.get(METRIC, -np.inf) > best_metrics.get(METRIC, -np.inf)):
                            best_metrics, best_preds, best_model = metrics, preds, model_obj
                    except Exception as e:
                        logging.error(f"[{target}] Hybrid residual '{residual_model}' failed: {e}", exc_info=True)

                if best_preds is None:
                    mean_val = float(y_full.mean() if np.isfinite(y_full.mean()) else 0.0)
                    best_preds = pd.Series(np.full(len(y_full), mean_val), index=y_full.index)
                    best_metrics = {}
                    logging.warning(f"[{target}] All hybrid residual models failed. Using mean fallback.")

                results[name] = (best_metrics, best_preds, [best_model])
                oof_by_model[name] = best_preds
                model_objs[name] = best_model
                metrics_by_model[name] = best_metrics
                continue

            # --- Meta-Ensemble uses wrapper like others ---
            if name == "Meta-Ensemble":
                try:
                    # Collect OOF preds from all non-meta models
                    base_preds = {
                        mname: mpreds
                        for mname, mpreds in oof_by_model.items()
                        if mname != "Meta-Ensemble"
                    }

                    if not base_preds:
                        raise RuntimeError(f"[{target}] No base model predictions available for Meta-Ensemble")

                    model_obj, preds, meta_info = fn(
                        X_full, X_full, y_full, y_full,
                        feature_names, target,
                        base_preds=base_preds
                    )

                    if preds is None or not np.all(np.isfinite(preds)):
                        mean_val = float(y_full.mean() if np.isfinite(y_full.mean()) else 0.0)
                        preds = pd.Series(np.full(len(y_full), mean_val), index=y_full.index)
                        meta_info = {}
                        logging.warning(f"[{target}] Meta-Ensemble predictions invalid, using mean fallback")

                    results[name] = (meta_info.get("metrics", {}), preds, [model_obj])
                    oof_by_model[name] = preds
                    model_objs[name] = model_obj
                    metrics_by_model[name] = meta_info.get("metrics", {})
                    continue
                except Exception as e:
                    logging.critical(f"[{target}] Meta-Ensemble failed: {e}", exc_info=True)
                    continue

            # --- Standard CV models ---
            model_input = pd.concat(
                [X_full, df_numeric[other_targets + [target]]] if other_targets else [X_full, df_numeric[[target]]],
                axis=1
            )
            avg_metrics, oof_pred, oof_true, models, _ = time_series_cv_predict(
                fn, model_input, features=feature_names, target=target,
                n_splits=N_SPLITS, return_splits=True
            )

            if oof_pred is None or not np.all(np.isfinite(oof_pred)):
                mean_val = float(y_full.mean() if np.isfinite(y_full.mean()) else 0.0)
                oof_pred = pd.Series(np.full(len(y_full), mean_val), index=y_full.index)
                logging.warning(f"[{target}] CV predictions invalid, using mean fallback")

            results[name] = (avg_metrics, oof_pred, models)
            oof_by_model[name] = oof_pred
            model_objs[name] = models[-1] if models else None
            metrics_by_model[name] = avg_metrics

        except Exception as e:
            logging.error(f"[{target}] Model '{name}' failed: {e}", exc_info=True)
            continue

    # -----------------------------
    # Step 3: Best model selection
    # -----------------------------
    try:
        best_name, (best_metrics, best_oof_series) = select_best(
            {k: (v[0], v[1]) for k, v in results.items() if v[1] is not None},
            METRIC
        )
    except Exception as e:
        logging.critical(f"[{target}] Best model selection failed: {e}", exc_info=True)
        raise RuntimeError(f"Best model selection failed for target '{target}'") from e

    best_model_obj = model_objs.get(best_name, None)
    if best_model_obj is None:
        logging.critical(f"[{target}] Selected best model '{best_name}' is None. Stopping training loop.")
        raise RuntimeError(f"Best model object is None for target '{target}'")

    # --- Save best model ---
    try:
        if 'keras' in str(type(best_model_obj)).lower() or 'sequential' in str(type(best_model_obj)).lower():
            keras_path = os.path.join(MODEL_DIR, f"{target}_best_model_keras")
            best_model_obj.save(keras_path, save_format='h5')
            logging.info(f"[{target}] Keras model saved to {keras_path}.h5")
        else:
            save_model(target, best_name, best_model_obj, feature_names)
            logging.info(f"[{target}] Non-Keras model saved to "
                         f"{os.path.join(MODEL_DIR, f'{target}_best_model.pkl')}")
    except Exception as e:
        logging.error(f"[{target}] Failed to save best model '{best_name}': {e}", exc_info=True)
        raise RuntimeError(f"Failed to save best model for target '{target}'") from e

    logging.info(f"[{target}] Training complete. Best model: {best_name}")
    logging.info(f"[{target}] Metrics: {best_metrics}")

    return (
        best_name, best_model_obj, best_oof_series,
        oof_by_model, model_objs, model_objs.get("Meta-Ensemble", None), best_metrics
    )


def _train_direct_tree_models(
    X_full: pd.DataFrame, 
    y_full: pd.Series, 
    horizon: int, 
    algo: str
):
    """
    Train a tree-based model for a specific forecast horizon using the new X/y setup.

    Args:
        X_full: Feature DataFrame (from create_features_combined)
        y_full: Target Series
        horizon: Forecast horizon (steps ahead)
        algo: 'XGBoost' or 'LightGBM'

    Returns:
        Trained model
    """
    try:
        if not isinstance(X_full, pd.DataFrame) or not isinstance(y_full, pd.Series):
            logging.error(f"Invalid input types: X={type(X_full)}, y={type(y_full)}")
            raise ValueError("X_full must be a DataFrame, y_full must be a Series")

        # Shift target for multi-step horizon
        y_h = y_full.shift(-horizon)
        valid_idx = y_h.dropna().index
        if len(valid_idx) == 0:
            logging.error(f"No valid rows for horizon {horizon}")
            raise ValueError(f"No valid rows for horizon {horizon}")

        X_h = X_full.loc[valid_idx]
        y_h = y_h.loc[valid_idx]

        # Initialize model
        if algo == "XGBoost" and XGBRegressor is not None:
            model = XGBRegressor(
                n_estimators=400,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.9,
                colsample_bytree=0.9,
                random_state=42,
                n_jobs=-1
            )
        elif algo == "LightGBM" and LGBMRegressor is not None:
            model = LGBMRegressor(
                n_estimators=600,
                num_leaves=64,
                learning_rate=0.05,
                subsample=0.9,
                colsample_bytree=0.9,
                random_state=42
            )
        else:
            logging.error(f"Direct multi-horizon not available for {algo}")
            raise RuntimeError(f"Direct multi-horizon not available for {algo}")

        # Fit model
        model.fit(X_h, y_h)
        logging.debug(f"Trained {algo} model for horizon {horizon}")
        return model

    except Exception as e:
        logging.error(f"Failed to train {algo} for horizon {horizon}: {e}")
        raise


def _direct_multi_horizon_forecast_tree(
    best_algo: str,
    df: pd.DataFrame,
    target: str,
    feature_names: list[str],
    n_steps: int
) -> pd.Series:
    """Generate multi-horizon forecasts using tree-based models with X/y from create_features_combined."""
    try:
        if not isinstance(df, pd.DataFrame):
            logging.error(f"Invalid df type: expected DataFrame, got {type(df)}")
            raise ValueError("df must be a pandas DataFrame")
        if not feature_names:
            logging.error(f"No feature names provided for {target}")
            raise ValueError("feature_names cannot be empty")

        # Generate features for full dataset
        X_full, _, y_full, _, valid_features = create_features_combined(
            df, df.iloc[[-1]], targets=TARGET_COLUMNS
        )
        X_full = X_full[feature_names]  # Ensure only requested features
        y_full = y_full[target].loc[X_full.index]

        # Last available row for prediction
        X_last = X_full.iloc[[-1]]

        preds = []
        for h in range(1, n_steps + 1):
            model_h = _train_direct_tree_models(X_full, y_full, horizon=h, algo=best_algo)
            pred_h = float(model_h.predict(X_last)[0])
            preds.append(pred_h)
            logging.debug(f"Forecast for {target}, horizon {h}: {pred_h}")

        # Build future index
        start = (
            df.index.max() + pd.Timedelta(weeks=1)
            if FREQ.upper().startswith("W")
            else pd.date_range(df.index.max(), periods=2, freq=FREQ)[1]
        )
        future_idx = pd.date_range(start=start, periods=n_steps, freq=FREQ)

        # Return forecast as series
        forecast = pd.Series(preds, index=future_idx, name=target).clip(lower=0)
        logging.debug(f"Multi-horizon forecast for {target}: {forecast}")
        return forecast

    except Exception as e:
        logging.error(f"Multi-horizon forecast failed for {target}: {e}")
        mean_value = float(df[target].mean()) if np.isfinite(df[target].mean()) else 0.0
        future_idx = pd.date_range(
            start=df.index.max() + pd.Timedelta(weeks=1),
            periods=n_steps,
            freq=FREQ
        )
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

        # Check for NaNs
        if df.isna().any().any():
            logging.warning("NaNs detected in loaded DataFrame, applying imputation")
            imputer = SimpleImputer(strategy='mean')
            df = pd.DataFrame(imputer.fit_transform(df), columns=df.columns, index=df.index)

        # ---- Drop unwanted features globally ----
        def drop_unwanted_features(df: pd.DataFrame) -> pd.DataFrame:
            return df.drop(columns=["exog_dow", "exog_is_weekend"], errors="ignore")

        df = drop_unwanted_features(df)

        # -------------------------------
        # Initialize containers
        # -------------------------------
        final_metrics = {}
        oof_predictions = {}
        trained_models = {}  # All models per target
        oof_preds_all = {}   # OOF predictions per target
        features_by_target = {}

        # Build unified feature matrix
        try:
            X_full, _, y_full_all, _, feature_names = create_features_combined(
                df, df.iloc[[-1]],
                targets=TARGET_COLUMNS,
            )
            logging.debug(f"Unified feature matrix: shape={X_full.shape}, columns={X_full.columns.tolist()}")
        except Exception as e:
            logging.error(f"Failed to create unified feature matrix: {e}")
            raise

        # -------------------------------
        # Train models for each target
        # -------------------------------
        for target in TARGET_COLUMNS:
            if target not in df.columns:
                logging.warning(f"Target '{target}' not found in DataFrame; skipping")
                continue

            logging.info(f"=== Starting training for target: {target} ===")
            try:
                # Combine features + all targets for _train_for_target
                combined_df = pd.concat([X_full, y_full_all], axis=1)

                # Train the target
                (
                    best_name,
                    best_model,
                    best_oof,
                    oof_by_model,
                    model_objs,
                    meta_model,
                    best_metrics
                ) = _train_for_target(combined_df, target)

                # --- Save model immediately ---
                if best_model is not None:
                    try:
                        save_path = save_model(target, best_name, best_model, feature_names)
                        logging.info(f"Saved model '{best_name}' for target '{target}' to {save_path}")
                    except Exception as e:
                        logging.error(f"Failed to save model '{best_name}' for target '{target}': {e}")
                else:
                    logging.warning(f"No best model object to save for target '{target}'")

                # Store metrics and OOF predictions
                final_metrics[target] = best_metrics
                oof_predictions[target] = (df[target].loc[best_oof.index], best_oof)
                features_by_target[target] = feature_names
                trained_models[target] = model_objs
                oof_preds_all[target] = oof_by_model

            except Exception as e:
                logging.error(f"Training failed for target '{target}': {e}", exc_info=True)
                logging.warning(f"Skipping target '{target}' due to failure")
                continue

        # -------------------------------
        # Build best_models dict (Meta-Ensemble aware)
        # -------------------------------
        try:
            best_models = build_best_models(trained_models, oof_preds_all)
        except Exception as e:
            logging.error(f"Failed to build best_models: {e}")
            best_models = {}

        # -------------------------------
        # Generate multi-target forecasts
        # -------------------------------
        try:

            forecast_df = forecast_with_saved_models(df)  # df is your base_df
            metrics_dict = {}  # metrics from previous OOF / evaluation can be kept separately

            logging.info(f"Forecast completed: \n{forecast_df.tail()}")
            # CSV is already saved inside forecast_with_saved_models
        except Exception as e:
            logging.error(f"Multi-target forecast failed: {e}")
            forecast_df = pd.DataFrame()
            metrics_dict = {}

        # -------------------------------
        # Log final metrics
        # -------------------------------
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
