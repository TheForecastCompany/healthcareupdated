from __future__ import annotations
import os

# Force CPU usage to avoid MPS GPU issues - MUST be set before any TensorFlow imports
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_DISABLE_MKL'] = '1'

import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
import logging
import random
from tensorflow.keras.models import Model as KerasModel

# Explicitly disable GPU in TensorFlow
import tensorflow as tf
tf.config.set_visible_devices([], 'GPU')

from .config import (
    CSV_PATH, FREQ, TARGET_COLUMNS, METRIC, N_SPLITS,
    MODEL_DIR, FORECAST_WEEKS, LOOKBACK, FORCE_META_ENSEMBLE
)
from .utils.data_prep import auto_format_csv, create_features_combined
from .utils.retail_features_simple import create_retail_features_combined
from .core.cross_validation import time_series_cv_predict
from .core.meta_ensemble import run_meta_ensemble, select_best
from .utils.save_load import save_model, load_model
from .core.forecast import forecast_with_saved_models, forecast_with_confidence_intervals, update_features_consistent
from .core.build_models import build_best_models

# Model backends
from .models.xgboost_model import run_xgboost
from .models.lightgbm_model import run_lightgbm
from .models.sarimax_model import run_sarimax, run_arima
from .models.lstm_model import run_lstm
from .models.nbeats_model import run_nbeats
from .models.tcn_model import run_tcn
from .models.hybrid_model import run_hybrid_model

from .models.wrappers import (
    wrap_arima,
    wrap_sarimax,
    wrap_xgboost,
    wrap_lightgbm,
    wrap_lstm,
    wrap_nbeats,
    wrap_tcn,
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
    "N-BEATS": wrap_nbeats,
    "TCN": wrap_tcn,
    # Hybrid models temporarily disabled
    # "Hybrid-XGBoost": lambda train_X, test_X, y_train, y_test, features, target: wrap_hybrid(train_X, test_X, y_train, y_test, features, target, residual_model="xgb"),
    # "Hybrid-LightGBM": lambda train_X, test_X, y_train, y_test, features, target: wrap_hybrid(train_X, test_X, y_train, y_test, features, target, residual_model="lgbm"),
    # "Hybrid-LSTM": lambda train_X, test_X, y_train, y_test, features, target: wrap_hybrid(train_X, test_X, y_train, y_test, features, target, residual_model="lstm"),
    # "Hybrid-N-BEATS": lambda train_X, test_X, y_train, y_test, features, target: wrap_hybrid(train_X, test_X, y_train, y_test, features, target, residual_model="nbeats"),
    # "Hybrid-TCN": lambda train_X, test_X, y_train, y_test, features, target: wrap_hybrid(train_X, test_X, y_train, y_test, features, target, residual_model="tcn"),
    "Meta-Ensemble": wrap_meta,   # ✅ new addition
}


def _train_for_target(
    df_numeric: pd.DataFrame,
    target: str
):
    import logging
    import os
    import numpy as np
    from sklearn.impute import SimpleImputer

    logging.info(f"\n=== START TRAINING TARGET: {target} ===")
    if FORCE_META_ENSEMBLE:
        logging.info(f"[{target}] 🔧 FORCE_META_ENSEMBLE=True - Meta-Ensemble will be selected as final model")
    if target not in df_numeric.columns:
        raise ValueError(f"Target '{target}' not found in DataFrame columns")

    results, oof_by_model, model_objs, metrics_by_model = {}, {}, {}, {}

    # -----------------------------
    # Step 1: Feature generation
    # -----------------------------
    try:
        # TEMPORARY: Use all targets for feature generation to match existing models
        # TODO: Retrain models with fixed data leakage issue
        try:
            X_full, _, y_full, _, feature_names = create_retail_features_combined(
                train_df=df_numeric,
                test_df=df_numeric.iloc[[-1]],
                targets=TARGET_COLUMNS,  # Use all targets to match existing models
                max_lag=8,
                iterative=False
            )
        except Exception as e:
            logging.warning(f"Retail features failed for {target}, falling back to basic features: {e}")
            # Fallback to basic features
            X_full, _, y_full, _, feature_names = create_features_combined(
                train_df=df_numeric,
                test_df=df_numeric.iloc[[-1]],
                targets=TARGET_COLUMNS,  # Use all targets to match existing models
                max_lag=8,
                iterative=False
            )
        # CRITICAL: Remove duplicate columns before reindexing
        X_full = X_full.loc[:, ~X_full.columns.duplicated()]
        
        # Remove duplicates from feature_names as well
        feature_names = list(dict.fromkeys(feature_names))  # Preserves order while removing duplicates
        
        # CRITICAL FIX: Ensure feature_names only contains features that exist in X_full
        feature_names = [f for f in feature_names if f in X_full.columns]
        logging.info(f"[{target}] Final feature count: {len(feature_names)} features")
        
        X_full = X_full.reindex(columns=feature_names, fill_value=np.nan)
        X_full = X_full.reindex(df_numeric.index)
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



            # --- Meta-Ensemble ---
            if name == "Meta-Ensemble":
                try:
                    # Set meta-ensemble specific seed
                    meta_seed = hash("Meta-Ensemble" + target) % 10000
                    np.random.seed(meta_seed)
                    random.seed(meta_seed)
                    
                    base_preds = {mname: mpreds[1] for mname, mpreds in oof_by_model.items() if mname != "Meta-Ensemble"}
                    if not base_preds:
                        raise RuntimeError(f"[{target}] No base model predictions available for Meta-Ensemble")

                    metrics, meta_preds, meta_model, all_idx, aligned_preds = run_meta_ensemble(base_preds, y_full)

                    results[name] = (metrics, meta_preds, meta_model)
                    oof_by_model[name] = (y_full, meta_preds, aligned_preds)
                    model_objs[name] = meta_model
                    metrics_by_model[name] = metrics

                except Exception as e:
                    logging.critical(f"[{target}] Meta-Ensemble failed: {e}", exc_info=True)
                    continue

            # --- Standard CV models ---
            else:
                # Set model-specific random seed to ensure different training
                model_seed = hash(name + target) % 10000
                np.random.seed(model_seed)
                random.seed(model_seed)
                
                # TEMPORARY: Include other targets to match existing models
                # TODO: Retrain models with fixed data leakage issue
                model_input = pd.concat(
                    [X_full, df_numeric[other_targets + [target]]] if other_targets else [X_full, df_numeric[[target]]],
                    axis=1
                )
                
                logging.info(f"[{target}] Training {name} with {len(feature_names)} features + other targets (temporary)")
                logging.info(f"[{target}] Model input shape: {model_input.shape}, target shape: {y_full.shape}")
                
                # Validate sample sizes match
                if len(model_input) != len(y_full):
                    logging.error(f"[{target}] Sample size mismatch: model_input={len(model_input)}, y_full={len(y_full)}")
                    raise ValueError(f"Sample size mismatch: model_input={len(model_input)}, y_full={len(y_full)}")
                
                avg_metrics, oof_pred, oof_true, models, _ = time_series_cv_predict(
                    fn, model_input, features=feature_names, target=target,
                    n_splits=N_SPLITS, return_splits=True
                )

                if oof_pred is None or not np.all(np.isfinite(oof_pred)):
                    mean_val = float(y_full.mean() if np.isfinite(y_full.mean()) else 0.0)
                    oof_pred = pd.Series(np.full(len(y_full), mean_val), index=y_full.index)
                    logging.warning(f"[{target}] CV predictions invalid, using mean fallback")

                results[name] = (avg_metrics, oof_pred, models[-1] if models else None)
                oof_by_model[name] = (y_full, oof_pred)
                model_objs[name] = models[-1] if models else None
                metrics_by_model[name] = avg_metrics

        except Exception as e:
            logging.error(f"[{target}] Model '{name}' failed: {e}", exc_info=True)
            continue

    # -----------------------------
    # Step 3: Best model selection
    # -----------------------------
    try:
        # Standardize results into dict format expected by select_best
        standardized_results = {}
        for k, v in results.items():
            metrics, oof_pred, model_obj = v[:3]  # safe even if v has extra elements
            aligned_preds = None
            if k in oof_by_model and len(oof_by_model[k]) > 2:
                aligned_preds = oof_by_model[k][2]
            standardized_results[k] = {
                "metrics": metrics,
                "oof_pred": oof_pred,
                "model_obj": model_obj,
                "aligned_preds": aligned_preds
            }

        # Force meta-ensemble selection if configured and available
        if FORCE_META_ENSEMBLE and "Meta-Ensemble" in standardized_results:
            logging.info(f"[{target}] Forcing Meta-Ensemble selection (FORCE_META_ENSEMBLE=True)")
            best_name = "Meta-Ensemble"
            best_result = standardized_results["Meta-Ensemble"]
        elif FORCE_META_ENSEMBLE and "Meta-Ensemble" not in standardized_results:
            logging.error(f"[{target}] FORCE_META_ENSEMBLE=True but Meta-Ensemble not available!")
            raise RuntimeError(f"Meta-Ensemble required but not available for target '{target}'")
        else:
            logging.info(f"[{target}] Using standard model selection (FORCE_META_ENSEMBLE=False)")
            best_name, best_result = select_best(standardized_results, target)
        best_metrics = best_result.get("metrics", {})
        best_oof_series = best_result.get("oof_pred", None)
        best_model_obj = best_result.get("model_obj", None)
        aligned_preds = best_result.get("aligned_preds", None)  # Always safe
    except Exception as e:
        logging.critical(f"[{target}] Best model selection failed: {e}", exc_info=True)
        raise RuntimeError(f"Best model selection failed for target '{target}'") from e

    if best_model_obj is None:
        logging.critical(f"[{target}] Selected best model '{best_name}' is None. Stopping training loop.")
        raise RuntimeError(f"Best model object is None for target '{target}'")

    # --- Save best model ---
    try:
        # Always use the save_model function for consistent saving
        save_model(target, best_name, best_model_obj, feature_names)
        logging.info(f"[{target}] Model saved successfully")
    except Exception as e:
        logging.error(f"[{target}] Failed to save best model '{best_name}': {e}", exc_info=True)
        raise RuntimeError(f"Failed to save best model for target '{target}'") from e
    
    # Clear TensorFlow session after each target to prevent cross-contamination
    import tensorflow as tf
    tf.keras.backend.clear_session()

    logging.info(f"[{target}] Training complete. Best model: {best_name}")
    if FORCE_META_ENSEMBLE and best_name == "Meta-Ensemble":
        logging.info(f"[{target}] ✅ Meta-Ensemble selected as final model (FORCE_META_ENSEMBLE=True)")
    logging.info(f"[{target}] Metrics: {best_metrics}")

    # -----------------------------
    # Return all info, aligned_preds included safely
    # -----------------------------
    return (
        best_name, best_model_obj, best_oof_series,
        oof_by_model, model_objs, model_objs.get("Meta-Ensemble", None),
        best_metrics, aligned_preds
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
        X_full, _, y_full, _, valid_features = create_retail_features_combined(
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
            df.index.max() + pd.Timedelta(days=1)
            if FREQ.upper().startswith("D")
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
            start=df.index.max() + pd.Timedelta(days=1),
            periods=n_steps,
            freq=FREQ
        )
        return pd.Series(np.full(n_steps, mean_value), index=future_idx, name=target)

def main():
    """Main function to run the ER admissions forecasting pipeline."""
    import os
    import logging
    import pandas as pd
    import numpy as np
    from sklearn.impute import SimpleImputer
    import tensorflow as tf

    # Clear any existing TensorFlow graph state to prevent corruption
    tf.keras.backend.clear_session()

    logging.info(f">>> Running main from: {__file__}")

    # -------------------------------
    # Helpers
    # -------------------------------
    def infer_model_features(model, all_features):
        """
        Best-effort extraction of the feature *names* a model was trained on.
        Falls back to narrowing by count if names are unavailable.
        """
        # FIXED: Handle ARIMA/SARIMAX models specially
        if hasattr(model, "exog_names"):
            exog_names = getattr(model, "exog_names", [])
            if exog_names:
                return list(exog_names)
        
        # Many sklearn models expose the exact names:
        names = getattr(model, "feature_names_in_", None)
        if names is not None:
            return list(names)

        # Some wrappers store names on a nested attribute (common with xgboost/lightgbm wrappers)
        for attr in ("_Booster", "booster_", "lgbm_model_", "regressor_"):
            sub = getattr(model, attr, None)
            if sub is not None:
                sub_names = getattr(sub, "feature_names_in_", None)
                if sub_names is not None:
                    return list(sub_names)

        # Keras models typically don't store names; they only store shapes.
        # We'll try to honor n_features_in_ if present (sklearn-compatible wrappers).
        n = getattr(model, "n_features_in_", None)
        if isinstance(n, (int, np.integer)) and n > 0:
            # Take the first n from all_features to preserve original order
            return list(all_features)[: int(n)]

        # Final fallback: return the full list (not ideal, but prevents crashes).
        return list(all_features)

    def build_feature_value(col: str, df: pd.DataFrame, date: pd.Timestamp):
        """Return a safe value for a feature column on the next timestamp."""
        if col in df.columns:
            return df[col].iloc[-1]
        # Calendar/exogenous generators
        if col == "exog_week":
            return date.isocalendar().week
        if col == "exog_month":
            return date.month
        if col == "exog_quarter":
            return (date.month - 1) // 3 + 1
        if col == "exog_year":
            return date.year
        if col == "exog_dow":
            return date.dayofweek
        if col == "exog_is_weekend":
            return 1 if date.dayofweek >= 5 else 0
        if col == "is_holiday":
            # If you have a holiday calendar, call it here; default to 0
            return 0
        # Fallback: NaN (your forecast code zero-fills NaNs per-column before predict)
        return np.nan

    try:
        os.makedirs(MODEL_DIR, exist_ok=True)
        logging.info(f"Ensured MODEL_DIR exists: {MODEL_DIR}")

        # -------------------------------
        # Load and preprocess data
        # -------------------------------
        logging.info(f"Loading CSV: {CSV_PATH}")
        
        # Load Scott Admission Data with proper handling of comma-separated numbers
        df = pd.read_csv(CSV_PATH)
        
        # Clean column names
        df.columns = [c.strip() for c in df.columns]
        
        # Filter out summary rows (rows with "Totals" in Month column or Date column)
        df = df[(df['Month'] != 'Totals') & (df['Date'] != 'Totals')].copy()
        
        # Convert Date column to datetime and filter out invalid dates
        df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
        
        # Remove rows with invalid dates (NaT - Not a Time)
        initial_rows = len(df)
        df = df.dropna(subset=['Date']).copy()
        removed_rows = initial_rows - len(df)
        
        if removed_rows > 0:
            logging.warning(f"Removed {removed_rows} rows with invalid dates")
        logging.info(f"After date validation: {len(df)} valid rows remaining")
        
        # Set Date as index
        df = df.set_index('Date')
        
        # Check for duplicate dates and remove them
        if df.index.duplicated().any():
            duplicate_count = df.index.duplicated().sum()
            logging.warning(f"Found {duplicate_count} duplicate dates, keeping first occurrence")
            df = df[~df.index.duplicated(keep='first')]
        
        # Sort by date to ensure proper time series order
        df = df.sort_index()
        
        logging.info(f"Final dataset: {len(df)} rows from {df.index.min()} to {df.index.max()}")
        
        # Clean numeric columns by removing commas and converting to numeric
        numeric_columns = ['Total Encounters', 'Total Discharges', 'Total Admissions', 
                          'Total Inpatient Admissions', 'Total OBV', 'Total LBBS', 
                          'Total Other Dispos', 'Med Boarding Minutes', 'Total ED Boarders',
                          'Med LOS (D/C)', 'Med LOS (ADM)', 'Med LOS (OBV)', 'Med LOS- ALL',
                          'Med Arrival To Rm', 'Avg Arrival To Rm', 'Med Arrival to Provider',
                          'Avg Arrival To Vitals', 'Avg Arrival To Triage Complete',
                          'Med Rm To Provider', 'Med Dispo to Depart (D/C)', 'Med Dispo to Bed Req',
                          'Med Dispo to Bed Assigned', 'Med Bed Assign to Depart', 'Med Arrival To DTA',
                          'Med Dispo to Depart (ADM)', 'Total Dispo to Exit Min above 90 (ADM)']
        
        for col in numeric_columns:
            if col in df.columns:
                df[col] = df[col].astype(str).str.replace(',', '').str.replace('"', '')
                df[col] = pd.to_numeric(df[col], errors='coerce')
        
        # Clean percentage columns by removing % symbol and converting to numeric
        percentage_columns = ['Pct LBBS', 'Pct LWTC', '% ED Arrivals Boarding Time > EDBA',
                             '% ED Arrivals ED LOS (DC) > EDBA', '% ED Arrivals ED LOS (ADM) > EDBA',
                             '% Boarders > 90 Minutes']
        
        for col in percentage_columns:
            if col in df.columns:
                # Remove % symbol and convert to numeric, then divide by 100 to get decimal
                df[col] = df[col].astype(str).str.replace('%', '').str.replace(',', '')
                df[col] = pd.to_numeric(df[col], errors='coerce') / 100.0
                logging.debug(f"Converted {col} from percentage to decimal: {df[col].head(3).tolist()}")
        
        # Clean any remaining data corruption (very long concatenated strings)
        for col in df.columns:
            if df[col].dtype == 'object':
                # Check for very long strings that might be data corruption
                long_string_mask = df[col].astype(str).str.len() > 100
                if long_string_mask.any():
                    logging.warning(f"Found {long_string_mask.sum()} corrupted values in {col}, replacing with NaN")
                    df.loc[long_string_mask, col] = np.nan
        
        # Sort by date
        df = df.sort_index()
        
        if df.empty:
            logging.error("Loaded DataFrame is empty")
            raise ValueError("Loaded DataFrame is empty")
        logging.debug(f"Loaded DataFrame: shape={df.shape}, columns={df.columns.tolist()}")

        # Impute NaNs and handle infinity values
        if df.isna().any().any() or np.isinf(df.select_dtypes(include=[np.number])).any().any():
            logging.warning("NaNs or infinity values detected in DataFrame, applying cleaning and imputation")
            
            # Replace infinity values with NaN first
            df = df.replace([np.inf, -np.inf], np.nan)
            
            # Apply mean imputation
            imputer = SimpleImputer(strategy="mean")
            df = pd.DataFrame(imputer.fit_transform(df), columns=df.columns, index=df.index)

        # Drop unwanted features (we may re-create calendar features dynamically)
        df = df.drop(columns=["exog_dow", "exog_is_weekend"], errors="ignore")

        # -------------------------------
        # Feature engineering (training view)
        # -------------------------------
        # FIXED: Use proper train/test split for feature engineering
        train_size = int(len(df) * 0.8)  # Use 80% for training
        train_df = df.iloc[:train_size]
        test_df = df.iloc[train_size:]
        
        logging.info(f"Train/test split: train={len(train_df)}, test={len(test_df)}")

        try:
            X_train, X_test, y_train, y_test, feature_names = create_retail_features_combined(
                train_df, test_df, targets=TARGET_COLUMNS, max_lag=8, iterative=False
            )
        except Exception as e:
            logging.warning(f"Retail features failed for main training, falling back to basic features: {e}")
            # Fallback to basic features
            X_train, X_test, y_train, y_test, feature_names = create_features_combined(
                train_df, test_df, targets=TARGET_COLUMNS, max_lag=8, iterative=False
            )
        logging.debug(f"Feature matrices: X_train={X_train.shape}, X_test={X_test.shape}")
        logging.debug(f"All features: {feature_names}")

        # -------------------------------
        # Train or load models per target
        # -------------------------------
        model_store = {}
        features_store = {}         # per-target feature list for the *best* model
        meta_base_features = {}     # per-target per-base-model feature lists (for meta)

        # Prepare training data for _train_for_target
        full_train_data = pd.concat([X_train, y_train], axis=1)
        
        # Store metrics for each target
        all_metrics = {}

        for target in TARGET_COLUMNS:
            try:
                logging.info(f"Training models for target: {target}")
                
                best_name, best_model, best_oof, oof_by_model, model_objs, meta_model, best_metrics, aligned_preds = _train_for_target(
                    full_train_data, target
                )
                
                # Store metrics for this target
                all_metrics[target] = {
                    'best_model': best_name,
                    'metrics': best_metrics,
                    'all_models': oof_by_model
                }

                # FIXED: Store features correctly for each model type
                if meta_model is not None:
                    # Meta-ensemble path
                    base_feats_map = {}
                    
                    for base_name, base_model in model_objs.items():
                        if base_model is None:
                            logging.warning(f"[{target}] Base model '{base_name}' is None")
                            base_feats_map[base_name] = feature_names  # Use all features as fallback
                            continue
                            
                        # FIXED: Handle different model types properly
                        if base_name.upper() in ["ARIMA", "SARIMAX"]:
                            # For ARIMA/SARIMAX, use only exogenous features
                            exog_features = [f for f in feature_names 
                                           if f.startswith("exog_") or "holiday" in f.lower()]
                            base_feats_map[base_name] = exog_features
                            logging.debug(f"[{target}] {base_name} using {len(exog_features)} exog features")
                        else:
                            # For other models, infer from the model
                            base_features = infer_model_features(base_model, feature_names)
                            base_feats_map[base_name] = base_features
                            logging.debug(f"[{target}] {base_name} using {len(base_features)} features")

                    model_store[target] = {
                        "meta_model": meta_model,
                        "base_models": model_objs,
                        "base_features": base_feats_map,
                    }
                    meta_base_features[target] = base_feats_map

                    # Meta-model features (for stacking input)
                    meta_features = infer_model_features(meta_model, feature_names)
                    features_store[target] = meta_features
                    
                    logging.info(f"[{target}] Meta-ensemble stored with {len(model_objs)} base models")
                    
                else:
                    # Single/best model path
                    if best_model is None:
                        logging.error(f"[{target}] Best model is None, skipping")
                        continue
                        
                    model_store[target] = best_model
                    
                    # FIXED: Handle different single model types
                    if best_name.upper() in ["ARIMA", "SARIMAX"]:
                        exog_features = [f for f in feature_names 
                                       if f.startswith("exog_") or "holiday" in f.lower()]
                        features_store[target] = exog_features
                    else:
                        best_features = infer_model_features(best_model, feature_names)
                        features_store[target] = best_features
                    
                    logging.info(f"[{target}] Single model '{best_name}' stored")

                logging.info(f"[{target}] Using {len(features_store[target])} features for forecasting")
                
            except Exception as e:
                logging.error(f"Training failed for '{target}': {e}")
                # FIXED: Add fallback model to prevent total failure
                logging.warning(f"[{target}] Creating fallback mean model")
                
                class MeanModel:
                    def __init__(self, mean_value):
                        self.mean_value = mean_value
                        self.n_features_in_ = len(feature_names)
                    
                    def predict(self, X):
                        return np.full(len(X), self.mean_value)
                
                fallback_model = MeanModel(train_df[target].mean())
                model_store[target] = fallback_model
                features_store[target] = feature_names[:5]  # Use first 5 features
                continue

        # Check if we have any valid models
        if not model_store:
            raise ValueError("No models were successfully trained")

        logging.info(f"Successfully trained models for targets: {list(model_store.keys())}")

        # -------------------------------
        # FIXED: Use the consistent feature update function for forecasting
        # -------------------------------
        next_date = df.index[-1] + pd.Timedelta(days=1)  # Daily data
        X_next = pd.DataFrame(index=[next_date])

        # Use the fixed consistent feature generation
        X_next = update_features_consistent(df, X_next, TARGET_COLUMNS, max_lag=8)

        # Use FORECAST_WEEKS from config (now represents days for daily data)

        # -------------------------------
        # Forecast with confidence intervals
        # -------------------------------
        try:
            logging.info("Starting multi-target forecasting with confidence intervals...")
            
            forecast_df, lower_bound_df, upper_bound_df = forecast_with_confidence_intervals(
                base_df=df,
                model_store=model_store,
                features_store=features_store,
                X_next=X_next,
                FORECAST_WEEKS=FORECAST_WEEKS,
                TARGET_COLUMNS=TARGET_COLUMNS,
                max_lag=8,
                LOOKBACK=LOOKBACK,
                confidence_level=0.95
            )
            
            if forecast_df.empty:
                logging.error("Forecast returned empty DataFrame")
            else:
                logging.info(f"Forecast completed: \n{forecast_df}")
                logging.info(f"Confidence intervals calculated for {len(forecast_df)} days")
                
                # Save forecasts and confidence intervals to CSV
                forecast_path = os.path.join(MODEL_DIR, "forecast_results.csv")
                lower_bound_path = os.path.join(MODEL_DIR, "forecast_lower_bounds.csv")
                upper_bound_path = os.path.join(MODEL_DIR, "forecast_upper_bounds.csv")
                
                forecast_df.to_csv(forecast_path)
                lower_bound_df.to_csv(lower_bound_path)
                upper_bound_df.to_csv(upper_bound_path)
                
                logging.info(f"Forecast saved to: {forecast_path}")
                logging.info(f"Lower bounds saved to: {lower_bound_path}")
                logging.info(f"Upper bounds saved to: {upper_bound_path}")
                
        except Exception as e:
            logging.error(f"Multi-target forecast with confidence intervals failed: {e}")
            logging.error(f"Error details: {str(e)}")
            
            # Create dummy forecast as fallback
            logging.warning("Creating fallback forecast with mean values")
            dates = pd.date_range(start=next_date, periods=FORECAST_WEEKS, freq='D')  # Daily frequency
            fallback_data = {}
            fallback_lower = {}
            fallback_upper = {}
            
            for target in TARGET_COLUMNS:
                if target in df.columns:
                    mean_val = df[target].mean()
                    fallback_data[target] = [mean_val] * FORECAST_WEEKS
                    fallback_lower[target] = [mean_val * 0.9] * FORECAST_WEEKS
                    fallback_upper[target] = [mean_val * 1.1] * FORECAST_WEEKS
                else:
                    fallback_data[target] = [0.0] * FORECAST_WEEKS
                    fallback_lower[target] = [0.0] * FORECAST_WEEKS
                    fallback_upper[target] = [0.0] * FORECAST_WEEKS
            
            forecast_df = pd.DataFrame(fallback_data, index=dates)
            lower_bound_df = pd.DataFrame(fallback_lower, index=dates)
            upper_bound_df = pd.DataFrame(fallback_upper, index=dates)

        # -------------------------------
        # Log final metrics and error metrics
        # -------------------------------
        try:
            logging.info("\n" + "="*80)
            logging.info("FINAL TRAINING METRICS AND ERROR ANALYSIS")
            logging.info("="*80)
            
            if model_store:
                logging.info(f"Trained models: {list(model_store.keys())}")
                for target, model_obj in model_store.items():
                    if isinstance(model_obj, dict) and "base_models" in model_obj:
                        logging.info(f"  {target}: Meta-ensemble with {len(model_obj['base_models'])} base models")
                    else:
                        logging.info(f"  {target}: Single model ({type(model_obj).__name__})")
            
            # Display detailed error metrics for each target
            if all_metrics:
                logging.info("\n" + "-"*60)
                logging.info("DETAILED ERROR METRICS BY TARGET")
                logging.info("-"*60)
                
                for target, target_data in all_metrics.items():
                    best_model = target_data['best_model']
                    metrics = target_data['metrics']
                    all_models = target_data['all_models']
                    
                    logging.info(f"\n📊 {target.upper()} - Best Model: {best_model}")
                    logging.info("-" * 40)
                    
                    # Display best model metrics
                    if metrics:
                        logging.info("🎯 Best Model Performance:")
                        for metric_name, value in metrics.items():
                            if isinstance(value, (int, float)):
                                if metric_name.lower() in ['r2', 'corr']:
                                    logging.info(f"   {metric_name.upper()}: {value:.4f}")
                                elif metric_name.lower() in ['mape']:
                                    logging.info(f"   {metric_name.upper()}: {value:.2f}%")
                                else:
                                    logging.info(f"   {metric_name.upper()}: {value:.4f}")
                    
                    # Display all model comparison
                    if all_models:
                        logging.info("\n📈 All Models Comparison:")
                        model_performance = []
                        for model_name, model_data in all_models.items():
                            # Handle both 2-tuple and 3-tuple formats
                            if len(model_data) == 2:
                                y_true, y_pred = model_data
                            elif len(model_data) == 3:
                                y_true, y_pred, _ = model_data
                            else:
                                logging.warning(f"   {model_name}: Unexpected data format, skipping")
                                continue
                            if y_true is not None and y_pred is not None:
                                try:
                                    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
                                    import numpy as np
                                    
                                    # Calculate metrics
                                    mae = mean_absolute_error(y_true, y_pred)
                                    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
                                    r2 = r2_score(y_true, y_pred)
                                    
                                    # Calculate MAPE (avoid division by zero)
                                    mape = np.mean(np.abs((y_true - y_pred) / np.where(y_true != 0, y_true, 1))) * 100
                                    
                                    model_performance.append({
                                        'model': model_name,
                                        'mae': mae,
                                        'rmse': rmse,
                                        'r2': r2,
                                        'mape': mape
                                    })
                                except Exception as e:
                                    logging.warning(f"   {model_name}: Could not calculate metrics - {e}")
                        
                        # Sort by R² score (descending)
                        model_performance.sort(key=lambda x: x['r2'], reverse=True)
                        
                        for i, perf in enumerate(model_performance):
                            rank = "🥇" if i == 0 else "🥈" if i == 1 else "🥉" if i == 2 else f"{i+1}."
                            logging.info(f"   {rank} {perf['model']:<15} | R²: {perf['r2']:6.4f} | MAE: {perf['mae']:7.2f} | RMSE: {perf['rmse']:7.2f} | MAPE: {perf['mape']:6.2f}%")
            
            # Display forecast summary with confidence intervals
            if forecast_df is not None and not forecast_df.empty:
                logging.info("\n" + "-"*60)
                logging.info("FORECAST SUMMARY WITH CONFIDENCE INTERVALS")
                logging.info("-"*60)
                logging.info(f"Forecast period: {forecast_df.index.min().strftime('%Y-%m-%d')} to {forecast_df.index.max().strftime('%Y-%m-%d')}")
                logging.info(f"Forecast days: {len(forecast_df)}")
                logging.info(f"Targets forecasted: {len(forecast_df.columns)}")
                logging.info(f"Confidence level: 95%")
                
                logging.info("\n📈 Forecast Statistics with Confidence Intervals:")
                for col in forecast_df.columns:
                    mean_val = forecast_df[col].mean()
                    std_val = forecast_df[col].std()
                    min_val = forecast_df[col].min()
                    max_val = forecast_df[col].max()
                    
                    # Get confidence interval info if available
                    if 'lower_bound_df' in locals() and 'upper_bound_df' in locals():
                        lower_mean = lower_bound_df[col].mean() if col in lower_bound_df.columns else mean_val * 0.9
                        upper_mean = upper_bound_df[col].mean() if col in upper_bound_df.columns else mean_val * 1.1
                        ci_width = upper_mean - lower_mean
                        logging.info(f"   {col:<15} | Mean: {mean_val:8.2f} | Std: {std_val:7.2f} | Range: [{min_val:7.2f}, {max_val:7.2f}] | CI Width: {ci_width:7.2f}")
                    else:
                        logging.info(f"   {col:<15} | Mean: {mean_val:8.2f} | Std: {std_val:7.2f} | Range: [{min_val:7.2f}, {max_val:7.2f}]")
            else:
                logging.warning("No forecast results available")
                
            logging.info("\n" + "="*80)
            logging.info("END OF METRICS REPORT")
            logging.info("="*80)
                
        except Exception as e:
            logging.error(f"Failed to log final metrics: {e}")
            import traceback
            logging.error(f"Traceback: {traceback.format_exc()}")

    except Exception as e:
        logging.error(f"Main pipeline failed: {e}")
        import traceback
        logging.error(f"Traceback: {traceback.format_exc()}")
        raise


if __name__ == "__main__":
    main()




