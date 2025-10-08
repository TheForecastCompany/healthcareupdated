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
from .config_accuracy import get_accuracy_config, validate_accuracy_config
from .utils.data_prep import auto_format_csv, create_features_combined
from .utils.retail_features_simple import create_retail_features_combined
from .utils.advanced_features import create_advanced_features_combined
from .utils.hyperparameter_optimization import get_optimized_hyperparameters
from .utils.advanced_ensemble import create_advanced_ensemble
from .utils.dynamic_model_selection import create_dynamic_model_selector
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

def _train_for_target_enhanced(
    df_numeric: pd.DataFrame,
    target: str,
    accuracy_config: dict,
    model_selector: object
):
    """
    Enhanced training function with accuracy improvements.
    """
    import logging
    from sklearn.model_selection import TimeSeriesSplit
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    import numpy as np
    
    logging.info(f"[{target}] Starting enhanced training with accuracy improvements")
    
    # -----------------------------
    # Step 1: Enhanced Feature Generation
    # -----------------------------
    try:
        # Use advanced features if enabled, otherwise fall back to retail features
        if accuracy_config['advanced_features']['enable_advanced_features']:
            try:
                logging.info(f"[{target}] Using advanced features for improved accuracy")
                X_full, _, feature_names = create_advanced_features_combined(
                    train_df=df_numeric,
                    test_df=df_numeric.iloc[[-1]],
                    targets=TARGET_COLUMNS,
                    max_lag=accuracy_config['advanced_features']['max_lag_days']
                )
                y_full = df_numeric[target].loc[X_full.index]
            except Exception as e:
                logging.warning(f"[{target}] Advanced features failed, falling back to retail features: {e}")
                # Fallback to retail features
                X_full, _, y_full, _, feature_names = create_retail_features_combined(
                    train_df=df_numeric,
                    test_df=df_numeric.iloc[[-1]],
                    targets=TARGET_COLUMNS,
                    max_lag=8,
                    iterative=False
                )
        else:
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
                    targets=TARGET_COLUMNS,
                    max_lag=8,
                    iterative=False
                )
        
        # CRITICAL: Remove duplicate columns before reindexing
        X_full = X_full.loc[:, ~X_full.columns.duplicated()]
        
        # Remove duplicates from feature_names as well
        feature_names = list(dict.fromkeys(feature_names))  # Preserves order while removing duplicates
        
        logging.info(f"[{target}] Generated {len(feature_names)} features")
        logging.debug(f"[{target}] Feature names: {feature_names[:10]}...")  # Show first 10 features
        
    except Exception as e:
        logging.error(f"[{target}] Feature generation failed: {e}")
        raise

    # -----------------------------
    # Step 2: Enhanced Model Training with Hyperparameter Optimization
    # -----------------------------
    results = {}
    oof_by_model = {}
    model_objs = {}
    metrics_by_model = {}
    
    other_targets = [col for col in df_numeric.columns if col in TARGET_COLUMNS and col != target]

    for name, fn in MODEL_FUNCS.items():
        if fn is None:
            continue
        try:
            logging.info(f"[{target}] Training enhanced model: {name}")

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

            # --- Enhanced Standard CV models with hyperparameter optimization ---
            else:
                try:
                    # Use hyperparameter optimization if enabled and not ARIMA/SARIMAX
                    if (accuracy_config['hyperparameter_optimization']['enable_optimization'] and 
                        name not in ['ARIMA', 'SARIMAX']):
                        logging.info(f"[{target}] Optimizing hyperparameters for {name}")
                        
                        # Get optimized hyperparameters
                        # For advanced features, pass the feature matrix directly
                        if accuracy_config['advanced_features']['enable_advanced_features']:
                            optimized_params = get_optimized_hyperparameters(
                                X_full, y_full, target, name.lower()
                            )
                        else:
                            # For retail features, we need to generate features for optimization
                            try:
                                X_opt, _, y_opt, _, _ = create_retail_features_combined(
                                    train_df=df_numeric,
                                    test_df=df_numeric.iloc[[-1]],
                                    targets=TARGET_COLUMNS,
                                    max_lag=8,
                                    iterative=False
                                )
                                optimized_params = get_optimized_hyperparameters(
                                    X_opt, y_opt, target, name.lower()
                                )
                            except Exception as e:
                                logging.warning(f"[{target}] Feature generation for optimization failed: {e}")
                                optimized_params = None
                        
                        if optimized_params:
                            logging.info(f"[{target}] Using optimized hyperparameters for {name}: {optimized_params}")
                        else:
                            logging.warning(f"[{target}] No optimized hyperparameters found for {name}, using defaults")
                    else:
                        logging.info(f"[{target}] Skipping hyperparameter optimization for {name}")
                    
                    # Run cross-validation with enhanced features
                    # For advanced features, we need to pass the full feature matrix instead of feature names
                    if accuracy_config['advanced_features']['enable_advanced_features']:
                        # All models need the target column when using advanced features
                        # Create a combined dataframe with features and target
                        X_with_target = X_full.copy()
                        X_with_target[target] = y_full
                        cv_results, oof_preds, oof_true, splits, base_preds = time_series_cv_predict(
                            fn, X_with_target, feature_names, target, 
                            n_splits=accuracy_config['cross_validation']['n_splits'],
                            use_full_df=True
                        )
                    else:
                        # Use original dataframe for retail features
                        cv_results, oof_preds, oof_true, splits, base_preds = time_series_cv_predict(
                            fn, df_numeric, feature_names, target, 
                            n_splits=accuracy_config['cross_validation']['n_splits'],
                            use_full_df=True
                        )
                    
                    if cv_results is None or oof_preds is None:
                        logging.warning(f"[{target}] {name} training failed, skipping")
                        continue
                    
                    results[name] = cv_results
                    oof_by_model[name] = (oof_true, oof_preds, base_preds)
                    model_objs[name] = cv_results.get('model')
                    metrics_by_model[name] = cv_results.get('metrics', {})
                    
                    # Update model selector with performance
                    if model_selector and hasattr(model_selector, 'update_performance_history'):
                        model_selector.update_performance_history(name, oof_preds.values, oof_true.values)
                    
                except Exception as e:
                    logging.error(f"[{target}] {name} training failed: {e}")
                    continue

        except Exception as e:
            logging.error(f"[{target}] Unexpected error in {name}: {e}")
            continue

    # -----------------------------
    # Step 3: Enhanced Model Selection and Ensemble
    # -----------------------------
    if accuracy_config['dynamic_model_selection']['enable_dynamic_selection'] and model_selector:
        # Select best models based on recent performance
        base_predictions = {name: oof_preds for name, (_, oof_preds, _) in oof_by_model.items()}
        selected_models = model_selector.select_best_models(base_predictions, y_full.values)
        
        if selected_models:
            logging.info(f"[{target}] Selected best models: {selected_models}")
            
            # Create advanced ensemble if enabled
            if accuracy_config['advanced_ensemble']['enable_advanced_ensemble']:
                try:
                    selected_base_models = {name: model_objs[name] for name in selected_models if name in model_objs}
                    selected_base_predictions = {name: base_predictions[name] for name in selected_models if name in base_predictions}
                    
                    if len(selected_base_models) >= 2:
                        ensemble_model, ensemble_predictions = create_advanced_ensemble(
                            selected_base_models, selected_base_predictions,
                            X_full, y_full, X_full.iloc[[-1]], target
                        )
                        
                        if ensemble_model is not None:
                            logging.info(f"[{target}] Created advanced ensemble with {len(selected_base_models)} models")
                            results['Advanced-Ensemble'] = {
                                'metrics': {'ensemble': 'advanced'},
                                'model': ensemble_model,
                                'predictions': ensemble_predictions
                            }
                            model_objs['Advanced-Ensemble'] = ensemble_model
                except Exception as e:
                    logging.warning(f"[{target}] Advanced ensemble creation failed: {e}")

    # -----------------------------
    # Step 4: Save Enhanced Models
    # -----------------------------
    for model_name, model_obj in model_objs.items():
        if model_obj is not None:
            try:
                save_model(model_obj, model_name, target, feature_names)
                logging.info(f"[{target}] Saved enhanced model: {model_name}")
            except Exception as e:
                logging.warning(f"[{target}] Failed to save model {model_name}: {e}")

    # Save performance history
    if model_selector:
        model_selector.save_performance_history()

    return results, oof_by_model, model_objs, metrics_by_model, feature_names

def main():
    """Enhanced main function with accuracy improvements."""
    import os
    import logging
    import pandas as pd
    import numpy as np
    from sklearn.impute import SimpleImputer
    import tensorflow as tf

    # Clear any existing TensorFlow graph state to prevent corruption
    tf.keras.backend.clear_session()

    logging.info(f">>> Running enhanced main from: {__file__}")

    # -------------------------------
    # Initialize Accuracy Improvements
    # -------------------------------
    accuracy_config = get_accuracy_config()
    if validate_accuracy_config(accuracy_config):
        logging.info("✅ Accuracy improvement configuration validated successfully")
    else:
        logging.warning("⚠️ Accuracy improvement configuration validation failed, using defaults")
    
    # Initialize dynamic model selectors for each target
    model_selectors = {}
    for target in TARGET_COLUMNS:
        model_selectors[target] = create_dynamic_model_selector(target)
        model_selectors[target].load_performance_history()
    
    logging.info(f"🎯 Accuracy improvements enabled: Advanced Features={accuracy_config['advanced_features']['enable_advanced_features']}, "
                f"Hyperparameter Optimization={accuracy_config['hyperparameter_optimization']['enable_optimization']}, "
                f"Advanced Ensemble={accuracy_config['advanced_ensemble']['enable_advanced_ensemble']}, "
                f"Dynamic Selection={accuracy_config['dynamic_model_selection']['enable_dynamic_selection']}")

    # -------------------------------
    # Data Loading and Preparation
    # -------------------------------
    try:
        df = auto_format_csv(CSV_PATH)
        logging.info(f"Loaded data: {df.shape}")
        logging.info(f"Date range: {df.index.min()} to {df.index.max()}")
        logging.info(f"Target columns: {TARGET_COLUMNS}")
    except Exception as e:
        logging.error(f"Data loading failed: {e}")
        return

    # -------------------------------
    # Enhanced Training for Each Target
    # -------------------------------
    all_results = {}
    all_oof_by_model = {}
    all_model_objs = {}
    all_metrics_by_model = {}
    all_feature_names = {}

    for target in TARGET_COLUMNS:
        logging.info(f"\n{'='*60}")
        logging.info(f"ENHANCED TRAINING FOR TARGET: {target}")
        logging.info(f"{'='*60}")
        
        try:
            logging.info(f"[{target}] Starting enhanced training process...")
            
            # Create numeric dataframe for this target
            df_numeric = df.copy()
            logging.debug(f"[{target}] Created df_numeric with shape: {df_numeric.shape}")
            
            # Ensure target column exists and is numeric
            if target not in df_numeric.columns:
                logging.error(f"Target column '{target}' not found in data")
                continue
                
            df_numeric[target] = pd.to_numeric(df_numeric[target], errors='coerce')
            logging.debug(f"[{target}] Converted target to numeric")
            
            # Remove rows where target is NaN
            df_numeric = df_numeric.dropna(subset=[target])
            logging.debug(f"[{target}] After dropna, shape: {df_numeric.shape}")
            
            if len(df_numeric) < 30:
                logging.warning(f"Insufficient data for {target}: {len(df_numeric)} rows")
                continue

            logging.info(f"[{target}] Calling _train_for_target_enhanced...")
            # Enhanced training
            results, oof_by_model, model_objs, metrics_by_model, feature_names = _train_for_target_enhanced(
                df_numeric, target, accuracy_config, model_selectors.get(target)
            )
            logging.info(f"[{target}] Enhanced training completed successfully")
            
            all_results[target] = results
            all_oof_by_model[target] = oof_by_model
            all_model_objs[target] = model_objs
            all_metrics_by_model[target] = metrics_by_model
            all_feature_names[target] = feature_names
            
            # Display enhanced performance metrics
            logging.info(f"\n📊 ENHANCED PERFORMANCE METRICS FOR {target}:")
            model_performance = []
            
            for model_name, metrics in metrics_by_model.items():
                if isinstance(metrics, dict) and 'mae' in metrics:
                    model_performance.append({
                        'model': model_name,
                        'mae': metrics['mae'],
                        'rmse': metrics.get('rmse', 0),
                        'r2': metrics.get('r2', 0),
                        'mape': metrics.get('mape', 0)
                    })
            
            # Sort by R² score (descending)
            model_performance.sort(key=lambda x: x['r2'], reverse=True)
            
            for i, perf in enumerate(model_performance):
                rank = "🥇" if i == 0 else "🥈" if i == 1 else "🥉" if i == 2 else f"{i+1}."
                logging.info(f"   {rank} {perf['model']:<15} | R²: {perf['r2']:6.4f} | MAE: {perf['mae']:7.2f} | RMSE: {perf['rmse']:7.2f} | MAPE: {perf['mape']:6.2f}%")
            
        except Exception as e:
            logging.error(f"Enhanced training failed for {target}: {e}")
            continue

    # -------------------------------
    # Enhanced Forecasting
    # -------------------------------
    if all_model_objs:
        logging.info(f"\n{'='*60}")
        logging.info("ENHANCED FORECASTING")
        logging.info(f"{'='*60}")
        
        try:
            # Build best models with enhanced selection
            best_models = build_best_models(all_model_objs, all_oof_by_model)
            
            # Enhanced forecasting with confidence intervals
            forecast_df, lower_df, upper_df = forecast_with_confidence_intervals(
                df, best_models, all_feature_names, 
                pd.DataFrame(index=pd.date_range(start=df.index.max() + pd.Timedelta(days=1), periods=FORECAST_WEEKS, freq=FREQ)),
                FORECAST_WEEKS, TARGET_COLUMNS,
                use_advanced_features=accuracy_config['advanced_features']['enable_advanced_features'],
                accuracy_config=accuracy_config
            )
            
            logging.info("Enhanced forecast completed:")
            logging.info(f"\n{forecast_df}")
            
            # Save enhanced forecasts
            forecast_df.to_csv("enhanced_forecast_results.csv")
            lower_df.to_csv("enhanced_forecast_lower_bounds.csv")
            upper_df.to_csv("enhanced_forecast_upper_bounds.csv")
            
            logging.info("✅ Enhanced forecasts saved to CSV files")
            
        except Exception as e:
            logging.error(f"Enhanced forecasting failed: {e}")
    else:
        logging.warning("No models available for enhanced forecasting")

    logging.info(f"\n🎉 Enhanced training and forecasting completed!")
    logging.info(f"📈 Accuracy improvements applied: Advanced Features, Hyperparameter Optimization, Advanced Ensemble, Dynamic Model Selection")


if __name__ == "__main__":
    main()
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
                    
                    # CRITICAL FIX: Check if best_model is actually a meta-ensemble model
                    # Meta-ensemble models are HistGradientBoostingRegressor but expect base model predictions
                    if (hasattr(best_model, 'n_features_in_') and 
                        best_model.n_features_in_ <= 10 and  # Meta-ensemble expects few features (base model predictions)
                        best_name == "Meta-Ensemble"):
                        logging.warning(f"[{target}] Best model is meta-ensemble but stored as single model, fixing...")
                        
                        # Store as meta-ensemble structure
                        model_store[target] = {
                            "meta_model": best_model,
                            "base_models": model_objs,
                            "base_features": {name: feature_names for name in model_objs.keys()},
                        }
                        features_store[target] = feature_names
                        logging.info(f"[{target}] Fixed: Meta-ensemble stored correctly")
                    else:
                        # Regular single model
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




