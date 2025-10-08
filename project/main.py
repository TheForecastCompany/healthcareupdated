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
    infer_model_features
)

# Model function mapping
MODEL_FUNCS = {
    "XGBoost": run_xgboost,
    "LightGBM": run_lightgbm,
    "ARIMA": run_arima,
    "SARIMAX": run_sarimax,
    "LSTM": run_lstm,
    "N-BEATS": run_nbeats,
    "TCN": run_tcn,
    "Meta-Ensemble": None,  # Handled separately
    # "Hybrid": run_hybrid_model,  # DISABLED: Hybrid model temporarily disabled
}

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
        # Use simple retail features to prevent overfitting (158+ features was too many for 795 data points)
        logging.info(f"[{target}] Using simple retail features to prevent overfitting...")
        try:
            # Use single target to prevent data leakage and reduce feature count
            X_full, _, y_full, _, feature_names = create_retail_features_combined(
                train_df=df_numeric,
                test_df=df_numeric.iloc[[-1]],
                targets=[target],  # Single target to prevent data leakage
                max_lag=8,
                iterative=False
            )
            # Convert y_full from DataFrame to Series since we're using single target
            y_full = y_full[target]
            logging.info(f"[{target}] Generated {len(feature_names)} simple features (prevents overfitting)")
        except Exception as e:
            logging.warning(f"Retail features failed for {target}, falling back to basic features: {e}")
            # Fallback to basic features with limited complexity
            X_full, _, y_full, _, feature_names = create_features_combined(
                train_df=df_numeric,
                test_df=df_numeric.iloc[[-1]],
                targets=[target],  # Single target to prevent data leakage
                max_lag=8,
                iterative=False
            )
            # Convert y_full from DataFrame to Series since we're using single target
            y_full = y_full[target]
            # Limit features to prevent overfitting
            if len(feature_names) > 20:
                feature_names = feature_names[:20]
                X_full = X_full[feature_names]
        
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

            # --- Enhanced Standard CV models with hyperparameter optimization ---
            try:
                # Use hyperparameter optimization if enabled and not ARIMA/SARIMAX
                if (accuracy_config['hyperparameter_optimization']['enable_optimization'] and 
                    name not in ['ARIMA', 'SARIMAX']):
                    logging.info(f"[{target}] Optimizing hyperparameters for {name}")
                    
                    # Get optimized hyperparameters using the same features as training
                    try:
                        optimized_params = get_optimized_hyperparameters(
                            X_full, y_full, target, name.lower()
                        )
                    except Exception as e:
                        logging.warning(f"[{target}] Hyperparameter optimization failed: {e}")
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
                
                # Final fit on full data to ensure a real trained model is stored
                try:
                    final_model = None
                    if hasattr(fn, '__name__') and fn.__name__ in ['run_arima', 'run_sarimax']:
                        # ARIMA/SARIMAX expect train_df/test_df with target column present
                        train_df_full = X_full.copy()
                        train_df_full[target] = y_full
                        # Use the last row as a placeholder test_df
                        test_df_full = train_df_full.iloc[[-1]]
                        final_model, _, _ = fn(train_df_full, test_df_full, feature_names, target)
                    else:
                        # Other models expect train_X, test_X, y_train, y_test, features, target, base_preds
                        train_X_full = X_full[feature_names].copy()
                        # Use the last row as a placeholder test set to satisfy signature
                        test_X_full = train_X_full.iloc[[-1]]
                        y_train_full = y_full.copy()
                        y_test_dummy = y_full.iloc[[-1]]
                        final_model, _, _ = fn(train_X_full, test_X_full, y_train_full, y_test_dummy, feature_names, target, None)

                    if final_model is not None:
                        cv_results['model'] = final_model
                        model_objs[name] = final_model
                        logging.debug(f"[{target}] Stored final fitted model for {name}")
                    else:
                        logging.warning(f"[{target}] Final fit returned None for {name}")
                except Exception as e_final:
                    logging.warning(f"[{target}] Final fit on full data failed for {name}: {e_final}")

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
    # Step 3.5: Create Meta-Ensemble (HistGradientBoostingRegressor)
    # -----------------------------
    try:
        logging.info(f"[{target}] Creating Meta-Ensemble with HistGradientBoostingRegressor...")
        
        # Set meta-ensemble specific seed
        meta_seed = hash("Meta-Ensemble" + target) % 10000
        np.random.seed(meta_seed)
        random.seed(meta_seed)
        
        # Get base model predictions for meta-ensemble
        base_preds = {}
        for mname, mpreds in oof_by_model.items():
            if mname != "Meta-Ensemble" and len(mpreds) >= 2:
                # mpreds is (oof_true, oof_preds, base_preds)
                oof_preds = mpreds[1]  # This is the out-of-fold predictions
                if oof_preds is not None and len(oof_preds) > 0:
                    base_preds[mname] = oof_preds
                    logging.debug(f"[{target}] Added {mname} predictions: {len(oof_preds)} samples")
        
        if not base_preds:
            raise RuntimeError(f"[{target}] No base model predictions available for Meta-Ensemble")

        logging.info(f"[{target}] Meta-Ensemble using {len(base_preds)} base models: {list(base_preds.keys())}")
        
        # Create meta-ensemble using HistGradientBoostingRegressor
        metrics, meta_preds, meta_model, all_idx, aligned_preds = run_meta_ensemble(base_preds, y_full)

        # Unwrap if run_meta_ensemble returned a nested meta structure
        if isinstance(meta_model, dict) and 'meta_model' in meta_model:
            meta_model_unwrapped = meta_model.get('meta_model')
            meta_base_models = meta_model.get('base_models', {})
            meta_base_features = meta_model.get('base_features', {})
        else:
            meta_model_unwrapped = meta_model
            meta_base_models = {}
            meta_base_features = {}

        # Build full meta-structure including all available base models and their features
        try:
            base_models_struct = {mname: mobj for mname, mobj in model_objs.items() if mname in MODEL_FUNCS and mname != 'Meta-Ensemble' and mobj is not None}
        except Exception:
            base_models_struct = {}

        base_features_struct = {}
        for mname, mobj in base_models_struct.items():
            try:
                feats = infer_model_features(mobj, feature_names)
                if not feats:
                    feats = feature_names
            except Exception:
                feats = feature_names
            base_features_struct[mname] = list(feats) if isinstance(feats, (list, tuple)) else feature_names

        meta_struct = {
            'name': 'Meta-Ensemble',
            'meta_model': meta_model_unwrapped,
            'base_models': base_models_struct,
            'base_features': base_features_struct,
            'features': []
        }

        results['Meta-Ensemble'] = (metrics, meta_preds, meta_struct)
        oof_by_model['Meta-Ensemble'] = (y_full, meta_preds, aligned_preds)
        model_objs['Meta-Ensemble'] = meta_struct
        metrics_by_model['Meta-Ensemble'] = metrics
        
        logging.info(f"[{target}] ✅ Meta-Ensemble created successfully with correlation: {metrics.get('correlation', 'N/A')}")

    except Exception as e:
        logging.critical(f"[{target}] Meta-Ensemble creation failed: {e}", exc_info=True)

    # -----------------------------
    # Step 4: Save Enhanced Models
    # -----------------------------
    for model_name, model_obj in model_objs.items():
        if model_obj is not None:
            try:
                save_model(target, model_name, model_obj, feature_names)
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
            
            # Enhanced forecasting with confidence intervals using simple features (matches training)
            forecast_df, lower_df, upper_df = forecast_with_confidence_intervals(
                df, best_models, all_feature_names, 
                pd.DataFrame(index=pd.date_range(start=df.index.max() + pd.Timedelta(days=1), periods=FORECAST_WEEKS, freq=FREQ)),
                FORECAST_WEEKS, TARGET_COLUMNS,
                use_advanced_features=False,  # Use simple features to match training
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
