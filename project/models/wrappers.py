import pandas as pd
import numpy as np
import logging

from .sarimax_model import run_sarimax, run_arima
from .xgboost_model import run_xgboost
from .lightgbm_model import run_lightgbm
from .lstm_model import run_lstm
from .nbeats_model import run_nbeats
from .tcn_model import run_tcn
from .hybrid_model import run_hybrid_model, safe_series
from ..core.meta_ensemble import run_meta_ensemble   # <-- NEW IMPORT
from ..config import LOOKBACK, LSTM_BATCH, LSTM_EPOCHS

logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')


def safe_preds(preds, y_test):
    """Ensure preds is a finite pd.Series with proper index"""
    if preds is None or not np.all(np.isfinite(preds)):
        preds = np.full(len(y_test), float(np.nanmean(y_test)))
    return pd.Series(preds, index=y_test.index)


def align_forecast_features(forecast_df: pd.DataFrame, features_used: list[str]):
    """Ensure forecast_df has exactly the features used in training"""
    missing = [f for f in features_used if f not in forecast_df.columns]
    if missing:
        logging.warning(f"Forecast missing features used in training: {missing[:5]}... (showing first 5)")
        # Add missing features with zeros instead of raising an error
        for feat in missing:
            forecast_df[feat] = 0.0
    return forecast_df[features_used]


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

    # Neural network models store features in metadata
    if hasattr(model, "metadata") and isinstance(model.metadata, dict):
        used_features = model.metadata.get("used_features")
        if used_features:
            return list(used_features)
    
    # Check for used_features directly on the model
    used_features = getattr(model, "used_features", None)
    if used_features:
        return list(used_features)

    # Keras models typically don't store names; they only store shapes.
    # We'll try to honor n_features_in_ if present (sklearn-compatible wrappers).
    n = getattr(model, "n_features_in_", None)
    if isinstance(n, (int, np.integer)) and n > 0:
        # Take the first n from all_features to preserve original order
        return list(all_features)[: int(n)]

    # Final fallback: return the full list (not ideal, but prevents crashes).
    return list(all_features)


def wrap_arima(train_X, test_X, y_train, y_test, features, target):
    train_df = train_X.copy(); train_df[target] = y_train
    test_df = test_X.copy(); test_df[target] = y_test
    model, preds, metadata = run_arima(train_df, test_df, features, target)
    preds = safe_preds(preds, y_test)
    if metadata is None:
        metadata = {}
    metadata["base_preds"] = {"arima": preds}
    metadata["features_used"] = features
    
    # Create a sklearn-compatible wrapper for ARIMA
    class ARIMAWrapper:
        def __init__(self, arima_model, exog_names):
            self.arima_model = arima_model
            self.exog_names = exog_names
            self._is_fitted = True
            
        def predict(self, X):
            """Make predictions compatible with sklearn interface"""
            if self.exog_names and len(self.exog_names) > 0:
                if hasattr(X, 'columns'):
                    exog_data = X[self.exog_names] if all(col in X.columns for col in self.exog_names) else X.iloc[:, :len(self.exog_names)]
                else:
                    exog_data = X[:, :len(self.exog_names)]
                return self.arima_model.predict(n_periods=1, X=exog_data)
            else:
                return self.arima_model.predict(n_periods=1)
    
    # Wrap the ARIMA model to make it sklearn-compatible
    exog_names = getattr(model, 'exog_names', []) if model is not None else []
    wrapped_model = ARIMAWrapper(model, exog_names)
    
    return wrapped_model, preds, metadata


def wrap_sarimax(train_X, test_X, y_train, y_test, features, target):
    train_df = train_X.copy(); train_df[target] = y_train
    test_df = test_X.copy(); test_df[target] = y_test
    model, preds, metadata = run_sarimax(train_df, test_df, features, target)
    preds = safe_preds(preds, y_test)
    if metadata is None:
        metadata = {}
    metadata["base_preds"] = {"sarimax": preds}
    metadata["features_used"] = features
    
    # Create a sklearn-compatible wrapper for SARIMAX
    class SARIMAXWrapper:
        def __init__(self, sarimax_model, exog_names):
            self.sarimax_model = sarimax_model
            self.exog_names = exog_names
            self._is_fitted = True
            
        def predict(self, X):
            """Make predictions compatible with sklearn interface"""
            if hasattr(self.sarimax_model, 'get_forecast'):
                # SARIMAX model
                if self.exog_names and len(self.exog_names) > 0:
                    # Ensure X has the required exogenous columns
                    if hasattr(X, 'columns'):
                        exog_data = X[self.exog_names] if all(col in X.columns for col in self.exog_names) else X.iloc[:, :len(self.exog_names)]
                    else:
                        exog_data = X[:, :len(self.exog_names)]
                    forecast = self.sarimax_model.get_forecast(steps=1, exog=exog_data)
                    return forecast.predicted_mean.values
                else:
                    forecast = self.sarimax_model.get_forecast(steps=1)
                    return forecast.predicted_mean.values
            else:
                # ARIMA model
                if self.exog_names and len(self.exog_names) > 0:
                    if hasattr(X, 'columns'):
                        exog_data = X[self.exog_names] if all(col in X.columns for col in self.exog_names) else X.iloc[:, :len(self.exog_names)]
                    else:
                        exog_data = X[:, :len(self.exog_names)]
                    return self.sarimax_model.predict(n_periods=1, X=exog_data)
                else:
                    return self.sarimax_model.predict(n_periods=1)
    
    # Wrap the SARIMAX model to make it sklearn-compatible
    exog_names = getattr(model, 'exog_names', []) if model is not None else []
    wrapped_model = SARIMAXWrapper(model, exog_names)
    
    return wrapped_model, preds, metadata


def wrap_xgboost(train_X, test_X, y_train, y_test, features, target):
    model, preds, metadata = run_xgboost(train_X, test_X, y_train, y_test, features, target)
    if metadata is None:
        metadata = {}
    metadata['features_used'] = features
    logging.debug(f"wrap_xgboost: test_X columns: {list(test_X.columns)}")
    try:
        test_X = align_forecast_features(test_X, metadata['features_used'])
    except Exception as e:
        logging.error(f"Feature alignment failed: {e}")
        raise
    logging.debug(f"wrap_xgboost: NaNs in test_X: {test_X.isna().sum().sum()}")
    preds = safe_preds(preds, y_test)
    logging.debug(f"wrap_xgboost: preds sample: {preds.head()}")
    metadata["base_preds"] = {"xgboost": preds}
    return model, preds, metadata


def wrap_lightgbm(train_X, test_X, y_train, y_test, features, target):
    train_df = train_X.copy(); train_df[target] = y_train
    test_df = test_X.copy(); test_df[target] = y_test
    model, preds, metadata = run_lightgbm(train_df, test_df, features, target)
    if metadata is None:
        metadata = {}
    metadata['features_used'] = features
    try:
        test_X = align_forecast_features(test_X, metadata['features_used'])
    except Exception as e:
        logging.warning(f"Feature alignment failed: {e}")
    preds = safe_preds(preds, y_test)
    metadata["base_preds"] = {"lightgbm": preds}
    return model, preds, metadata


def wrap_lstm(train_X, test_X, y_train, y_test, features, target):
    """
    Wrapper for the robust run_lstm function.
    Handles safe predictions and metadata formatting.
    """
    logging.debug(f"[{target}] ===== LSTM WRAPPER DEBUG =====")
    logging.debug(f"[{target}] train_X shape: {train_X.shape}, columns: {list(train_X.columns)}")
    logging.debug(f"[{target}] test_X shape: {test_X.shape}, columns: {list(test_X.columns)}")
    logging.debug(f"[{target}] y_train shape: {y_train.shape}, type: {type(y_train)}")
    logging.debug(f"[{target}] y_test shape: {y_test.shape}, type: {type(y_test)}")
    logging.debug(f"[{target}] features: {features}")
    logging.debug(f"[{target}] target: {target}")
    
    # Create combined DataFrames
    train_df = train_X.join(y_train)
    test_df = test_X.join(y_test)
    
    logging.debug(f"[{target}] train_df shape: {train_df.shape}, columns: {list(train_df.columns)}")
    logging.debug(f"[{target}] test_df shape: {test_df.shape}, columns: {list(test_df.columns)}")
    logging.debug(f"[{target}] target in train_df: {target in train_df.columns}")
    logging.debug(f"[{target}] target in test_df: {target in test_df.columns}")
    logging.debug(f"[{target}] ==============================")
    
    # Call the new run_lstm function directly
    model, preds, metadata = run_lstm(
        train_X=train_X,
        test_X=test_X,
        y_train=y_train,
        y_test=y_test,
        features=features,
        target=target
    )

    # Ensure predictions match test size and safe values
    preds = safe_preds(preds[-len(test_X):], y_test)

    # The LSTM model now stores scalers directly, no need for additional wrapper

    # Update metadata
    metadata_out = {
        "type": "lstm",
        "features_used": features,
        "base_preds": {"lstm": preds}
    }

    return model, preds, metadata_out


def wrap_nbeats(train_X, test_X, y_train, y_test, features, target):
    """
    Wrapper for the N-BEATS model.
    Handles safe predictions and metadata formatting.
    """
    logging.debug(f"[{target}] ===== N-BEATS WRAPPER DEBUG =====")
    logging.debug(f"[{target}] train_X shape: {train_X.shape}, columns: {list(train_X.columns)}")
    logging.debug(f"[{target}] test_X shape: {test_X.shape}, columns: {list(test_X.columns)}")
    logging.debug(f"[{target}] y_train shape: {y_train.shape}, type: {type(y_train)}")
    logging.debug(f"[{target}] y_test shape: {y_test.shape}, type: {type(y_test)}")
    logging.debug(f"[{target}] features: {features}")
    logging.debug(f"[{target}] target: {target}")
    
    # Create combined DataFrames
    train_df = train_X.join(y_train)
    test_df = test_X.join(y_test)
    
    logging.debug(f"[{target}] train_df shape: {train_df.shape}, columns: {list(train_df.columns)}")
    logging.debug(f"[{target}] test_df shape: {test_df.shape}, columns: {list(test_df.columns)}")
    logging.debug(f"[{target}] target in train_df: {target in train_df.columns}")
    logging.debug(f"[{target}] target in test_df: {target in test_df.columns}")
    logging.debug(f"[{target}] ================================")
    
    # Call the run_nbeats function directly
    model, preds, metadata = run_nbeats(
        train_X=train_X,
        test_X=test_X,
        y_train=y_train,
        y_test=y_test,
        features=features,
        target=target
    )

    # Ensure predictions match test size and safe values
    preds = safe_preds(preds[-len(test_X):], y_test)

    # Update metadata
    metadata_out = {
        "type": "nbeats",
        "features_used": features,
        "base_preds": {"nbeats": preds}
    }

    return model, preds, metadata_out


def wrap_tcn(train_X, test_X, y_train, y_test, features, target):
    """
    Wrapper for the TCN model.
    Handles safe predictions and metadata formatting.
    """
    logging.debug(f"[{target}] ===== TCN WRAPPER DEBUG =====")
    logging.debug(f"[{target}] train_X shape: {train_X.shape}, columns: {list(train_X.columns)}")
    logging.debug(f"[{target}] test_X shape: {test_X.shape}, columns: {list(test_X.columns)}")
    logging.debug(f"[{target}] y_train shape: {y_train.shape}, type: {type(y_train)}")
    logging.debug(f"[{target}] y_test shape: {y_test.shape}, type: {type(y_test)}")
    logging.debug(f"[{target}] features: {features}")
    logging.debug(f"[{target}] target: {target}")
    
    # Create combined DataFrames
    train_df = train_X.join(y_train)
    test_df = test_X.join(y_test)
    
    logging.debug(f"[{target}] train_df shape: {train_df.shape}, columns: {list(train_df.columns)}")
    logging.debug(f"[{target}] test_df shape: {test_df.shape}, columns: {list(test_df.columns)}")
    logging.debug(f"[{target}] target in train_df: {target in train_df.columns}")
    logging.debug(f"[{target}] target in test_df: {target in test_df.columns}")
    logging.debug(f"[{target}] ==============================")
    
    # Call the run_tcn function directly
    model, preds, metadata = run_tcn(
        train_X=train_X,
        test_X=test_X,
        y_train=y_train,
        y_test=y_test,
        features=features,
        target=target
    )

    # Ensure predictions match test size and safe values
    preds = safe_preds(preds[-len(test_X):], y_test)

    # Update metadata
    metadata_out = {
        "type": "tcn",
        "features_used": features,
        "base_preds": {"tcn": preds}
    }

    return model, preds, metadata_out


def wrap_hybrid(train_X, test_X, y_train, y_test, features, target, residual_model="xgb"):
    """
    Wrapper for run_hybrid_model.
    Ensures safe predictions, aligned metrics, and proper metadata formatting
    for compatibility with select_best.
    """
    # --- Run hybrid ---
    ml_model, preds, hybrid_metadata = run_hybrid_model(
        train_df=pd.concat([train_X, pd.Series(y_train, index=train_X.index, name=target)], axis=1),
        test_df=pd.concat([test_X, pd.Series(y_test, index=test_X.index, name=target)], axis=1),
        features=features,
        target=target,
        residual_model=residual_model
    )

    # --- Ensure predictions are finite and aligned with y_test ---
    preds = safe_series(preds, y_test.index)

    # --- Extract metrics safely ---
    metrics = hybrid_metadata.get("metrics", {})
    # Ensure numeric fallback for missing metrics
    for k in ["r2", "mae", "rmse", "corr", "mape"]:
        metrics[k] = float(metrics.get(k, 0.0))

    # --- Package metadata ---
    metadata_out = {
        "type": "hybrid",
        "residual_model": residual_model,
        "metrics": metrics,
        "features_used": features,
        "base_preds": {"hybrid": preds},
    }

    # Create a proper hybrid model object with ml_model attribute
    class HybridModel:
        def __init__(self, ml_model, sarimax_model, metadata):
            self.ml_model = ml_model
            self.sarimax_model = sarimax_model
            self.metadata = metadata
            # Add scalers if they exist on the ml_model
            if hasattr(ml_model, 'scaler_X'):
                self.scaler_X = ml_model.scaler_X
            if hasattr(ml_model, 'scaler_y'):
                self.scaler_y = ml_model.scaler_y
            
        def predict(self, X):
            """Predict method that delegates to the ml_model"""
            if hasattr(self.ml_model, 'predict'):
                return self.ml_model.predict(X)
            else:
                raise AttributeError("ml_model has no predict method")
    
    # Create the hybrid model object
    hybrid_model = HybridModel(ml_model, hybrid_metadata.get("sarimax"), metadata_out)
    
    return hybrid_model, preds, metadata_out

def wrap_meta(train_X, test_X, y_train, y_test, features, target, base_preds: dict):
    """
    Train a meta-ensemble on base model predictions.
    Returns:
        model_dict   -> {"meta_model": trained meta-model}
        meta_preds   -> pd.Series aligned to y_test
        meta_out     -> dict with metrics, features_used (column order), base_preds
        all_idx      -> pd.Index used for alignment
        aligned_base_preds -> pd.DataFrame of aligned base predictions
    """
    # Run meta-ensemble
    metrics, meta_preds, meta_model, all_idx, aligned_base_preds = run_meta_ensemble(base_preds, y_train)

    # Align predictions with y_test and ensure no NaNs
    meta_preds = safe_preds(meta_preds.reindex(y_test.index, fill_value=0.0), y_test)

    # Ensure base_preds is a DataFrame for consistent column ordering
    aligned_base_df = pd.DataFrame(aligned_base_preds, index=all_idx)

    # Include metadata
    meta_out = {
        "metrics": metrics,
        # Record exact column order used for training the meta-model
        "features_used": list(aligned_base_df.columns),
        "base_preds": aligned_base_df
    }

    # Return everything needed
    return {"meta_model": meta_model}, meta_preds, meta_out, all_idx, aligned_base_df




