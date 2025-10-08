from __future__ import annotations
import os

# Force CPU usage to avoid MPS GPU issues - MUST be set before any TensorFlow imports
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import joblib
import logging
import numpy as np
import pandas as pd
from typing import Any, Tuple, Union
from pathlib import Path
from ..config import MODEL_DIR
from tensorflow.keras.models import Model, Sequential

logging.basicConfig(level=logging.DEBUG, format="%(asctime)s - %(levelname)s - %(message)s")


# ---------------------------
# Helpers
# ---------------------------
def _ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def _sanitize_name(name: str) -> str:
    # Keep it short and filesystem safe
    safe = ''.join(c if c.isalnum() or c in ('-', '_') else '_' for c in name)
    if len(safe) > 40:
        safe = safe[:40]
    return safe.strip('_') or 'model'


def save_model(target: str, best_model_name: str, best_model: Any, features: list[str]) -> str:
    """Save model (Keras, sklearn, hybrid, or meta-ensemble) plus metadata."""
    import os, logging, joblib
    from tensorflow.keras.models import Model, Sequential
    import tensorflow as tf

    if not os.path.exists(MODEL_DIR):
        os.makedirs(MODEL_DIR, exist_ok=True)

    short_target = _sanitize_name(str(target))
    short_name = _sanitize_name(str(best_model_name))
    base_path = os.path.join(MODEL_DIR, f"{short_target}_best_model_{short_name}")

    try:
        # --- Keras ---
        if isinstance(best_model, (Model, Sequential)):
            keras_path = base_path + "_keras"
            
            # Clear any existing graph state to prevent corruption
            tf.keras.backend.clear_session()
            
            # Save in H5 format for better compatibility
            best_model.save(keras_path + ".h5", save_format='h5')
            
            # Also save the model architecture and weights separately for robustness
            model_config = best_model.to_json()
            weights_path = keras_path + ".weights.h5"  # Fixed: must end with .weights.h5
            best_model.save_weights(weights_path)
            
            payload = {
                "target": target,
                "model_name": best_model_name,
                "model": None,
                "features": features,
                "keras_path": keras_path + ".h5",
                "model_config": model_config,
                "weights_path": weights_path,
            }
            joblib.dump(payload, base_path + "_meta.pkl")
            logging.info(f"[{target}] Keras model saved to {keras_path}.h5 with config and weights")
            return keras_path + ".h5"

        # --- Meta-ensemble dict ---
        elif isinstance(best_model, dict) and all(k in best_model for k in ["meta_model", "base_models", "base_features"]):
            payload = {
                "target": target,
                "model_name": best_model_name,
                "model": best_model,   # store full dictionary
                "features": features,
                "meta_ensemble": True,
            }
            path = base_path + ".pkl"
            joblib.dump(payload, path)
            logging.debug(f"Saved meta-ensemble for {target} with keys: {list(best_model.keys())}")
            return path

        # --- Dict-based (hybrid) or sklearn/xgb/lightgbm ---
        else:
            # Check if model has scalers and include them
            scalers = {}
            if hasattr(best_model, 'scaler_X'):
                scalers['scaler_X'] = best_model.scaler_X
            if hasattr(best_model, 'scaler_y'):
                scalers['scaler_y'] = best_model.scaler_y
            
            # For wrapper classes, also check the underlying model
            if hasattr(best_model, 'model') and best_model.model is not None:
                if hasattr(best_model.model, 'scaler_X'):
                    scalers['model_scaler_X'] = best_model.model.scaler_X
                if hasattr(best_model.model, 'scaler_y'):
                    scalers['model_scaler_y'] = best_model.model.scaler_y
            
            payload = {
                "target": target,
                "model_name": best_model_name,
                "model": best_model,
                "features": features,
                "scalers": scalers if scalers else None,
            }
            path = base_path + ".pkl"
            joblib.dump(payload, path)
            return path

    except Exception as e:
        logging.error(f"Failed to save model for {target}: {e}", exc_info=True)
        raise


def load_model(target: str) -> tuple[str, Any, list[str]]:
    """Load model, name, and features (supports Keras, sklearn, hybrid, meta-ensemble)."""
    import os, glob, logging, joblib
    
    pattern = os.path.join(MODEL_DIR, f"{target}_best_model_*.pkl")
    matches = glob.glob(pattern)
    if not matches:
        raise FileNotFoundError(f"No saved model found for {target}")
    
    # If multiple matches exist, pick the most recent
    pkl_path = max(matches, key=os.path.getmtime)
    payload = joblib.load(pkl_path)

    if not isinstance(payload, dict):
        raise ValueError("Loaded payload must be a dictionary")
    if not all(k in payload for k in ["target", "model_name", "model", "features"]):
        raise ValueError("Payload missing required keys")

    model = payload["model"]

    # --- Keras handling ---
    if model is None and "keras_path" in payload:
        from tensorflow.keras.models import load_model, model_from_json
        import tensorflow as tf
        
        # Clear any existing graph state before loading
        tf.keras.backend.clear_session()
        
        try:
            # Try loading the full model first
            model = load_model(payload["keras_path"])
            logging.debug(f"[load_model] Loaded Keras model from {payload['keras_path']}")
        except Exception as e:
            logging.warning(f"[load_model] Failed to load full model, trying config+weights: {e}")
            try:
                # Fallback: load from config and weights
                if "model_config" in payload and "weights_path" in payload:
                    model = model_from_json(payload["model_config"])
                    model.load_weights(payload["weights_path"])
                    logging.debug(f"[load_model] Loaded Keras model from config+weights")
                else:
                    raise ValueError("No fallback model config/weights available")
            except Exception as e2:
                logging.error(f"[load_model] Failed to load Keras model: {e2}")
                raise e2

    # --- Restore scalers if they exist ---
    if "scalers" in payload and payload["scalers"]:
        scalers = payload["scalers"]
        
        # Restore scalers on the main model
        if hasattr(model, 'scaler_X') and 'scaler_X' in scalers:
            model.scaler_X = scalers['scaler_X']
        if hasattr(model, 'scaler_y') and 'scaler_y' in scalers:
            model.scaler_y = scalers['scaler_y']
        
        # Restore scalers on the underlying model (for wrapper classes)
        if hasattr(model, 'model') and model.model is not None:
            if hasattr(model.model, 'scaler_X') and 'model_scaler_X' in scalers:
                model.model.scaler_X = scalers['model_scaler_X']
            if hasattr(model.model, 'scaler_y') and 'model_scaler_y' in scalers:
                model.model.scaler_y = scalers['model_scaler_y']
        
        logging.debug(f"[load_model] Restored scalers for {target}: {list(scalers.keys())}")

    # --- Meta-ensemble validation ---
    if isinstance(model, dict) and all(k in model for k in ["meta_model", "base_models", "base_features"]):
        logging.debug(f"[load_model] Loaded meta-ensemble for '{target}' with keys: {list(model.keys())}")

    return payload["model_name"], model, payload["features"]

def is_hybrid(model_name: str) -> bool:
    return "hybrid" in model_name.lower() or "meta-ensemble" in model_name.lower()


def predict(
    model_name: str,
    model: 'Union[Any, dict]',
    X: 'pd.DataFrame',
    expected_features: list[str],
    iterative_step: int | None = None,
    lookback: int = 8
) -> np.ndarray:
    """
    Unified predict interface for single, hybrid, and meta-ensemble models.
    - Fully compatible with iterative forecasting features (lags, rolling, exog).
    - Ensures ARIMA/SARIMAX receive correct exog columns.
    - Handles LSTM input reshaping and scaler inversion.
    - Returns a flat numpy array of predictions.
    - Includes extensive debug logging, with optional iterative-step context.
    """
    import logging
    import numpy as np

    step_info = f" [iterative step {iterative_step}]" if iterative_step is not None else ""

    # -----------------------------
    # Feature alignment
    # -----------------------------
    if isinstance(X, pd.DataFrame):
        for f in expected_features:
            if f not in X.columns:
                X[f] = 0.0
        X = X[expected_features]

    logging.debug(f"[predict]{step_info} model_name={model_name}, X shape={X.shape}, expected_features={expected_features}")
    logging.debug(f"[predict]{step_info} X sample:\n{X.head()}")

    # -----------------------------
    # Meta-Ensemble
    # -----------------------------
    if "meta-ensemble" in model_name.lower() and isinstance(model, dict):
        meta_model = model.get("meta_model")
        base_models = model.get("base_models", {})
        base_features = model.get("base_features", {})
        base_preds = []

        for name, submodel in base_models.items():
            feats = base_features.get(name, expected_features)
            x_base = X.reindex(columns=feats, fill_value=0)

            logging.debug(f"[predict]{step_info} Base model '{name}' using features: {feats}")
            logging.debug(f"[predict]{step_info} x_base shape: {x_base.shape}, sample:\n{x_base.head()}")

            try:
                # ---- LSTM handling ----
                if hasattr(submodel, "layers") and any("lstm" in l.__class__.__name__.lower() for l in submodel.layers):
                    lookback = min(getattr(submodel, "lookback", 1), len(X))
                    X_seq = x_base.values[-lookback:].reshape(1, lookback, len(feats))
                    logging.debug(f"[predict]{step_info} LSTM X_seq shape: {X_seq.shape}")
                    pred_base = submodel.predict(X_seq, verbose=0).flatten()
                    if hasattr(submodel, "scaler_y"):
                        pred_base = submodel.scaler_y.inverse_transform(pred_base.reshape(-1, 1)).flatten()
                    logging.debug(f"[predict]{step_info} LSTM prediction: {pred_base}")

                # ---- ARIMA ----
                elif name.upper() == "ARIMA":
                    exog_pred = None
                    # Check if the model was originally fitted with exogenous features
                    if hasattr(submodel, "exog_names") and submodel.exog_names:
                        # Re-align features to ensure all required exog columns exist
                        exog_names = submodel.exog_names
                        x_base_reindexed = x_base.reindex(columns=exog_names, fill_value=0.0)
                        exog_pred = x_base_reindexed.values
                        logging.debug(f"[predict]{step_info} ARIMA exog shape: {exog_pred.shape}")
                        pred_base = submodel.predict(n_periods=1, X=exog_pred).flatten()
                    else:
                        logging.debug(f"[predict]{step_info} ARIMA has no exogenous features")
                        pred_base = submodel.predict(n_periods=1).flatten()
                    
                    logging.debug(f"[predict]{step_info} ARIMA prediction: {pred_base}")

                # ---- SARIMAX ----
                elif name.upper() == "SARIMAX":
                    exog = None
                    if hasattr(submodel, "exog_names") and submodel.exog_names:
                        for c in submodel.exog_names:
                            if c not in x_base.columns:
                                x_base[c] = 0.0
                            else:
                                x_base[c] = x_base[c].fillna(0.0)
                        exog = x_base[submodel.exog_names].values
                        logging.debug(f"[predict]{step_info} SARIMAX exog columns: {submodel.exog_names}, shape: {exog.shape}")
                        logging.debug(f"[predict]{step_info} SARIMAX exog sample:\n{exog[-5:]}")
                    pred_base = submodel.get_forecast(steps=1, exog=exog).predicted_mean.flatten()
                    logging.debug(f"[predict]{step_info} SARIMAX prediction: {pred_base}")

                # ---- N-BEATS and TCN handling ----
                elif name.upper() in ["N-BEATS", "NBEATS", "TCN"]:
                    # These models need 3D sequences like LSTM
                    lookback = min(getattr(submodel, "lookback", 8), len(X))
                    X_seq = x_base.values[-lookback:].reshape(1, lookback, len(feats))
                    logging.debug(f"[predict]{step_info} {name} X_seq shape: {X_seq.shape}")
                    
                    # Validate sequence shape
                    if len(X_seq.shape) != 3 or X_seq.shape[1] != lookback or X_seq.shape[2] != len(feats):
                        logging.error(f"[predict]{step_info} {name} invalid sequence shape: {X_seq.shape}")
                        pred_base = np.array([0.0])
                    else:
                        pred_base = submodel.predict(X_seq, verbose=0).flatten()
                        if hasattr(submodel, "scaler_y"):
                            pred_base = submodel.scaler_y.inverse_transform(pred_base.reshape(-1, 1)).flatten()
                    logging.debug(f"[predict]{step_info} {name} prediction: {pred_base}")

                # ---- Other models ----
                else:
                    # For LightGBM and other models that expect feature names
                    if hasattr(submodel, 'feature_names_') and hasattr(x_base, 'columns'):
                        # Ensure DataFrame has correct column names
                        x_base_df = x_base.copy()
                        if not x_base_df.columns.equals(submodel.feature_names_):
                            x_base_df = x_base_df.reindex(columns=submodel.feature_names_, fill_value=0.0)
                        pred_base = np.array(submodel.predict(x_base_df)).flatten()
                    else:
                        pred_base = np.array(submodel.predict(x_base)).flatten()
                    logging.debug(f"[predict]{step_info} Other model '{name}' prediction: {pred_base}")

                base_preds.append(pred_base)

            except Exception as e:
                logging.error(f"[predict]{step_info} Base model '{name}' failed: {e}")
                base_preds.append(np.zeros(x_base.shape[0]))

        # Stack base predictions for meta model
        try:
            meta_input = np.column_stack(base_preds)
            logging.debug(f"[predict]{step_info} Meta input shape: {meta_input.shape}, sample:\n{meta_input[:5, :]}")
            meta_pred = meta_model.predict(meta_input)
            logging.debug(f"[predict]{step_info} Meta prediction: {meta_pred}")
            return np.array(meta_pred).flatten()
        except Exception as e:
            logging.error(f"[predict]{step_info} Meta-model predict failed: {e}")
            return np.zeros((X.shape[0],))

    # -----------------------------
    # Hybrid models
    # -----------------------------
    elif "hybrid" in model_name.lower():
        # Hybrid models return a single residual model, not a dictionary
        try:
            x_sub = X.reindex(columns=expected_features, fill_value=0)
            pred = np.array(model.predict(x_sub)).flatten()
            logging.debug(f"[predict]{step_info} Hybrid model prediction: {pred}")
            return pred
        except Exception as e:
            logging.error(f"[predict]{step_info} Hybrid model failed: {e}")
            return np.zeros(X.shape[0])

    # -----------------------------
    # Single model
    # -----------------------------
    else:
        if hasattr(model, "predict"):
            x_input = X.to_numpy()

            # ---- LSTM reshape with lookback awareness ----
            if "lstm" in model_name.lower() or (
                hasattr(model, "layers") and any("lstm" in l.__class__.__name__.lower() for l in model.layers)
            ):
                lookback = getattr(model, "lookback", 1)
                lookback = min(lookback, len(X))  # safety in case fewer rows are available
                x_seq = x_input[-lookback:].reshape(1, lookback, x_input.shape[1])
                logging.debug(f"[predict]{step_info} LSTM x_seq shape: {x_seq.shape}")

                try:
                    arr = np.array(model.predict(x_seq, verbose=0)).flatten()
                    if hasattr(model, "scaler_y"):
                        arr = model.scaler_y.inverse_transform(arr.reshape(-1, 1)).flatten()
                    logging.debug(f"[predict]{step_info} LSTM prediction: {arr}")
                    return arr if arr.size > 0 else np.zeros((x_seq.shape[0],))
                except Exception as e:
                    logging.error(f"[predict]{step_info} LSTM predict failed for '{model_name}': {e}")
                    return np.zeros((x_seq.shape[0],))

            # ---- Non-LSTM models ----
            else:
                if len(x_input.shape) == 1:
                    x_input = x_input.reshape(1, -1)
                logging.debug(f"[predict]{step_info} Single model x_input shape: {x_input.shape}, sample:\n{x_input[:5, :]}")
                try:
                    arr = np.array(model.predict(x_input)).flatten()
                    logging.debug(f"[predict]{step_info} Single model prediction: {arr}")
                    return arr if arr.size > 0 else np.zeros((x_input.shape[0],))
                except Exception as e:
                    logging.error(f"[predict]{step_info} Single model predict failed for '{model_name}': {e}")
                    return np.zeros((x_input.shape[0],))
        else:
            raise ValueError(f"Model '{model_name}' does not have a predict method.")

