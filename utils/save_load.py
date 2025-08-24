from __future__ import annotations
import os
import joblib
import json
import logging
import numpy as np
import pandas as pd
from typing import Any, Tuple, Union
from pathlib import Path
from ..config import MODEL_DIR, FEATURE_COUNT
from tensorflow.keras.models import Model, Sequential


logging.basicConfig(level=logging.DEBUG, format="%(asctime)s - %(levelname)s - %(message)s")


# Set up logging
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')

# Ensure directory exists
def _ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def save_model(target: str, best_model_name: str, best_model: Any, features: list[str]) -> str:
    """Save model (with Keras support) plus metadata into MODEL_DIR."""
    # --- Input validation ---
    if not isinstance(target, str):
        raise ValueError(f"target must be a string, got {type(target)}")
    if not isinstance(best_model_name, str):
        raise ValueError(f"best_model_name must be a string, got {type(best_model_name)}")
    if best_model is None:
        raise ValueError("best_model cannot be None")
    if not isinstance(features, list) or not all(isinstance(f, str) for f in features):
        raise ValueError("features must be a list of strings")

    # --- Directory prep ---
    _ensure_dir(MODEL_DIR)
    base_path = os.path.join(MODEL_DIR, f"{target}_best_model")

    try:
        # --- Detect Keras ---
        if isinstance(best_model, (Model, Sequential)):
            keras_path = base_path + "_keras"
            logging.info(f"[{target}] Detected Keras model, saving to {keras_path}")
            best_model.save(keras_path)
            payload = {
                "target": target,
                "model_name": best_model_name,
                "model": None,  # model saved separately
                "features": features,
                "keras_path": keras_path,
            }
            meta_path = base_path + "_meta.pkl"
            joblib.dump(payload, meta_path)
            logging.info(f"[{target}] Keras model metadata saved to {meta_path}")
            return keras_path

        # --- Non-Keras (joblib pickle) ---
        else:
            path = base_path + ".pkl"
            payload = {
                "target": target,
                "model_name": best_model_name,
                "model": best_model,
                "features": features,
            }
            joblib.dump(payload, path)
            logging.info(f"[{target}] Non-Keras model saved to {path}")
            return path

    except Exception as e:
        logging.error(f"Failed to save model for {target}: {e}")
        raise


def load_model(target: str) -> Tuple[str, Any, list[str]]:
    """Load model, its name, and features from a file (with Keras support)."""
    if not isinstance(target, str):
        logging.error(f"Invalid target type: expected str, got {type(target)}")
        raise ValueError("target must be a string")

    try:
        base_path = os.path.join(MODEL_DIR, f"{target}_best_model")
        meta_path = base_path + "_meta.pkl"
        if not os.path.exists(meta_path):
            pkl_path = base_path + ".pkl"
            if not os.path.exists(pkl_path):
                logging.error(f"Model file not found for {target}")
                raise FileNotFoundError(f"Model file not found for {target}")
            payload = joblib.load(pkl_path)
        else:
            payload = joblib.load(meta_path)

        # Validate payload
        if not isinstance(payload, dict):
            logging.error(f"Invalid payload format for {target}: expected dict, got {type(payload)}")
            raise ValueError("Loaded payload must be a dictionary")
        if not all(k in payload for k in ["target", "model_name", "model", "features"]):
            logging.error(f"Missing required keys in payload for {target}: {list(payload.keys())}")
            raise ValueError("Payload missing required keys: target, model_name, model, features")
        if payload["target"] != target:
            logging.warning(f"Payload target {payload['target']} does not match requested target {target}")
        if not isinstance(payload["model_name"], str):
            logging.error("model_name must be a string")
            raise ValueError("model_name must be a string")
        if not isinstance(payload["features"], list):
            logging.error("features must be a list")
            raise ValueError("features must be a list")
        if not all(isinstance(f, str) for f in payload["features"]):
            logging.error("All features must be strings")
            raise ValueError("All features must be strings")

        # Reload Keras model if necessary
        model = payload["model"]
        if model is None and "keras_path" in payload:
            keras_path = payload["keras_path"]
            if not os.path.exists(keras_path):
                logging.error(f"Keras model path missing: {keras_path}")
                raise FileNotFoundError(f"Keras model path not found: {keras_path}")
            from tensorflow.keras.models import load_model
            logging.info(f"[{target}] Loading Keras model from {keras_path}")
            model = load_model(keras_path)

        # Check for critical features
        critical_features = ['exog_week', 'exog_month', 'is_holiday']
        missing_features = [f for f in critical_features if f not in payload["features"]]
        if missing_features:
            logging.warning(f"Critical features missing in loaded model for {target}: {missing_features}")

        logging.info(f"[{target}] Loaded model with {len(payload['features'])} features")
        return payload["model_name"], model, payload["features"]

    except Exception as e:
        logging.error(f"Failed to load model for {target}: {e}")
        raise

def is_hybrid(model_name: str) -> bool:
    return "hybrid" in model_name.lower() or "meta-ensemble" in model_name.lower()


def predict(model_name: str, model: Union[Any, dict], X: pd.DataFrame, expected_features: list[str]) -> Any:
    """Unified predict interface for single, hybrid, and meta-ensemble models, aligning features and handling multi-step forecasts."""

    import numpy as np
    import pandas as pd

    # -----------------------------
    # Align features
    # -----------------------------
    if isinstance(X, pd.DataFrame):
        missing = [f for f in expected_features if f not in X.columns]
        extra = [f for f in X.columns if f not in expected_features]
        for f in missing:
            X[f] = 0  # fill missing features with 0
        if extra:
            X = X[expected_features]  # drop extra
    elif isinstance(X, dict):
        # For hybrid/meta-ensemble with dict inputs, align each separately
        for k in X:
            missing = [f for f in expected_features if f not in X[k].columns]
            for f in missing:
                X[k][f] = 0
            X[k] = X[k][expected_features]

    n_steps = max(1, int(X.shape[0]))  # ensure n_periods is int

    # -----------------------------
    # META-ENSEMBLE
    # -----------------------------
    if "meta-ensemble" in model_name.lower() and isinstance(model, dict):
        base_models = model.get("base_models", {})
        meta_model = model.get("meta_model", None)
        base_preds = []

        for name, submodel in base_models.items():
            x = X if not isinstance(X, dict) else X.get(name, X)
            if hasattr(submodel, "forecast"):  # ARIMA/SARIMAX
                pred = submodel.forecast(steps=n_steps)
            elif hasattr(submodel, "predict"):
                x_input = x.to_numpy() if isinstance(x, pd.DataFrame) else x
                pred = submodel.predict(x_input)
            else:
                pred = float(submodel)
            if isinstance(pred, (np.ndarray, pd.Series)):
                pred = np.array(pred).flatten()[-1]
            base_preds.append(pred)

        meta_input = np.array(base_preds).reshape(1, -1)
        return float(meta_model.predict(meta_input).flatten()[0])

    # -----------------------------
    # HYBRID
    # -----------------------------
    elif "hybrid" in model_name.lower() and isinstance(model, dict):
        preds = {}
        for name, submodel in model.items():
            x = X if not isinstance(X, dict) else X.get(name, X)
            if hasattr(submodel, "forecast"):  # ARIMA/SARIMAX
                pred = submodel.forecast(steps=n_steps)
            elif hasattr(submodel, "predict"):
                x_input = x.to_numpy() if isinstance(x, pd.DataFrame) else x
                pred = submodel.predict(x_input)
            else:
                pred = float(submodel)
            if isinstance(pred, (np.ndarray, pd.Series)):
                pred = np.array(pred).flatten()[-1]
            preds[name] = pred
        return preds

    # -----------------------------
    # SINGLE MODEL (Keras / Sklearn / ARIMA / Prophet)
    # -----------------------------
    else:
        # ARIMA/SARIMAX
        if hasattr(model, "forecast"):
            return model.forecast(steps=n_steps)

        # Prophet
        if hasattr(model, "predict") and hasattr(model, "history"):
            # Prophet expects a DataFrame with 'ds' column
            future = X.copy()
            if 'ds' not in future.columns:
                future['ds'] = pd.date_range(start=model.history['ds'].max() + pd.Timedelta(days=1), periods=n_steps, freq='D')
            pred_df = model.predict(future)
            if 'yhat' in pred_df:
                return float(pred_df['yhat'].values[-1])
            return float(pred_df.values.flatten()[-1])

        # Sklearn / Keras / LSTM
        if hasattr(model, "predict"):
            x_input = X.to_numpy() if isinstance(X, pd.DataFrame) else X
            if len(x_input.shape) == 1:
                x_input = x_input.reshape(1, -1)
            elif len(x_input.shape) == 2 and "lstm" in model_name.lower():
                x_input = x_input.reshape((x_input.shape[0], 1, x_input.shape[1]))
            pred = model.predict(x_input)
            if isinstance(pred, (np.ndarray, pd.Series)) and pred.size == 1:
                return float(pred.flatten()[0])
            return pred

        # Fallback scalar
        return float(model)
