from __future__ import annotations
import os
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


# ---------------------------
# Save Model
# ---------------------------
def save_model(target: str, best_model_name: str, best_model: Any, features: list[str]) -> str:
    """Save model (Keras, sklearn, hybrid, or meta-ensemble) plus metadata."""
    if not isinstance(target, str) or not isinstance(best_model_name, str):
        raise ValueError("target and best_model_name must be strings")
    if best_model is None:
        raise ValueError("best_model cannot be None")
    if not isinstance(features, list) or not all(isinstance(f, str) for f in features):
        raise ValueError("features must be a list of strings")

    _ensure_dir(MODEL_DIR)
    base_path = os.path.join(MODEL_DIR, f"{target}_best_model")

    try:
        # --- Keras ---
        if isinstance(best_model, (Model, Sequential)):
            keras_path = base_path + "_keras"
            best_model.save(keras_path)
            payload = {
                "target": target,
                "model_name": best_model_name,
                "model": None,
                "features": features,
                "keras_path": keras_path,
            }
            meta_path = base_path + "_meta.pkl"
            joblib.dump(payload, meta_path)
            return keras_path

        # --- Dict-based (hybrid/meta-ensemble) or sklearn/xgb/lightgbm ---
        else:
            path = base_path + ".pkl"
            payload = {
                "target": target,
                "model_name": best_model_name,
                "model": best_model,
                "features": features,
            }
            joblib.dump(payload, path)
            return path

    except Exception as e:
        logging.error(f"Failed to save model for {target}: {e}")
        raise


# ---------------------------
# Load Model
# ---------------------------
def load_model(target: str) -> Tuple[str, Any, list[str]]:
    """Load model, name, and features (supports Keras, sklearn, hybrid, meta-ensemble)."""
    base_path = os.path.join(MODEL_DIR, f"{target}_best_model")
    meta_path = base_path + "_meta.pkl"

    try:
        if os.path.exists(meta_path):
            payload = joblib.load(meta_path)
        else:
            pkl_path = base_path + ".pkl"
            if not os.path.exists(pkl_path):
                raise FileNotFoundError(f"Model file not found for {target}")
            payload = joblib.load(pkl_path)

        # --- Validate ---
        if not isinstance(payload, dict):
            raise ValueError("Loaded payload must be a dictionary")
        if not all(k in payload for k in ["target", "model_name", "model", "features"]):
            raise ValueError("Payload missing required keys")

        model = payload["model"]
        if model is None and "keras_path" in payload:
            from tensorflow.keras.models import load_model
            keras_path = payload["keras_path"]
            model = load_model(keras_path)

        return payload["model_name"], model, payload["features"]

    except Exception as e:
        logging.error(f"Failed to load model for {target}: {e}")
        raise


def is_hybrid(model_name: str) -> bool:
    return "hybrid" in model_name.lower() or "meta-ensemble" in model_name.lower()


# ---------------------------
# Predict Wrapper
# ---------------------------
def predict(
    model_name: str,
    model: Union[Any, dict],
    X: pd.DataFrame,
    expected_features: list[str]
) -> np.ndarray:
    """Unified predict interface for single, hybrid, and meta-ensemble models.
    Always returns a flat numpy array of predictions.
    """

    # -----------------------------
    # Feature Alignment
    # -----------------------------
    if isinstance(X, pd.DataFrame):
        for f in expected_features:
            if f not in X.columns:
                X[f] = 0
        X = X[expected_features]

    elif isinstance(X, dict):
        for k in X:
            for f in expected_features:
                if f not in X[k].columns:
                    X[k][f] = 0
            X[k] = X[k][expected_features]

    # -----------------------------
    # META-ENSEMBLE
    # -----------------------------
    if "meta-ensemble" in model_name.lower() and isinstance(model, dict):
        base_models = model.get("base_models", {})
        meta_model = model.get("meta_model", None)
        base_features = model.get("base_features", {})

        base_preds = []
        for name, submodel in base_models.items():
            feats = base_features.get(name, expected_features)
            x_base = X[feats] if isinstance(X, pd.DataFrame) else X.get(name, X)
            try:
                pred = submodel.predict(x_base)
            except Exception:
                import xgboost as xgb
                pred = submodel.predict(xgb.DMatrix(x_base))
            base_preds.append(np.array(pred).flatten())

        meta_input = np.column_stack(base_preds)
        pred = meta_model.predict(meta_input)
        return np.array(pred).flatten()

    # -----------------------------
    # HYBRID
    # -----------------------------
    elif "hybrid" in model_name.lower() and isinstance(model, dict):
        preds = []
        for name, submodel in model.items():
            x_sub = X if isinstance(X, pd.DataFrame) else X.get(name, X)
            pred = submodel.predict(x_sub)
            preds.append(np.array(pred).flatten())
        # Default: average hybrid outputs
        return np.mean(np.column_stack(preds), axis=1)

    # -----------------------------
    # SINGLE MODEL
    # -----------------------------
    else:
        if hasattr(model, "predict"):
            x_input = X.to_numpy() if isinstance(X, pd.DataFrame) else X
            if len(x_input.shape) == 1:
                x_input = x_input.reshape(1, -1)
            elif len(x_input.shape) == 2 and "lstm" in model_name.lower():
                x_input = x_input.reshape((x_input.shape[0], 1, x_input.shape[1]))
            pred = model.predict(x_input)
            return np.array(pred).flatten()
        else:
            raise ValueError(f"Model {model_name} does not have a predict method.")
