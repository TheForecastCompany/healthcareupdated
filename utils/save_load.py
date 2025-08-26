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

def save_model(target: str, best_model_name: str, best_model: Any, features: list[str]) -> str:
    """Save model (Keras, sklearn, hybrid, or meta-ensemble) plus metadata."""
    import os, logging, joblib
    from tensorflow.keras.models import Model, Sequential

    if not os.path.exists(MODEL_DIR):
        os.makedirs(MODEL_DIR, exist_ok=True)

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
            joblib.dump(payload, base_path + "_meta.pkl")
            return keras_path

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
            payload = {
                "target": target,
                "model_name": best_model_name,
                "model": best_model,
                "features": features,
            }
            path = base_path + ".pkl"
            joblib.dump(payload, path)
            return path

    except Exception as e:
        logging.error(f"Failed to save model for {target}: {e}", exc_info=True)
        raise


def load_model(target: str) -> tuple[str, Any, list[str]]:
    """Load model, name, and features (supports Keras, sklearn, hybrid, meta-ensemble)."""
    import os, logging, joblib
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

        if not isinstance(payload, dict):
            raise ValueError("Loaded payload must be a dictionary")
        if not all(k in payload for k in ["target", "model_name", "model", "features"]):
            raise ValueError("Payload missing required keys")

        model = payload["model"]

        # --- Keras handling ---
        if model is None and "keras_path" in payload:
            from tensorflow.keras.models import load_model
            model = load_model(payload["keras_path"])

        # --- Meta-ensemble validation ---
        if isinstance(model, dict) and all(k in model for k in ["meta_model", "base_models", "base_features"]):
            logging.debug(f"[load_model] Loaded meta-ensemble for '{target}' with keys: {list(model.keys())}")

        return payload["model_name"], model, payload["features"]

    except Exception as e:
        logging.error(f"Failed to load model for {target}: {e}", exc_info=True)
        raise

def is_hybrid(model_name: str) -> bool:
    return "hybrid" in model_name.lower() or "meta-ensemble" in model_name.lower()


# ---------------------------
# Predict Wrapper
# ---------------------------
def predict(
    model_name: str,
    model: 'Union[Any, dict]',
    X: 'pd.DataFrame',
    expected_features: list[str]
) -> np.ndarray:
    """Unified predict interface for single, hybrid, and meta-ensemble models.
    Always returns a flat numpy array of predictions.
    Adds debug logging and guards against empty predictions and feature mismatch.
    """
    import logging
    import numpy as np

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

    logging.debug(f"[predict] model_name={model_name}, X shape={getattr(X, 'shape', None)}, expected_features={expected_features}")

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
            logging.debug(f"[predict] Base model '{name}' type: {type(submodel)}, "
                f"x_base shape: {getattr(x_base, 'shape', None)}, "
                f"expected feats: {feats}, "
                f"x_base columns: {getattr(x_base, 'columns', None)}")
            # Check for missing or all-NaN columns
            if isinstance(x_base, pd.DataFrame):
                nan_cols = x_base.columns[x_base.isna().all()].tolist()
                if nan_cols:
                    logging.warning(f"[predict] Base model '{name}' x_base has all-NaN columns: {nan_cols}")
                if x_base.shape[1] == 0:
                    logging.warning(f"[predict] Base model '{name}' x_base has zero columns, skipping.")
                    base_preds.append(np.zeros(x_base.shape[0]))
                    continue
            if not hasattr(submodel, "predict"):
                logging.warning(f"[predict] Base model '{name}' has no predict method, skipping.")
                base_preds.append(np.zeros(x_base.shape[0]))
                continue
            try:
                pred = submodel.predict(x_base)
            except Exception as e:
                logging.warning(f"[predict] Base model '{name}' failed, trying xgboost fallback: {e}")
                try:
                    import xgboost as xgb
                    pred = submodel.predict(xgb.DMatrix(x_base))
                except Exception as e2:
                    logging.error(f"[predict] Base model '{name}' xgboost fallback failed: {e2}")
                    base_preds.append(np.zeros(x_base.shape[0]))
                    continue
            arr = np.array(pred).flatten()
            logging.debug(f"[predict] Base model '{name}' pred shape: {arr.shape}, values: {arr}")
            if arr.size > 0:
                base_preds.append(arr)
            else:
                logging.warning(f"[predict] Base model '{name}' produced empty prediction, using zeros.")
                base_preds.append(np.zeros(x_base.shape[0]))

        if not base_preds or any(len(bp) == 0 for bp in base_preds):
            logging.warning(f"[predict] No valid base_preds for meta-ensemble '{model_name}', returning zeros.")
            return np.zeros((X.shape[0],))

        try:
            meta_input = np.column_stack(base_preds)
        except Exception as e:
            logging.error(f"[predict] np.column_stack failed for meta-ensemble '{model_name}': {e}")
            return np.zeros((X.shape[0],))

        try:
            pred = meta_model.predict(meta_input)
            arr = np.array(pred).flatten()
            logging.debug(f"[predict] Meta-model pred shape: {arr.shape}, values: {arr}")
            return arr if arr.size > 0 else np.zeros((X.shape[0],))
        except Exception as e:
            logging.error(f"[predict] Meta-model predict failed for '{model_name}': {e}")
            return np.zeros((X.shape[0],))

    # -----------------------------
    # HYBRID
    # -----------------------------
    elif "hybrid" in model_name.lower() and isinstance(model, dict):
        preds = []
        for name, submodel in model.items():
            x_sub = X if isinstance(X, pd.DataFrame) else X.get(name, X)
            logging.debug(f"[predict] Hybrid submodel '{name}' x_sub shape: {getattr(x_sub, 'shape', None)}")
            if not hasattr(submodel, "predict"):
                logging.warning(f"[predict] Hybrid submodel '{name}' has no predict method, skipping.")
                preds.append(np.zeros(x_sub.shape[0]))
                continue
            try:
                pred = submodel.predict(x_sub)
            except Exception as e:
                logging.warning(f"[predict] Hybrid submodel '{name}' failed: {e}")
                pred = np.zeros(x_sub.shape[0])
            arr = np.array(pred).flatten()
            logging.debug(f"[predict] Hybrid submodel '{name}' pred shape: {arr.shape}, values: {arr}")
            if arr.size > 0:
                preds.append(arr)
            else:
                preds.append(np.zeros(x_sub.shape[0]))
        if not preds or any(len(p) == 0 for p in preds):
            logging.warning(f"[predict] No valid preds for hybrid '{model_name}', returning zeros.")
            return np.zeros((X.shape[0],))
        try:
            result = np.mean(np.column_stack(preds), axis=1)
            logging.debug(f"[predict] Hybrid mean pred shape: {result.shape}, values: {result}")
            return result
        except Exception as e:
            logging.error(f"[predict] Hybrid np.column_stack failed: {e}")
            return np.zeros((X.shape[0],))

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
            logging.debug(f"[predict] Single model x_input shape: {x_input.shape}")
            try:
                pred = model.predict(x_input)
                arr = np.array(pred).flatten()
                logging.debug(f"[predict] Single model pred shape: {arr.shape}, values: {arr}")
                return arr if arr.size > 0 else np.zeros((x_input.shape[0],))
            except Exception as e:
                logging.error(f"[predict] Single model predict failed for '{model_name}': {e}")
                return np.zeros((x_input.shape[0],))
        else:
            raise ValueError(f"Model {model_name} does not have a predict method.")