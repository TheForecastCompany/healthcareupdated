from __future__ import annotations
import os
import joblib
from typing import Any, Tuple
import logging

from ..config import MODEL_DIR, FEATURE_COUNT

# Set up logging
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')

def _ensure_dir(path: str) -> None:
    """Create directory if it does not exist."""
    try:
        if not isinstance(path, str):
            logging.error(f"Invalid path type: expected str, got {type(path)}")
            raise ValueError("path must be a string")
        os.makedirs(path, exist_ok=True)
        logging.debug(f"Ensured directory exists: {path}")
    except Exception as e:
        logging.error(f"Failed to create directory {path}: {e}")
        raise

def save_model(target: str, best_model_name: str, best_model: Any, features: list[str]) -> str:
    """Save model, its name, target, and features to a file."""
    # Validate inputs
    if not isinstance(target, str):
        logging.error(f"Invalid target type: expected str, got {type(target)}")
        raise ValueError("target must be a string")
    if not isinstance(best_model_name, str):
        logging.error(f"Invalid model_name type: expected str, got {type(best_model_name)}")
        raise ValueError("best_model_name must be a string")
    if best_model is None:
        logging.error(f"Cannot save None model for target {target}")
        raise ValueError("best_model cannot be None")
    if not isinstance(features, list):
        logging.error(f"Invalid features type: expected list, got {type(features)}")
        raise ValueError("features must be a list")
    if not all(isinstance(f, str) for f in features):
        logging.error(f"Invalid feature types in list: all must be strings")
        raise ValueError("All features must be strings")

    # Validate feature count
    expected_features = FEATURE_COUNT  # From config.py
    if len(features) != expected_features:
        logging.warning(f"Feature count mismatch for {target}: expected {expected_features}, got {len(features)}")

    # Check for critical features
    critical_features = ['exog_week', 'exog_month', 'exog_dow', 'exog_is_weekend', 'is_holiday']
    missing_features = [f for f in critical_features if f not in features]
    if missing_features:
        logging.warning(f"Critical features missing for {target}: {missing_features}")

    try:
        _ensure_dir(MODEL_DIR)
        path = os.path.join(MODEL_DIR, f"{target}_best_model.pkl")
        payload = {
            "target": target,
            "model_name": best_model_name,
            "model": best_model,
            "features": features,
        }
        joblib.dump(payload, path)
        logging.info(f"[{target}] Model saved to {path} with {len(features)} features")
        return path
    except Exception as e:
        logging.error(f"Failed to save model for {target} to {path}: {e}")
        raise

def load_model(target: str) -> Tuple[str, Any, list[str]]:
    """Load model, its name, and features from a file."""
    if not isinstance(target, str):
        logging.error(f"Invalid target type: expected str, got {type(target)}")
        raise ValueError("target must be a string")

    try:
        path = os.path.join(MODEL_DIR, f"{target}_best_model.pkl")
        if not os.path.exists(path):
            logging.error(f"Model file not found for {target} at {path}")
            raise FileNotFoundError(f"Model file not found: {path}")
        payload = joblib.load(path)
        
        # Validate payload
        if not isinstance(payload, dict):
            logging.error(f"Invalid payload format for {target}: expected dict, got {type(payload)}")
            raise ValueError("Loaded payload must be a dictionary")
        if not all(key in payload for key in ["target", "model_name", "model", "features"]):
            logging.error(f"Missing required keys in payload for {target}: {list(payload.keys())}")
            raise ValueError("Payload missing required keys: target, model_name, model, features")
        if payload["target"] != target:
            logging.warning(f"Payload target {payload['target']} does not match requested target {target}")
        if not isinstance(payload["model_name"], str):
            logging.error(f"Invalid model_name type in payload for {target}: expected str, got {type(payload['model_name'])}")
            raise ValueError("model_name must be a string")
        if payload["model"] is None:
            logging.error(f"Loaded None model for {target}")
            raise ValueError("Loaded model cannot be None")
        if not isinstance(payload["features"], list):
            logging.error(f"Invalid features type in payload for {target}: expected list, got {type(payload['features'])}")
            raise ValueError("features must be a list")
        if not all(isinstance(f, str) for f in payload["features"]):
            logging.error(f"Invalid feature types in payload for {target}: all must be strings")
            raise ValueError("All features must be strings")

        # Check for critical features
        critical_features = ['exog_week', 'exog_month', 'exog_dow', 'exog_is_weekend', 'is_holiday']
        missing_features = [f for f in critical_features if f not in payload["features"]]
        if missing_features:
            logging.warning(f"Critical features missing in loaded model for {target}: {missing_features}")

        logging.info(f"[{target}] Loaded model from {path} with {len(payload['features'])} features")
        return payload["model_name"], payload["model"], payload["features"]
    except Exception as e:
        logging.error(f"Failed to load model for {target} from {path}: {e}")
        raise