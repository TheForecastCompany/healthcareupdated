from __future__ import annotations
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import pandas as pd
import logging

# Set up logging
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')

def evaluate_model(y_true: pd.Series | np.ndarray, y_pred: pd.Series | np.ndarray | dict) -> dict:
    """
    Compute common regression metrics safely for hospital ER admissions predictions.
    Handles edge cases like NaNs, zeros, constant series, and dict/array/Series outputs.
    """
    
    # -----------------------------
    # Flatten/average predictions if dict
    # -----------------------------
    if isinstance(y_pred, dict):
        try:
            pred_values = [
                v.flatten()[0] if hasattr(v, "flatten") else v
                for v in y_pred.values()
            ]
            y_pred = float(np.mean(pred_values))
        except Exception as e:
            logging.warning(f"Failed to flatten dict prediction, using NaN: {e}")
            y_pred = np.nan

    # Convert Series/list to numpy arrays
    if isinstance(y_true, pd.Series) or isinstance(y_true, list):
        y_true = np.array(y_true)
    if isinstance(y_pred, pd.Series) or isinstance(y_pred, list):
        y_pred = np.array(y_pred)

    # If scalar after dict flattening, broadcast to match y_true
    if np.isscalar(y_pred):
        y_pred = np.full_like(y_true, fill_value=y_pred, dtype=float)

    # Validate length
    if len(y_true) != len(y_pred):
        logging.error(f"Length mismatch: y_true={len(y_true)}, y_pred={len(y_pred)}")
        raise ValueError("y_true and y_pred must have the same length")

    # Handle NaNs/Infs with mean imputation
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if not np.any(mask):
        logging.warning("All values are NaN or infinite, returning NaN metrics")
        return {"r2": np.nan, "mae": np.nan, "rmse": np.nan, "corr": np.nan, "mape": np.nan}

    y_true_clean = y_true[mask]
    y_pred_clean = y_pred[mask]

    # Impute remaining NaNs/Infs
    y_true = np.where(np.isfinite(y_true), y_true, float(np.mean(y_true_clean)))
    y_pred = np.where(np.isfinite(y_pred), y_pred, float(np.mean(y_pred_clean)))

    metrics = {}

    # -----------------------------
    # R²
    # -----------------------------
    try:
        if np.std(y_true) < 1e-8 or np.std(y_pred) < 1e-8:
            logging.warning("Constant series in R² calculation, setting r2=NaN")
            metrics["r2"] = np.nan
        else:
            metrics["r2"] = r2_score(y_true, y_pred)
    except Exception as e:
        logging.error(f"R² calculation failed: {e}")
        metrics["r2"] = np.nan

    # -----------------------------
    # MAE
    # -----------------------------
    try:
        metrics["mae"] = mean_absolute_error(y_true, y_pred)
    except Exception as e:
        logging.error(f"MAE calculation failed: {e}")
        metrics["mae"] = np.nan

    # -----------------------------
    # RMSE
    # -----------------------------
    try:
        metrics["rmse"] = np.sqrt(mean_squared_error(y_true, y_pred))
    except Exception as e:
        logging.error(f"RMSE calculation failed: {e}")
        metrics["rmse"] = np.nan

    # -----------------------------
    # Correlation
    # -----------------------------
    try:
        if np.std(y_true) < 1e-8 or np.std(y_pred) < 1e-8:
            logging.warning("Constant series in correlation calculation, setting corr=NaN")
            metrics["corr"] = np.nan
        else:
            metrics["corr"] = np.corrcoef(y_true, y_pred)[0, 1]
    except Exception as e:
        logging.error(f"Correlation calculation failed: {e}")
        metrics["corr"] = np.nan

    # -----------------------------
    # MAPE
    # -----------------------------
    try:
        nonzero_mask = np.abs(y_true) > 1e-8
        if np.any(nonzero_mask):
            metrics["mape"] = np.mean(
                np.abs((y_true[nonzero_mask] - y_pred[nonzero_mask]) / y_true[nonzero_mask])
            ) * 100
        else:
            logging.warning("No non-zero values in y_true for MAPE, setting mape=NaN")
            metrics["mape"] = np.nan
    except Exception as e:
        logging.error(f"MAPE calculation failed: {e}")
        metrics["mape"] = np.nan

    return metrics

