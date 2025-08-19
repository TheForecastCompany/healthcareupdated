from __future__ import annotations
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import pandas as pd
import logging

# Set up logging
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')

def evaluate_model(y_true: pd.Series | np.ndarray, y_pred: pd.Series | np.ndarray) -> dict:
    """
    Compute common regression metrics safely for hospital ER admissions predictions.
    Handles edge cases like NaNs, zeros, and constant series.
    """
    # Validate inputs
    if not isinstance(y_true, (pd.Series, np.ndarray)) or not isinstance(y_pred, (pd.Series, np.ndarray)):
        logging.error(f"Invalid input types: y_true={type(y_true)}, y_pred={type(y_pred)}")
        raise ValueError("y_true and y_pred must be pandas Series or numpy arrays")

    # Handle pandas Series with index alignment
    if isinstance(y_true, pd.Series) and isinstance(y_pred, pd.Series):
        if not y_true.index.equals(y_pred.index):
            logging.error(f"Index mismatch between y_true and y_pred: {y_true.index} vs {y_pred.index}")
            raise ValueError("y_true and y_pred must have identical indices")
        y_true = y_true.values
        y_pred = y_pred.values
    else:
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)

    if len(y_true) != len(y_pred):
        logging.error(f"Length mismatch: y_true={len(y_true)}, y_pred={len(y_pred)}")
        raise ValueError("y_true and y_pred must have the same length")

    if len(y_true) == 0:
        logging.error("Empty input arrays provided")
        raise ValueError("y_true and y_pred must not be empty")

    # Handle NaNs and infinite values with mean imputation
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if not np.any(mask):
        logging.warning("All values are NaN or infinite, returning NaN metrics")
        return {"r2": np.nan, "mae": np.nan, "rmse": np.nan, "corr": np.nan, "mape": np.nan}

    y_true_clean = y_true[mask]
    y_pred_clean = y_pred[mask]
    
    # Impute NaNs and infinities with mean of non-NaN values
    true_mean = float(np.mean(y_true_clean)) if len(y_true_clean) > 0 else 0.0
    pred_mean = float(np.mean(y_pred_clean)) if len(y_pred_clean) > 0 else 0.0
    y_true = np.where(np.isfinite(y_true), y_true, true_mean)
    y_pred = np.where(np.isfinite(y_pred), y_pred, pred_mean)

    metrics = {}
    
    try:
        # R² score
        if np.std(y_true) < 1e-8 or np.std(y_pred) < 1e-8:
            logging.warning("Constant series in R² calculation, setting r2=NaN")
            metrics["r2"] = np.nan
        else:
            metrics["r2"] = r2_score(y_true, y_pred)
            logging.debug(f"R² score: {metrics['r2']:.4f}")
    except Exception as e:
        logging.error(f"R² calculation failed: {e}")
        metrics["r2"] = np.nan

    try:
        # MAE
        metrics["mae"] = mean_absolute_error(y_true, y_pred)
        logging.debug(f"MAE: {metrics['mae']:.4f}")
    except Exception as e:
        logging.error(f"MAE calculation failed: {e}")
        metrics["mae"] = np.nan

    try:
        # RMSE
        metrics["rmse"] = np.sqrt(mean_squared_error(y_true, y_pred))
        logging.debug(f"RMSE: {metrics['rmse']:.4f}")
    except Exception as e:
        logging.error(f"RMSE calculation failed: {e}")
        metrics["rmse"] = np.nan

    try:
        # Correlation
        if np.std(y_true) < 1e-8 or np.std(y_pred) < 1e-8:
            logging.warning("Constant series in correlation calculation, setting corr=NaN")
            metrics["corr"] = np.nan
        else:
            metrics["corr"] = np.corrcoef(y_true, y_pred)[0, 1]
            logging.debug(f"Correlation: {metrics['corr']:.4f}")
    except Exception as e:
        logging.error(f"Correlation calculation failed: {e}")
        metrics["corr"] = np.nan

    try:
        # MAPE
        nonzero_mask = np.abs(y_true) > 1e-8
        if np.any(nonzero_mask):
            metrics["mape"] = np.mean(np.abs((y_true[nonzero_mask] - y_pred[nonzero_mask]) / y_true[nonzero_mask])) * 100
            logging.debug(f"MAPE: {metrics['mape']:.4f}")
        else:
            logging.warning("No non-zero values in y_true for MAPE, setting mape=NaN")
            metrics["mape"] = np.nan
    except Exception as e:
        logging.error(f"MAPE calculation failed: {e}")
        metrics["mape"] = np.nan

    return metrics
