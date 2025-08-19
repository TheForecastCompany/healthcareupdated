from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
import logging

from ..utils.metrics import evaluate_model
from ..config import METRIC

# Set up logging
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')

def run_meta_ensemble(oof_preds_by_model: dict[str, pd.Series], oof_true: pd.Series):
    """
    Train a meta-ensemble using HistGradientBoostingRegressor on OOF predictions from base models.
    Validates inputs, handles NaNs, and ensures finite predictions with robust index alignment.
    """
    if not oof_preds_by_model or not isinstance(oof_true, pd.Series):
        logging.error("Invalid input: oof_preds_by_model is empty or oof_true is not a Series")
        raise ValueError("oof_preds_by_model must be non-empty and oof_true must be a pd.Series")

    # Find common indices across OOF predictions and true values
    common_idx = oof_true.index
    for name, s in oof_preds_by_model.items():
        if not isinstance(s, pd.Series):
            logging.error(f"OOF predictions for model {name} is not a Series: {type(s)}")
            raise ValueError(f"OOF predictions for {name} must be a pd.Series")
        common_idx = common_idx.intersection(s.index)

    if common_idx is None or len(common_idx) == 0:
        logging.error("No overlapping OOF indices across models and true values")
        raise ValueError("No overlapping OOF indices across models and true values")

    # Stack OOF predictions into X matrix
    try:
        X = np.column_stack([oof_preds_by_model[name].loc[common_idx].values for name in oof_preds_by_model])
        y = oof_true.loc[common_idx].values
    except Exception as e:
        logging.error(f"Failed to stack OOF predictions: {e}")
        raise

    # Impute NaNs
    imputer = SimpleImputer(strategy='mean')
    try:
        X = imputer.fit_transform(X)
        y = np.nan_to_num(y, nan=np.nanmean(y), posinf=np.nanmean(y), neginf=np.nanmean(y))
    except Exception as e:
        logging.error(f"NaN imputation failed: {e}")
        raise

    # Validate for non-finite values
    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
        logging.warning("Non-finite values detected after imputation, replacing with mean")
        X = np.nan_to_num(X, nan=np.nanmean(X), posinf=np.nanmean(X), neginf=np.nanmean(X))
        y = np.nan_to_num(y, nan=np.nanmean(y), posinf=np.nanmean(y), neginf=np.nanmean(y))

    # Train meta-model
    try:
        meta_model = HistGradientBoostingRegressor(random_state=42)
        meta_model.fit(X, y)
        meta_preds = pd.Series(meta_model.predict(X), index=common_idx, name="meta_pred")
        logging.debug(f"Meta-model predictions shape: {meta_preds.shape}")
    except Exception as e:
        logging.error(f"Meta-model training failed: {e}")
        mean_value = np.nanmean(y) if np.isfinite(np.nanmean(y)) else 0.0
        meta_preds = pd.Series(np.full(len(common_idx), mean_value), index=common_idx, name="meta_pred")
        meta_model = None

    # Evaluate metrics
    metrics = evaluate_model(y, meta_preds.values)
    logging.debug(f"Meta-ensemble metrics: {metrics}")

    return metrics, meta_preds, meta_model, common_idx


def select_best(results_dict: dict, metric: str = METRIC):
    """
    Select the best model based on the specified metric.
    Handles edge cases where results_dict is empty or metrics are missing.
    """
    if not results_dict:
        logging.error("results_dict is empty")
        raise ValueError("results_dict is empty")

    try:
        # Filter models with valid metric values
        valid_models = [
            (name, result) for name, result in results_dict.items()
            if metric in result[0] and np.isfinite(result[0][metric])
        ]
        if not valid_models:
            logging.error(f"No models have valid {metric} values")
            raise ValueError(f"No models have valid {metric} values")
        
        best_model = max(valid_models, key=lambda x: x[1][0][metric])
        logging.debug(f"Selected best model: {best_model[0]} with {metric}: {best_model[1][0][metric]}")
        return best_model
    except (KeyError, ValueError) as e:
        logging.error(f"Failed to select best model: {e}")
        # Fallback to first model with a default metric value
        for name, result in results_dict.items():
            if metric in result[0]:
                logging.warning(f"Falling back to model {name} with {metric}: {result[0][metric]}")
                return name, result
        raise ValueError(f"Could not select best model based on metric {metric}")