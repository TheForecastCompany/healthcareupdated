from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
import logging
import os
import joblib

from ..utils.metrics import evaluate_model
from ..config import METRIC, MODEL_DIR

# Set up logging
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')

def run_meta_ensemble(oof_preds_by_model: dict[str, pd.Series], oof_true: pd.Series):
    """
    Train a meta-ensemble using HistGradientBoostingRegressor on OOF predictions from base models.
    Validates inputs, handles NaNs, and ensures finite predictions with robust index alignment.

    Returns:
        metrics: dict of evaluation metrics
        meta_preds: pd.Series of meta predictions on OOF
        meta_package: dict containing the meta-model, base model names, and imputer
        common_idx: pd.Index of aligned samples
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

        # Wrap with metadata so we can reconstruct later
        meta_package = {
            "meta_model": meta_model,
            "base_model_names": list(oof_preds_by_model.keys()),
            "imputer": imputer,
        }

    except Exception as e:
        logging.error(f"Meta-model training failed: {e}")
        mean_value = np.nanmean(y) if np.isfinite(np.nanmean(y)) else 0.0
        meta_preds = pd.Series(np.full(len(common_idx), mean_value), index=common_idx, name="meta_pred")
        meta_package = None

    # Evaluate metrics
    metrics = evaluate_model(y, meta_preds.values)
    logging.debug(f"Meta-ensemble metrics: {metrics}")

    return metrics, meta_preds, meta_package, common_idx


def select_best(results_dict: dict, target: str, save_dir: str = MODEL_DIR):
    """
    Pick the best model for a given target based on METRIC from config.py and save it.

    Args:
        results_dict: dict mapping model_name -> (metrics, preds, model_or_package, ...)
        target: str, the target column (e.g., 'arrivals')
        save_dir: str, directory to save .pkl models
    Returns:
        (best_model_name, best_result)
    """
    if not results_dict:
        logging.error(f"[{target}] results_dict is empty")
        raise ValueError("results_dict is empty")

    try:
        # Only keep models with the metric and valid values
        valid_models = [
            (name, result) for name, result in results_dict.items()
            if METRIC in result[0] and np.isfinite(result[0][METRIC])
        ]
        if not valid_models:
            logging.error(f"[{target}] No models with valid {METRIC}")
            raise ValueError(f"No models with valid {METRIC} for {target}")

        # For r² we want max, for error metrics (rmse, mae) we want min
        if METRIC.lower() in ["r2", "r²", "corr", "correlation"]:
            best_model_name, best_result = max(valid_models, key=lambda x: x[1][0][METRIC])
        else:
            best_model_name, best_result = min(valid_models, key=lambda x: x[1][0][METRIC])

        best_val = best_result[0][METRIC]
        logging.debug(f"[{target}] Best model: {best_model_name} ({METRIC}={best_val:.4f})")

        # Save the model (wrapper if meta, raw otherwise)
        model_obj = best_result[2] if len(best_result) >= 3 else None
        if model_obj is not None:
            os.makedirs(save_dir, exist_ok=True)
            filepath = os.path.join(save_dir, f"{target}_best_model_{best_model_name}.pkl")

            if best_model_name == "meta":
                joblib.dump(model_obj, filepath)  # model_obj is already a dict wrapper
            else:
                joblib.dump(model_obj, filepath)

            logging.info(f"[{target}] Saved best model '{best_model_name}' → {filepath}")

        return best_model_name, best_result

    except Exception as e:
        logging.error(f"[{target}] Failed to select best model: {e}")
        raise
