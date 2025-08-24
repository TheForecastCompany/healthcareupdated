from __future__ import annotations
import logging
import numpy as np
import pandas as pd
from ..utils.save_load import is_hybrid, predict as unified_predict

logging.basicConfig(level=logging.DEBUG, format="%(asctime)s - %(levelname)s - %(message)s")

def build_best_models(
    trained_models: dict[str, dict],
    oof_predictions: dict[str, dict]
) -> dict:
    """
    Build a standardized best_models dict compatible with forecast_with_saved_models.
    
    Parameters
    ----------
    trained_models : dict
        Dictionary of trained models per target, e.g.,
        {'arrivals': {'Meta-Ensemble': model_obj, 'XGB': model_obj2}, ...}

    oof_predictions : dict
        Dictionary of OOF predictions and true values per model per target, e.g.,
        {'arrivals': {'Meta-Ensemble': (y_true, y_pred), 'XGB': (y_true, y_pred)}, ...}

    Returns
    -------
    best_models : dict
        Dictionary: {target: (model_name, model_obj, feature_list)}
        Meta-ensembles are stored as a dict: {"meta_model": ..., "base_models": {...}}
    """
    best_models = {}

    for target, models_dict in trained_models.items():
        if target not in oof_predictions:
            logging.warning(f"No OOF predictions for target {target}. Skipping.")
            continue

        best_model_tuple = None
        best_metric = -np.inf

        # Ensure Meta-Ensemble is evaluated first if it exists
        model_names = list(models_dict.keys())
        if "Meta-Ensemble" in model_names:
            model_names.remove("Meta-Ensemble")
            model_names = ["Meta-Ensemble"] + model_names

        for model_name in model_names:
            model_obj = models_dict[model_name]
            try:
                y_true, y_pred = oof_predictions[target][model_name]
                mask = np.isfinite(y_true) & np.isfinite(y_pred)
                if mask.sum() == 0:
                    raise ValueError("No valid values to compute metric")
                corr = np.corrcoef(y_true[mask], y_pred[mask])[0, 1]
                metric_val = corr if np.isfinite(corr) else -np.inf
            except Exception as e:
                logging.warning(f"Could not compute metric for {target} / {model_name}: {e}")
                metric_val = -np.inf

            if metric_val > best_metric:
                best_metric = metric_val
                # Handle meta-ensemble features
                if isinstance(model_obj, dict) and "meta_model" in model_obj:
                    features = []  # Meta-ensemble may not have standard features
                else:
                    features = getattr(model_obj, "feature_names_in_", None)
                    features = list(features) if features is not None else []
                best_model_tuple = (model_name, model_obj, features)

        if best_model_tuple is not None:
            best_models[target] = best_model_tuple
            logging.info(f"Selected best model for {target}: {best_model_tuple[0]} (corr={best_metric:.4f})")
        else:
            logging.error(f"All models failed for {target}, using fallback.")
            best_models[target] = ("Fallback", None, [])

    return best_models

