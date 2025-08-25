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

# ------------------ SETUP LOGGING ------------------
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')


def run_meta_ensemble(oof_preds_by_model: dict[str, pd.Series], oof_true: pd.Series):
    """
    Train a meta-ensemble using HistGradientBoostingRegressor on OOF predictions.
    Includes detailed debug logging at each step.
    """
    logging.debug("Starting run_meta_ensemble...")
    logging.debug(f"Number of base models: {len(oof_preds_by_model)}")
    logging.debug(f"OOF true series length: {len(oof_true)}")

    # ------------------ VALIDATE INPUTS ------------------
    if not oof_preds_by_model or not isinstance(oof_true, pd.Series):
        logging.error("Invalid inputs: oof_preds_by_model empty or oof_true not a Series")
        raise ValueError("oof_preds_by_model must be non-empty and oof_true must be a pd.Series")

    for name, s in oof_preds_by_model.items():
        if not isinstance(s, pd.Series):
            logging.error(f"OOF predictions for model {name} is not a Series: {type(s)}")
            raise ValueError(f"OOF predictions for {name} must be a pd.Series")
        logging.debug(f"Model '{name}' OOF predictions length: {len(s)} | NaNs: {s.isna().sum()}")
    
    # ------------------ ALIGN INDICES ------------------
    common_idx = oof_true.index
    for s in oof_preds_by_model.values():
        common_idx = common_idx.intersection(s.index)

    logging.debug(f"Common index length after intersection: {len(common_idx)}")
    if len(common_idx) == 0:
        logging.error("No overlapping OOF indices across models and true values")
        raise ValueError("No overlapping OOF indices across models and true values")

    # Align all models + y to common_idx (this truncates longer hybrids)
    oof_true = oof_true.loc[common_idx]
    for name in oof_preds_by_model:
        oof_preds_by_model[name] = oof_preds_by_model[name].reindex(common_idx).fillna(0.0)
        logging.debug(
            f"After alignment, model '{name}' length: {len(oof_preds_by_model[name])} "
            f"| NaNs: {oof_preds_by_model[name].isna().sum()}"
    )


    # ------------------ HANDLE ALL-NaN SERIES ------------------
    for name, s in oof_preds_by_model.items():
        if s.isna().all():
            logging.warning(f"[{name}] OOF predictions are all NaN. Replacing with zeros")
            oof_preds_by_model[name] = pd.Series(np.zeros(len(s)), index=s.index)
            logging.debug(f"Model '{name}' series after zero-fill: {oof_preds_by_model[name].head()}")

    # After intersection
    for name in oof_preds_by_model:
        oof_preds_by_model[name] = oof_preds_by_model[name].reindex(common_idx).fillna(0.0)

    # ------------------ STACK OOF PREDICTIONS ------------------
    X = np.column_stack([s.fillna(s.mean()).values for s in oof_preds_by_model.values()])
    y = oof_true.fillna(np.nanmean(oof_true)).values
    logging.debug(f"Stacked X shape: {X.shape}")
    logging.debug(f"y shape: {y.shape}")
    logging.debug(f"X sample: {X[:5, :]}")
    logging.debug(f"y sample: {y[:5]}")

    # ------------------ CHECK MINIMUM SAMPLES ------------------
    MIN_SAMPLES = 5
    if len(y) < MIN_SAMPLES or np.all(np.isnan(y)):
        logging.warning("Too few valid points for meta-ensemble. Using fallback")
        mean_value = np.nanmean(y) if np.isfinite(np.nanmean(y)) else 0.0
        meta_preds = pd.Series(np.full(len(y), mean_value), index=common_idx, name="meta_pred")
        logging.debug(f"Fallback meta_preds sample: {meta_preds.head()}")
        return evaluate_model(y, meta_preds.values), meta_preds, None, common_idx

    # ------------------ ENSURE FINITE ------------------
    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
        logging.warning("Non-finite values detected, replacing with mean")
        X = np.nan_to_num(X, nan=np.nanmean(X), posinf=np.nanmean(X), neginf=np.nanmean(X))
        y = np.nan_to_num(y, nan=np.nanmean(y), posinf=np.nanmean(y), neginf=np.nanmean(y))
        logging.debug(f"X after nan_to_num sample: {X[:5, :]}")
        logging.debug(f"y after nan_to_num sample: {y[:5]}")

    # ------------------ TRAIN META-MODEL ------------------
    try:
        meta_model = HistGradientBoostingRegressor(random_state=42)
        meta_model.fit(X, y)
        meta_preds = pd.Series(meta_model.predict(X), index=common_idx, name="meta_pred")
        logging.debug(f"Meta-model predictions shape: {meta_preds.shape}")
        logging.debug(f"Meta-model predictions sample: {meta_preds.head()}")
    except Exception as e:
        logging.error(f"Meta-model training failed: {e}")
        mean_value = np.nanmean(y) if np.isfinite(np.nanmean(y)) else 0.0
        meta_preds = pd.Series(np.full(len(y), mean_value), index=common_idx, name="meta_pred")
        meta_model = None
        logging.debug(f"Fallback meta_preds sample: {meta_preds.head()}")

    # ------------------ EVALUATE ------------------
    metrics = evaluate_model(y, meta_preds.values)
    logging.debug(f"Meta-ensemble metrics: {metrics}")

    return metrics, meta_preds, meta_model, common_idx


def select_best(results_dict: dict, target: str, save_dir: str = MODEL_DIR):
    """
    Pick the best model for a given target based on METRIC from config.py and save it.
    Supports both raw model objects and dict-wrapped ensembles.
    """
    if not results_dict:
        logging.error(f"[{target}] results_dict is empty")
        raise ValueError("results_dict is empty")

    logging.debug(f"[{target}] Total models in results_dict: {len(results_dict)}")

    # Filter only models with valid metrics
    valid_models = []
    for name, result in results_dict.items():
        try:
            metrics = result[0] if len(result) > 0 else {}
            if METRIC in metrics and np.isfinite(metrics[METRIC]):
                valid_models.append((name, result))
            else:
                logging.debug(f"[{target}] Skipping {name}, invalid {METRIC}: {metrics.get(METRIC)}")
        except Exception as e:
            logging.warning(f"[{target}] Skipping {name}, error checking metrics: {e}", exc_info=True)

    logging.debug(f"[{target}] Models with valid metric '{METRIC}': {len(valid_models)}")
    if not valid_models:
        logging.error(f"[{target}] No models with valid {METRIC}")
        raise ValueError(f"No models with valid {METRIC} for {target}")

    # Select best depending on metric direction
    if METRIC.lower() in ["r2", "r²", "corr", "correlation"]:
        best_model_name, best_result = max(valid_models, key=lambda x: x[1][0][METRIC])
    else:
        best_model_name, best_result = min(valid_models, key=lambda x: x[1][0][METRIC])

    best_val = best_result[0][METRIC]
    logging.debug(f"[{target}] Best model: {best_model_name} ({METRIC}={best_val:.4f})")

    # Extract model object (unwrap dicts if needed)
    model_obj = best_result[2] if len(best_result) >= 3 else None
    if isinstance(model_obj, dict) and "meta_model" in model_obj:
        logging.debug(f"[{target}] Unwrapping meta_ensemble_dict → saving meta_model only")
        model_obj = model_obj["meta_model"]

    if model_obj is not None:
        try:
            os.makedirs(save_dir, exist_ok=True)
            filepath = os.path.join(save_dir, f"{target}_best_model_{best_model_name}.pkl")
            joblib.dump(model_obj, filepath)
            logging.info(f"[{target}] Saved best model '{best_model_name}' → {filepath}")
        except Exception as e:
            logging.error(f"[{target}] Failed to save model '{best_model_name}': {e}", exc_info=True)

    return best_model_name, best_result
