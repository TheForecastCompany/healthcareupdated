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
    Aligns all predictions using the union of indices to avoid truncation.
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

    # ------------------ ALIGN INDICES USING UNION ------------------
    all_idx = oof_true.index
    for s in oof_preds_by_model.values():
        all_idx = all_idx.union(s.index)

    logging.debug(f"Common union index length: {len(all_idx)}")
    
    # Reindex OOF true series
    oof_true = oof_true.reindex(all_idx).fillna(np.nanmean(oof_true))
    
    # Reindex all model predictions to union, fill missing with model mean
    for name in oof_preds_by_model:
        s = oof_preds_by_model[name].reindex(all_idx)
        if s.isna().all():
            logging.warning(f"[{name}] All NaNs after reindexing; filling with zeros")
            s = pd.Series(np.zeros(len(all_idx)), index=all_idx)
        else:
            s = s.fillna(s.mean())
        oof_preds_by_model[name] = s
        logging.debug(f"Model '{name}' aligned length: {len(s)} | NaNs: {s.isna().sum()}")

    # ------------------ STACK OOF PREDICTIONS ------------------
    X = np.column_stack([s.values for s in oof_preds_by_model.values()])
    y = oof_true.values
    logging.debug(f"Stacked X shape: {X.shape}")
    logging.debug(f"y shape: {y.shape}")
    logging.debug(f"X sample: {X[:5, :]}")
    logging.debug(f"y sample: {y[:5]}")

    # ------------------ CHECK MINIMUM SAMPLES ------------------
    MIN_SAMPLES = 5
    if len(y) < MIN_SAMPLES or np.all(np.isnan(y)):
        logging.warning("Too few valid points for meta-ensemble. Using fallback")
        mean_value = np.nanmean(y) if np.isfinite(np.nanmean(y)) else 0.0
        meta_preds = pd.Series(np.full(len(y), mean_value), index=all_idx, name="meta_pred")
        logging.debug(f"Fallback meta_preds sample: {meta_preds.head()}")
        return evaluate_model(y, meta_preds.values), meta_preds, None, all_idx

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
        meta_preds = pd.Series(meta_model.predict(X), index=all_idx, name="meta_pred")
        logging.debug(f"Meta-model predictions shape: {meta_preds.shape}")
        logging.debug(f"Meta-model predictions sample: {meta_preds.head()}")
    except Exception as e:
        logging.error(f"Meta-model training failed: {e}")
        mean_value = np.nanmean(y) if np.isfinite(np.nanmean(y)) else 0.0
        meta_preds = pd.Series(np.full(len(y), mean_value), index=all_idx, name="meta_pred")
        meta_model = None
        logging.debug(f"Fallback meta_preds sample: {meta_preds.head()}")

    # ------------------ EVALUATE ------------------
    metrics = evaluate_model(y, meta_preds.values)
    logging.debug(f"Meta-ensemble metrics: {metrics}")

    return metrics, meta_preds, meta_model, all_idx


def select_best(results_dict: dict, target: str, save_dir: str = MODEL_DIR):
    """
    Pick the best model for a given target based on METRIC and save it.
    """
    if not results_dict:
        logging.error(f"[{target}] results_dict is empty")
        raise ValueError("results_dict is empty")

    logging.debug(f"[{target}] Total models in results_dict: {len(results_dict)}")

    # normalize metric keys
    key_map = {
        "R2": "r2", "r2": "r2",
        "MAE": "mae", "mae": "mae",
        "RMSE": "rmse", "rmse": "rmse",
        "CORR": "corr", "corr": "corr",
        "MAPE%": "mape", "MAPE": "mape", "mape": "mape"
    }

    valid_models = []
    for name, result in results_dict.items():
        try:
            metrics = result[0]
            metrics = {key_map.get(k, k): v for k, v in metrics.items()}  # normalize keys
            val = metrics.get(METRIC.lower())
            logging.debug(f"[{target}] Checking model '{name}', {METRIC}={val}")
            if val is not None and np.isfinite(val):
                valid_models.append((name, (metrics, result[1], result[2] if len(result) > 2 else None)))
            else:
                logging.debug(f"[{target}] Skipping {name}, invalid {METRIC}: {val}")
        except Exception as e:
            logging.warning(f"[{target}] Skipping {name}, error checking metrics: {e}", exc_info=True)

    if not valid_models:
        logging.error(f"[{target}] No models with valid {METRIC}")
        raise ValueError(f"No models with valid {METRIC} for {target}")

    # pick best
    if METRIC.lower() in ["r2", "corr"]:
        best_model_name, best_result = max(valid_models, key=lambda x: x[1][0][METRIC.lower()])
    else:
        best_model_name, best_result = min(valid_models, key=lambda x: x[1][0][METRIC.lower()])

    best_val = best_result[0][METRIC.lower()]
    logging.debug(f"[{target}] Best model: {best_model_name} ({METRIC}={best_val:.4f})")

    # Save model if available
    model_obj = best_result[2]
    if model_obj is not None:
        try:
            os.makedirs(save_dir, exist_ok=True)
            filepath = os.path.join(save_dir, f"{target}_best_model_{best_model_name}.pkl")
            joblib.dump(model_obj, filepath)
            logging.info(f"[{target}] Saved best model '{best_model_name}' → {filepath}")
        except Exception as e:
            logging.error(f"[{target}] Failed to save model '{best_model_name}': {e}", exc_info=True)

    return best_model_name, (best_result[0], best_result[1])
