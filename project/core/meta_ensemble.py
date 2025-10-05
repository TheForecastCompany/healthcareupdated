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
    Returns:
        metrics       -> dict of evaluation metrics
        meta_preds    -> pd.Series of meta-model predictions (aligned to all_idx)
        meta_model    -> trained HistGradientBoostingRegressor or None (fallback)
        all_idx       -> pd.Index used for alignment
        base_preds    -> dict[str, pd.Series] aligned to all_idx (ALWAYS returned)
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
    aligned_preds = {}
    for name in oof_preds_by_model:
        s = oof_preds_by_model[name].reindex(all_idx)
        if s.isna().all():
            logging.warning(f"[{name}] All NaNs after reindexing; filling with zeros")
            s = pd.Series(np.zeros(len(all_idx)), index=all_idx)
        else:
            s = s.fillna(s.mean())
        aligned_preds[name] = s
        logging.debug(f"Model '{name}' aligned length: {len(s)} | NaNs: {s.isna().sum()}")

    # ------------------ STACK OOF PREDICTIONS ------------------
    X = np.column_stack([s.values for s in aligned_preds.values()])
    y = oof_true.values
    logging.debug(f"Stacked X shape: {X.shape}")
    logging.debug(f"y shape: {y.shape}")
    logging.debug(f"X sample: {X[:5, :]}")
    logging.debug(f"y sample: {y[:5]}")
    
    # Store debugging info for later analysis
    debug_info = {
        "X_shape": X.shape,
        "y_shape": y.shape,
        "X_sample": X[:5, :].tolist(),
        "y_sample": y[:5].tolist(),
        "model_predictions": {},
        "all_identical": False
    }
    
    # Check if base model predictions are identical
    for i, (name, preds) in enumerate(aligned_preds.items()):
        unique_vals = preds.nunique()
        debug_info["model_predictions"][name] = {
            "unique_count": unique_vals,
            "total_count": len(preds),
            "sample_values": preds.unique()[:10].tolist()
        }
    
    # Check if all models produce identical predictions
    if X.shape[1] > 1:
        first_col = X[:, 0]
        all_identical = all(np.allclose(X[:, i], first_col) for i in range(1, X.shape[1]))
        debug_info["all_identical"] = all_identical
        if all_identical:
            debug_info["identical_sample"] = first_col[:5].tolist()

    # ------------------ CHECK MINIMUM SAMPLES ------------------
    MIN_SAMPLES = 5
    if len(y) < MIN_SAMPLES or np.all(np.isnan(y)):
        logging.warning("Too few valid points for meta-ensemble. Using fallback")
        mean_value = np.nanmean(y) if np.isfinite(np.nanmean(y)) else 0.0
        meta_preds = pd.Series(np.full(len(y), mean_value), index=all_idx, name="meta_pred")
        logging.debug(f"Fallback meta_preds sample: {meta_preds.head()}")
        return evaluate_model(y, meta_preds.values), meta_preds, None, all_idx, aligned_preds

    # ------------------ ENSURE FINITE ------------------
    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
        logging.warning("Non-finite values detected, replacing with mean")
        X = np.nan_to_num(X, nan=np.nanmean(X), posinf=np.nanmean(X), neginf=np.nanmean(X))
        y = np.nan_to_num(y, nan=np.nanmean(y), posinf=np.nanmean(y), neginf=np.nanmean(y))
        logging.debug(f"X after nan_to_num sample: {X[:5, :]}")
        logging.debug(f"y after nan_to_num sample: {y[:5]}")

    # ------------------ TRAIN META-MODEL ------------------
    try:
        # Use HistGradientBoostingRegressor as meta-model for better robustness
        meta_model = HistGradientBoostingRegressor(
            max_iter=100,
            learning_rate=0.1,
            max_depth=3,
            random_state=42
        )
        
        # Add debugging for meta-model training
        logging.error(f"Meta-model training data shape: X={X.shape}, y={y.shape}")
        logging.error(f"Meta-model X sample: {X[:3, :]}")
        logging.error(f"Meta-model y sample: {y[:3]}")
        logging.error(f"Meta-model X stats: min={X.min():.3f}, max={X.max():.3f}, mean={X.mean():.3f}")
        logging.error(f"Meta-model y stats: min={y.min():.3f}, max={y.max():.3f}, mean={y.mean():.3f}")
        
        meta_model.fit(X, y)
        
        # Check for overfitting
        train_pred = meta_model.predict(X)
        train_r2 = 1 - np.sum((y - train_pred) ** 2) / np.sum((y - np.mean(y)) ** 2)
        logging.error(f"Meta-model training R²: {train_r2:.4f}")
        
        # Check if meta-model is producing identical predictions
        unique_preds = len(np.unique(train_pred))
        logging.error(f"Meta-model unique predictions: {unique_preds} out of {len(train_pred)}")
        
        # HistGradientBoostingRegressor should produce diverse predictions
        meta_preds = pd.Series(train_pred, index=all_idx, name="meta_pred")
        
        logging.error(f"Meta-model predictions shape: {meta_preds.shape}")
        logging.error(f"Meta-model predictions sample: {meta_preds.head()}")
        
    except Exception as e:
        logging.error(f"Meta-model training failed: {e}")
        mean_value = np.nanmean(y) if np.isfinite(np.nanmean(y)) else 0.0
        meta_preds = pd.Series(np.full(len(y), mean_value), index=all_idx, name="meta_pred")
        meta_model = None
        logging.error(f"Fallback meta_preds sample: {meta_preds.head()}")

    # ------------------ EVALUATE ------------------
    metrics = evaluate_model(y, meta_preds.values)
    logging.debug(f"Meta-ensemble metrics: {metrics}")

    # ------------------ DEBUGGING SUMMARY ------------------
    logging.error("=" * 80)
    logging.error("META-ENSEMBLE DEBUGGING SUMMARY")
    logging.error("=" * 80)
    logging.error(f"Input shape: {debug_info['X_shape']}")
    logging.error(f"Target shape: {debug_info['y_shape']}")
    logging.error(f"All base model predictions identical: {debug_info['all_identical']}")
    
    if debug_info['all_identical']:
        logging.error(f"WARNING: All models producing identical predictions!")
        logging.error(f"Sample identical values: {debug_info.get('identical_sample', 'N/A')}")
    
    logging.error("Base model prediction analysis:")
    for model_name, info in debug_info['model_predictions'].items():
        logging.error(f"  {model_name}: {info['unique_count']} unique values out of {info['total_count']}")
        if info['unique_count'] < 10:
            logging.error(f"    Sample values: {info['sample_values']}")
    
    logging.error(f"Meta-ensemble final metrics: {metrics}")
    logging.error("=" * 80)

    # ------------------ RETURN INCLUDING BASE PREDS ------------------
    return metrics, meta_preds, meta_model, all_idx, aligned_preds



def select_best(results_dict: dict, target: str, save_dir: str = MODEL_DIR):
    """
    Pick the best model for a given target based on METRIC and save it.
    Adds detailed debugging to understand why mae could be None for hybrid models.
    """
    if not results_dict:
        logging.error(f"[{target}] results_dict is empty")
        raise ValueError("results_dict is empty")

    logging.debug(f"[{target}] Total models in results_dict: {len(results_dict)}")

    # Normalize metric keys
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
            logging.debug(f"[{target}] Inspecting model '{name}'")

            # Handle dict-based or legacy tuple results
            if isinstance(result, dict):
                metrics = {key_map.get(k, k): v for k, v in result.get("metrics", {}).items()}
                oof_pred = result.get("oof_pred")
                model_obj = result.get("model_obj")
                aligned_preds = result.get("aligned_preds", None)
            else:
                metrics = {key_map.get(k, k): v for k, v in result[0].items()}
                oof_pred = result[1] if len(result) > 1 else None
                model_obj = result[2] if len(result) > 2 else None
                aligned_preds = result[3] if len(result) > 3 else None

            val = metrics.get(METRIC.lower())
            logging.debug(f"[{target}] Model '{name}' raw metrics: {metrics}, {METRIC}={val}")

            # Check OOF / aligned predictions
            if oof_pred is not None:
                logging.debug(f"[{target}] '{name}' oof_pred length={len(oof_pred)}, NaNs={oof_pred.isna().sum()}, infs={(~np.isfinite(oof_pred)).sum()}")
            if aligned_preds is not None:
                for k, series in aligned_preds.items():
                    logging.debug(f"[{target}] '{name}' aligned_preds '{k}' length={len(series)}, NaNs={series.isna().sum()}, infs={(~np.isfinite(series)).sum()}")

            # Validate metric
            if val is None or not np.isfinite(val):
                logging.warning(f"[{target}] Skipping '{name}', invalid {METRIC}: {val}")
                continue

            valid_models.append((name, {
                "metrics": metrics,
                "oof_pred": oof_pred,
                "model_obj": model_obj,
                "aligned_preds": aligned_preds
            }))
        except Exception as e:
            logging.error(f"[{target}] Skipping '{name}', error checking metrics: {e}", exc_info=True)

    if not valid_models:
        logging.error(f"[{target}] No models with valid {METRIC}")
        raise ValueError(f"No models with valid {METRIC} for {target}")

    # Pick best based on METRIC
    if METRIC.lower() in ["r2", "corr"]:
        best_model_name, best_result_dict = max(valid_models, key=lambda x: x[1]["metrics"][METRIC.lower()])
    else:
        best_model_name, best_result_dict = min(valid_models, key=lambda x: x[1]["metrics"][METRIC.lower()])

    best_val = best_result_dict["metrics"][METRIC.lower()]
    logging.debug(f"[{target}] Best model selected: {best_model_name} ({METRIC}={best_val})")

    # Save model if available
    model_obj = best_result_dict["model_obj"]
    if model_obj is not None:
        try:
            os.makedirs(save_dir, exist_ok=True)
            filepath = os.path.join(save_dir, f"{target}_best_model_{best_model_name}.pkl")
            joblib.dump(model_obj, filepath)
            logging.info(f"[{target}] Saved best model '{best_model_name}' → {filepath}")
        except Exception as e:
            logging.error(f"[{target}] Failed to save model '{best_model_name}': {e}", exc_info=True)

    return best_model_name, best_result_dict
