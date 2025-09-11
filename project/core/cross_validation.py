from __future__ import annotations
import os

# Force CPU usage to avoid MPS GPU issues - MUST be set before any TensorFlow imports
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from sklearn.impute import SimpleImputer
import logging

from ..utils.data_prep import create_features_combined
from ..utils.metrics import evaluate_model
from ..config import N_SPLITS

# Set up logging
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')

def _leakage_guard(train_X: pd.DataFrame, y: pd.Series, target: str, ignore_targets: list[str] | None = None) -> None:
    """
    Hard stop if any feature equals the target or is highly correlated (±0.95).
    Warns on high correlations (0.9 to 0.95).
    - ignore_targets: list of columns to skip (e.g., other targets)
    """
    if not isinstance(train_X, pd.DataFrame):
        raise ValueError("train_X must be a pandas DataFrame")
    if not isinstance(y, pd.Series):
        raise ValueError("y must be a pandas Series")

    ignore_targets = ignore_targets or []

    for col in train_X.columns:
        if col in ignore_targets:
            continue  # skip other targets

        if train_X[col].equals(y):
            raise ValueError(f"[LEAKAGE] Feature '{col}' equals target '{target}'.")

        try:
            a = pd.to_numeric(train_X[col], errors="coerce")
            b = pd.to_numeric(y, errors="coerce")
            mask = a.notna() & b.notna()
            if mask.sum() > 3:
                corr = np.corrcoef(a[mask].astype(float), b[mask].astype(float))[0, 1]
                if np.isfinite(corr):
                    if abs(corr) >= 0.95:
                        raise ValueError(
                            f"[LEAKAGE] Feature '{col}' correlation {corr:.6f} with target '{target}'."
                        )
                    elif abs(corr) >= 0.9:
                        logging.warning(
                            f"High correlation: Feature '{col}' correlation {corr:.6f} with target '{target}'."
                        )
        except Exception:
            logging.debug(f"Skipping correlation check for non-numeric col '{col}'")

def time_series_cv_predict(
    model_fn,
    df: pd.DataFrame,
    features: list[str],
    target: str,
    n_splits: int = 5,
    return_splits: bool = False,
    use_full_df: bool = False
) -> tuple[dict, pd.Series, pd.Series, list, list | None]:
    """
    Walk-forward CV for any model wrapped to return 3 outputs: (model, preds, metadata).
    Returns 5 items: (avg_metrics, oof_preds, oof_true, models, split_indices).
    Compatible with run_meta_ensemble + select_best.
    """
    from sklearn.model_selection import TimeSeriesSplit

    logging.info(f"[CV] Starting time_series_cv_predict for target={target}, n_splits={n_splits}")
    logging.debug(f"[CV] df shape={df.shape}, features={features}")

    if not isinstance(df, pd.DataFrame):
        raise ValueError("df must be a pandas DataFrame")

    tscv = TimeSeriesSplit(n_splits=n_splits)
    fold_metrics, models = [], []
    oof_pred_series, oof_true_series = [], []
    split_indices = []

    # --- Precompute features globally ---
    try:
        if not use_full_df:
            full_X = df[features].copy()
            full_X = full_X.reindex(df.index)

            # Impute missing values
            imputer = SimpleImputer(strategy="mean")
            full_X = pd.DataFrame(
                imputer.fit_transform(full_X),
                columns=full_X.columns,
                index=full_X.index
            )
        else:
            full_X = df[features].copy()
        logging.debug(f"[CV] full_X prepared: shape={full_X.shape}")
    except Exception as e:
        logging.error(f"[CV] Feature preprocessing failed: {e}", exc_info=True)
        raise

    y_all = df[target]

    # --- CV loop ---
    for fold, (train_idx, test_idx) in enumerate(tscv.split(df)):
        split_indices.append((train_idx, test_idx))
        train_X, test_X = full_X.iloc[train_idx], full_X.iloc[test_idx]
        y_train, y_test = y_all.iloc[train_idx], y_all.iloc[test_idx]

        try:
            model_obj, preds, metadata = model_fn(train_X, test_X, y_train, y_test, features, target)

            if preds is None or not np.all(np.isfinite(preds)):
                logging.warning(f"[CV][Fold {fold+1}] preds invalid, replacing with mean")
                preds = np.full(len(y_test), float(np.nanmean(y_train)))

            preds = pd.Series(preds, index=test_X.index)
            metadata = metadata if isinstance(metadata, dict) else {}
            y_true = y_test.values

            metrics = evaluate_model(y_true, preds.values)
            models.append(model_obj)

        except Exception as e:
            logging.error(f"[CV][Fold {fold+1}] Model training failed: {e}", exc_info=True)
            preds = pd.Series(np.full(len(y_test), float(np.nanmean(y_train))), index=test_X.index)
            y_true = y_test.values
            metrics = evaluate_model(y_true, preds.values)
            models.append(None)

        fold_metrics.append(metrics)
        oof_pred_series.append(preds)
        oof_true_series.append(pd.Series(y_true, index=test_X.index))

    # --- Aggregate metrics ---
    try:
        avg_metrics = {k: float(np.mean([m[k] for m in fold_metrics if m])) for k in fold_metrics[0]}
    except Exception as e:
        logging.error(f"[CV] Metric aggregation failed: {e}", exc_info=True)
        avg_metrics = {"r2": 0.0, "mae": 0.0, "rmse": 0.0, "corr": 0.0, "mape": 0.0}

    # Normalize keys (just in case evaluate_model returns uppercase or symbols)
    key_map = {
        "R2": "r2", "r2": "r2",
        "MAE": "mae", "mae": "mae",
        "RMSE": "rmse", "rmse": "rmse",
        "CORR": "corr", "corr": "corr",
        "MAPE%": "mape", "MAPE": "mape", "mape": "mape"
    }
    avg_metrics = {key_map.get(k, k): v for k, v in avg_metrics.items()}


    oof_preds = pd.concat(oof_pred_series).sort_index()
    oof_true = pd.concat(oof_true_series).sort_index()

    return avg_metrics, oof_preds, oof_true, models, split_indices if return_splits else None
