import pandas as pd
import numpy as np
import logging

from .sarimax_model import run_sarimax, run_arima
from .xgboost_model import run_xgboost
from .lightgbm_model import run_lightgbm
from .lstm_model import run_lstm
from .hybrid_model import run_hybrid_model
from ..core.meta_ensemble import run_meta_ensemble   # <-- NEW IMPORT
from ..config import LOOKBACK, LSTM_BATCH, LSTM_EPOCHS

logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')


def safe_preds(preds, y_test):
    """Ensure preds is a finite pd.Series with proper index"""
    if preds is None or not np.all(np.isfinite(preds)):
        preds = np.full(len(y_test), float(np.nanmean(y_test)))
    return pd.Series(preds, index=y_test.index)


def align_forecast_features(forecast_df: pd.DataFrame, features_used: list[str]):
    """Ensure forecast_df has exactly the features used in training"""
    missing = [f for f in features_used if f not in forecast_df.columns]
    if missing:
        raise ValueError(f"Forecast missing features used in training: {missing}")
    return forecast_df[features_used]


def wrap_arima(train_X, test_X, y_train, y_test, features, target):
    train_df = train_X.copy(); train_df[target] = y_train
    test_df = test_X.copy(); test_df[target] = y_test
    model, preds, metadata = run_arima(train_df, test_df, features, target)
    preds = safe_preds(preds, y_test)
    return model, preds, metadata or {}


def wrap_sarimax(train_X, test_X, y_train, y_test, features, target):
    train_df = train_X.copy(); train_df[target] = y_train
    test_df = test_X.copy(); test_df[target] = y_test
    model, preds, metadata = run_sarimax(train_df, test_df, features, target)
    preds = safe_preds(preds, y_test)
    return model, preds, metadata or {}


def wrap_xgboost(train_X, test_X, y_train, y_test, features, target):
    model, preds, metadata = run_xgboost(train_X, test_X, y_train, y_test, features, target)
    if metadata is None:
        metadata = {}
    metadata['features_used'] = features
    try:
        test_X = align_forecast_features(test_X, metadata['features_used'])
    except Exception as e:
        logging.warning(f"Feature alignment failed: {e}")
    preds = safe_preds(preds, y_test)
    return model, preds, metadata


def wrap_lightgbm(train_X, test_X, y_train, y_test, features, target):
    train_df = train_X.copy(); train_df[target] = y_train
    test_df = test_X.copy(); test_df[target] = y_test
    model, preds, metadata = run_lightgbm(train_df, test_df, features, target)
    if metadata is None:
        metadata = {}
    metadata['features_used'] = features
    try:
        test_X = align_forecast_features(test_X, metadata['features_used'])
    except Exception as e:
        logging.warning(f"Feature alignment failed: {e}")
    preds = safe_preds(preds, y_test)
    return model, preds, metadata


def wrap_lstm(train_X, test_X, y_train, y_test, features, target):
    last_train_rows = train_X.tail(LOOKBACK).values
    combined_X = np.vstack([last_train_rows, test_X.values])
    train_X_lstm = np.expand_dims(train_X.values, axis=1)
    test_X_lstm = np.expand_dims(combined_X, axis=1)
    model, preds, metadata = run_lstm(
        train_X, test_X, features, target,
        train_X_lstm=train_X_lstm, test_X_lstm=test_X_lstm
    )
    preds = safe_preds(preds[-len(test_X):], y_test)
    return model, preds, {"type": "lstm", "features_used": features}


def wrap_hybrid(train_X, test_X, y_train, y_test, features, target, residual_model="xgb"):
    model_dict, preds, metrics = run_hybrid_model(
        train_df=pd.concat([train_X, pd.Series(y_train, index=train_X.index, name=target)], axis=1),
        test_df=pd.concat([test_X, pd.Series(y_test, index=test_X.index, name=target)], axis=1),
        features=features,
        target=target,
        residual_model=residual_model
    )
    model_obj = model_dict.get("ml_model") if isinstance(model_dict, dict) else model_dict
    preds = safe_preds(preds, y_test)
    return model_obj, preds, {"residual_model": residual_model, "metrics": metrics or {}, "features_used": features}


def wrap_meta(train_X, test_X, y_train, y_test, features, target, base_preds: dict):
    """
    Wrapper for new run_meta_ensemble.
    base_preds: dict of {model_name: OOF predictions series}
    """
    metrics, preds, meta_model, idx = run_meta_ensemble(base_preds, y_train)  # <-- matches new file
    preds = safe_preds(preds, y_test)
    return {"meta_model": meta_model}, preds, {"metrics": metrics, "features_used": list(base_preds.keys())}
