from __future__ import annotations
import pandas as pd
import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX
from pmdarima import auto_arima
from sklearn.impute import SimpleImputer
import logging

from ..utils.seasonality import detect_seasonal_period
from ._sarimax_cache import sarimax_params_cache

# Set up logging
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')

def _safe_exog_for_sarimax(df: pd.DataFrame, features: list[str]) -> pd.DataFrame | None:
    """
    Filter down to a safe subset of exogenous variables for SARIMAX.
    Prefers 'exog_*', holiday, and trend-related features.
    """
    if not features:
        logging.warning("No features provided for SARIMAX exogenous variables")
        return None
    exog_cols = [
        c for c in features
        if c.startswith("exog_") or "holiday" in c.lower() or "trend" in c.lower()
    ]
    if not exog_cols:
        logging.warning("No valid exogenous columns found (exog_*, holiday, trend)")
        return None
    try:
        ex = df.reindex(columns=exog_cols)
        if ex.empty:
            logging.error("Exogenous DataFrame is empty after reindexing")
            return None
        imputer = SimpleImputer(strategy='mean')
        ex = pd.DataFrame(imputer.fit_transform(ex), columns=ex.columns, index=ex.index)
        logging.debug(f"Exogenous columns: {ex.columns.tolist()}")
        return ex
    except Exception as e:
        logging.error(f"Failed to create exogenous DataFrame: {e}")
        return None


def run_sarimax(train_df: pd.DataFrame, test_df: pd.DataFrame, features: list[str], target: str):
    """SARIMAX with safe exogenous filtering, caching, and stability checks."""
    metadata = {}
    
    # Validate inputs
    if not isinstance(train_df, pd.DataFrame) or not isinstance(test_df, pd.DataFrame):
        raise ValueError("train_df and test_df must be pandas DataFrames")
    if target not in train_df.columns or target not in test_df.columns:
        raise ValueError(f"Target {target} not found in train_df or test_df")

    missing_features = [f for f in features if f not in train_df.columns or f not in test_df.columns]
    if missing_features:
        raise ValueError(f"Features {missing_features} not found in train_df or test_df")

    train_df = train_df.reindex(index=train_df.index.sort_values())
    test_df = test_df.reindex(index=test_df.index.sort_values())

    # --- inside run_sarimax ---
    # Detect seasonality with dynamic cap
    try:
        m = detect_seasonal_period(train_df[target])
        # cap at 1/3 of series length, at least 2
        m_cap = max(2, len(train_df) // 3)
        m = min(m, m_cap)
        seasonal_flag = (m > 1) and (len(train_df) >= 2 * m)
    except:
        m = 1
        seasonal_flag = False



    # Prepare exogenous variables
    exog_train = _safe_exog_for_sarimax(train_df, features)
    exog_test = _safe_exog_for_sarimax(test_df, features)
    if exog_train is not None and exog_test is not None:
        missing_cols = set(exog_train.columns) - set(exog_test.columns)
        if missing_cols:
            raise ValueError(f"Exogenous columns mismatch: {missing_cols}")

    y_train = train_df[target].dropna()
    if exog_train is not None:
        exog_train = exog_train.loc[y_train.index]

    # Get SARIMAX params
    if len(y_train) < 3:
        order, seasonal_order = (1, 0, 0), (0, 0, 0, 0)
        preds = pd.Series(np.full(len(test_df), y_train.mean()), index=test_df.index)
        metadata = {"order": order, "seasonal_order": seasonal_order}
        return None, preds, metadata

    elif target in sarimax_params_cache:
        order, seasonal_order = sarimax_params_cache[target]
    else:
        try:
            auto_model = auto_arima(
                y_train,
                X=exog_train,
                seasonal=seasonal_flag,
                m=m if seasonal_flag else 1,
                suppress_warnings=True,
                stepwise=True,
                error_action="ignore",
            )
            order = auto_model.order
            seasonal_order = auto_model.seasonal_order if getattr(auto_model, "seasonal", False) else (0, 0, 0, 0)
            sarimax_params_cache[target] = (order, seasonal_order)
        except:
            order, seasonal_order = (1, 0, 0), (0, 0, 0, 0)

    metadata = {"order": order, "seasonal_order": seasonal_order}

    # Fit SARIMAX
    try:
        model = SARIMAX(
            y_train,
            exog=exog_train,
            order=order,
            seasonal_order=seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False,
        ).fit(disp=False)
    except:
        preds = pd.Series(np.full(len(test_df), y_train.mean()), index=test_df.index)
        return None, preds, metadata

    # Forecast
    try:
        sarimax_forecast = model.get_forecast(steps=len(test_df), exog=exog_test)
        preds = pd.Series(sarimax_forecast.predicted_mean, index=test_df.index)
    except:
        preds = pd.Series(np.full(len(test_df), y_train.mean()), index=test_df.index)

    preds = preds.clip(lower=0, upper=(train_df[target].max() * 1.5 if train_df[target].max() > 0 else 1.0))
    return model, preds, metadata


def run_arima(train_df: pd.DataFrame, test_df: pd.DataFrame, features: list[str], target: str):
    """True ARIMA with exogenous regressors, no seasonal components."""
    metadata = {}
    
    # Validate inputs
    if target not in train_df.columns or target not in test_df.columns:
        raise ValueError(f"Target {target} not found in train_df or test_df")
    missing_features = [f for f in features if f not in train_df.columns or f not in test_df.columns]
    if missing_features:
        raise ValueError(f"Features {missing_features} not found in train_df or test_df")

    train_df = train_df.reindex(index=train_df.index.sort_values())
    test_df = test_df.reindex(index=test_df.index.sort_values())

    exog_train = _safe_exog_for_sarimax(train_df, features)
    exog_test = _safe_exog_for_sarimax(test_df, features)
    if exog_train is not None and exog_test is not None:
        missing_cols = set(exog_train.columns) - set(exog_test.columns)
        if missing_cols:
            raise ValueError(f"Exogenous columns mismatch: {missing_cols}")

    # Fit ARIMA (non-seasonal)
    try:
        model = auto_arima(
            train_df[target],
            X=exog_train,
            seasonal=False,           # <- force non-seasonal
            suppress_warnings=True,
            stepwise=True,
            error_action="ignore",
            with_intercept=True,
        )
        metadata = {"order": model.order, "seasonal_order": model.seasonal_order}
        logging.debug(f"ARIMA fitted: order={model.order}, seasonal_order={model.seasonal_order}")
    except Exception as e:
        logging.error(f"ARIMA fitting failed: {e}")
        preds = pd.Series(np.full(len(test_df), train_df[target].mean()), index=test_df.index)
        metadata = {"order": None, "seasonal_order": None}
        return None, preds, metadata

    # Forecast
    try:
        preds = pd.Series(
            model.predict(n_periods=len(test_df), X=exog_test),
            index=test_df.index
        )
    except:
        preds = pd.Series(np.full(len(test_df), train_df[target].mean()), index=test_df.index)

    # Clip predictions to reasonable range
    preds = preds.clip(lower=0, upper=(train_df[target].max() * 1.5 if train_df[target].max() > 0 else 1.0))
    return model, preds, metadata
