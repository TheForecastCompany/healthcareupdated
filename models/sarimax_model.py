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

    # Validate inputs
    if not isinstance(train_df, pd.DataFrame) or not isinstance(test_df, pd.DataFrame):
        logging.error(f"Invalid input types: train_df={type(train_df)}, test_df={type(test_df)}")
        raise ValueError("train_df and test_df must be pandas DataFrames")
    if target not in train_df.columns or target not in test_df.columns:
        logging.error(f"Target {target} not found in train_df or test_df")
        raise ValueError(f"Target {target} not found in train_df or test_df")
    missing_features = [f for f in features if f not in train_df.columns or f not in test_df.columns]
    if missing_features:
        logging.error(f"Features missing in train_df or test_df: {missing_features}")
        raise ValueError(f"Features {missing_features} not found in train_df or test_df")

    # Ensure indices are sorted
    train_df = train_df.copy().reindex(index=train_df.index.sort_values())
    test_df = test_df.copy().reindex(index=test_df.index.sort_values())


    # Detect seasonality
    try:
        m = detect_seasonal_period(train_df[target])
        seasonal_flag = (m > 1) and (len(train_df) >= 2 * m)
        if not seasonal_flag and m > 1:
            logging.warning(f"Series too short for seasonal m={m} — disabling seasonality")
    except Exception as e:
        logging.error(f"Seasonality detection failed for {target}: {e}")
        m = 1
        seasonal_flag = False

    # Prepare exogenous variables
    exog_train = _safe_exog_for_sarimax(train_df, features)
    exog_test = _safe_exog_for_sarimax(test_df, features)
    if exog_train is not None and exog_test is not None:
        missing_cols = set(exog_train.columns) - set(exog_test.columns)
        if missing_cols:
            logging.error(f"Exogenous columns mismatch: {missing_cols} missing in test_df")
            raise ValueError(f"Exogenous columns mismatch: {missing_cols}")

    y_train = train_df[target].dropna()
    if exog_train is not None:
        exog_train = exog_train.loc[y_train.index]

    # Get SARIMAX params (cached or fit)
    if len(y_train) < 3:
        logging.warning(f"Insufficient training data for {target}: {len(y_train)} samples — using fallback parameters")
        order, seasonal_order = (1, 0, 0), (0, 0, 0, 0)
        mean_value = float(y_train.mean()) if np.isfinite(y_train.mean()) else 0.0
        return None, pd.Series(np.full(len(test_df), mean_value), index=test_df.index)
    elif target in sarimax_params_cache:
        order, seasonal_order = sarimax_params_cache[target]
        logging.debug(f"Using cached SARIMAX params for {target}: {order}, {seasonal_order}")
    else:
        try:
            auto_model = auto_arima(
                y_train,
                X=exog_train if exog_train is not None else None,
                seasonal=seasonal_flag,
                m=m if seasonal_flag else 1,
                max_p=2, max_q=2, max_d=1,
                max_P=1, max_Q=1, max_D=1,
                suppress_warnings=True,
                stepwise=True,
                error_action="ignore",
            )
            order = auto_model.order
            seasonal_order = auto_model.seasonal_order if getattr(auto_model, "seasonal", False) else (0, 0, 0, 0)
            sarimax_params_cache[target] = (order, seasonal_order)
            logging.debug(f"Cached SARIMAX params for {target}: {order}, {seasonal_order}")
        except Exception as e:
            logging.error(f"Auto-ARIMA failed for {target}: {e}")
            order, seasonal_order = (1, 0, 0), (0, 0, 0, 0)

    # Fit SARIMAX
    try:
        model = SARIMAX(
            endog=y_train,
            exog=exog_train if exog_train is not None else None,
            order=order,
            seasonal_order=seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False,
        ).fit(disp=False)
        logging.debug(f"SARIMAX model fitted for {target}")
    except Exception as e:
        logging.error(f"SARIMAX fitting failed for {target}: {e}")
        mean_value = float(y_train.mean()) if np.isfinite(y_train.mean()) else 0.0
        return None, pd.Series(np.full(len(test_df), mean_value), index=test_df.index)

    # Forecast
    try:
        if exog_test is not None and len(exog_test) > 0:
            if exog_test.shape[0] != len(test_df):
                logging.error(f"exog_test length {exog_test.shape[0]} does not match test_df length {len(test_df)}")
                raise ValueError("exog_test length mismatch")
            sarimax_forecast = model.get_forecast(steps=len(test_df), exog=exog_test)
        else:
            sarimax_forecast = model.get_forecast(steps=len(test_df))
        preds = pd.Series(sarimax_forecast.predicted_mean, index=test_df.index)
        logging.debug(f"SARIMAX forecast shape for {target}: {preds.shape}")
    except Exception as e:
        logging.error(f"SARIMAX forecasting failed for {target}: {e}")
        mean_value = float(y_train.mean()) if np.isfinite(y_train.mean()) else 0.0
        preds = pd.Series(np.full(len(test_df), mean_value), index=test_df.index)

    # Stability check
    try:
        if preds.std() == 0 or (preds.max() > 2 * train_df[target].max() and train_df[target].max() > 0):
            logging.warning(f"SARIMAX unstable for {target}, falling back to seasonal naive")
            mean_value = float(train_df[target].iloc[-m:].mean()) if m > 1 else float(train_df[target].iloc[-1])
            preds = pd.Series(np.full(len(test_df), mean_value), index=test_df.index)
    except Exception as e:
        logging.error(f"Stability check failed for {target}: {e}")
        mean_value = float(y_train.mean()) if np.isfinite(y_train.mean()) else 0.0
        preds = pd.Series(np.full(len(test_df), mean_value), index=test_df.index)

    # Clip to realistic range
    try:
        upper_bound = train_df[target].max() * 1.5 if train_df[target].max() > 0 else 1.0
        preds = preds.clip(lower=0, upper=upper_bound)
        preds = preds.fillna(float(y_train.mean()))
        logging.debug(f"Predictions clipped to range [0, {upper_bound}] for {target}")
    except Exception as e:
        logging.error(f"Prediction clipping failed for {target}: {e}")
        mean_value = float(y_train.mean()) if np.isfinite(y_train.mean()) else 0.0
        preds = pd.Series(np.full(len(test_df), mean_value), index=test_df.index)

    return model, preds


def run_arima(train_df: pd.DataFrame, test_df: pd.DataFrame, features: list[str], target: str):
    """ARIMA with exogenous regressors (if any), aligned with SARIMAX exogenous filtering."""

    # Validate inputs
    if not isinstance(train_df, pd.DataFrame) or not isinstance(test_df, pd.DataFrame):
        logging.error(f"Invalid input types: train_df={type(train_df)}, test_df={type(test_df)}")
        raise ValueError("train_df and test_df must be pandas DataFrames")
    if target not in train_df.columns or target not in test_df.columns:
        logging.error(f"Target {target} not found in train_df or test_df")
        raise ValueError(f"Target {target} not found in train_df or test_df")
    missing_features = [f for f in features if f not in train_df.columns or f not in test_df.columns]
    if missing_features:
        logging.error(f"Features missing in train_df or test_df: {missing_features}")
        raise ValueError(f"Features {missing_features} not found in train_df or test_df")

    # Ensure indices are sorted
    train_df = train_df.copy().reindex(index=train_df.index.sort_values())
    test_df = test_df.copy().reindex(index=test_df.index.sort_values())


    # Prepare exogenous variables using same filtering as SARIMAX
    exog_train = _safe_exog_for_sarimax(train_df, features)
    exog_test = _safe_exog_for_sarimax(test_df, features)
    if exog_train is not None and exog_test is not None:
        missing_cols = set(exog_train.columns) - set(exog_test.columns)
        if missing_cols:
            logging.error(f"Exogenous columns mismatch: {missing_cols} missing in test_df")
            raise ValueError(f"Exogenous columns mismatch: {missing_cols}")

    # Fit ARIMA
    try:
        m = detect_seasonal_period(train_df[target])
        seasonal = m > 1 and len(train_df) >= 2 * m
        model = auto_arima(
            train_df[target],
            X=exog_train if exog_train is not None else None,
            seasonal=seasonal,
            m=m if seasonal else 1,
            max_p=2, max_q=2, max_d=1,
            max_P=1, max_Q=1, max_D=1,
            suppress_warnings=True,
            stepwise=True,
            error_action="ignore",
            with_intercept=True,
        )
        logging.debug(f"ARIMA model fitted for {target}: order={model.order}, seasonal_order={model.seasonal_order}")
    except Exception as e:
        logging.error(f"ARIMA fitting failed for {target}: {e}")
        mean_value = float(train_df[target].mean()) if np.isfinite(train_df[target].mean()) else 0.0
        return None, pd.Series(np.full(len(test_df), mean_value), index=test_df.index)

    # Forecast
    try:
        preds = pd.Series(
            model.predict(n_periods=len(test_df), X=exog_test if exog_test is not None else None),
            index=test_df.index
        )
        logging.debug(f"ARIMA forecast shape for {target}: {preds.shape}")
    except Exception as e:
        logging.error(f"ARIMA forecasting failed for {target}: {e}")
        mean_value = float(train_df[target].mean()) if np.isfinite(train_df[target].mean()) else 0.0
        preds = pd.Series(np.full(len(test_df), mean_value), index=test_df.index)

    # Clip to realistic range
    try:
        upper_bound = train_df[target].max() * 1.5 if train_df[target].max() > 0 else 1.0
        preds = preds.clip(lower=0, upper=upper_bound)
        preds = preds.fillna(float(train_df[target].mean()))
        logging.debug(f"ARIMA predictions clipped to range [0, {upper_bound}] for {target}")
    except Exception as e:
        logging.error(f"ARIMA prediction clipping failed for {target}: {e}")
        mean_value = float(train_df[target].mean()) if np.isfinite(train_df[target].mean()) else 0.0
        preds = pd.Series(np.full(len(test_df), mean_value), index=test_df.index)

    return model, preds