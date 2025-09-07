from __future__ import annotations
from xml.parsers.expat import model
import pandas as pd
import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX
from pmdarima import auto_arima
from sklearn.impute import SimpleImputer
import logging

from ..utils.seasonality import detect_seasonal_period
from ._sarimax_cache import sarimax_params_cache

# Logging setup
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')

# FIXED: Define exog_templates as a module-level dictionary
exog_templates = {}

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
        logging.debug(f"Exogenous columns prepared: {ex.columns.tolist()}")
        return ex
    except Exception as e:
        logging.error(f"Failed to create exogenous DataFrame: {e}")
        return None


def run_sarimax(train_df: pd.DataFrame, test_df: pd.DataFrame, features: list[str], target: str):
    """SARIMAX with safe exogenous filtering, caching, and stability checks."""
    metadata = {}

    logging.info(f"[{target}] Starting SARIMAX...")

    # Validate
    if not isinstance(train_df, pd.DataFrame) or not isinstance(test_df, pd.DataFrame):
        raise ValueError("train_df and test_df must be pandas DataFrames")
    if target not in train_df.columns or target not in test_df.columns:
        raise ValueError(f"Target {target} not found in train_df or test_df")

    # Features check
    missing_features = [f for f in features if f not in train_df.columns or f not in test_df.columns]
    if missing_features:
        logging.warning(f"[{target}] Missing features: {missing_features}")

    train_df = train_df.sort_index()
    test_df = test_df.sort_index()

    # --- Detect seasonality ---
    try:
        m = detect_seasonal_period(train_df[target])
        m_cap = max(2, len(train_df) // 3)
        m = min(m, m_cap)
        seasonal_flag = (m > 1) and (len(train_df) >= 2 * m)
        logging.debug(f"[{target}] Detected seasonality: m={m}, seasonal_flag={seasonal_flag}")
    except Exception as e:
        logging.warning(f"[{target}] Seasonality detection failed: {e}")
        m, seasonal_flag = 1, False

    # --- Safe exogenous handling ---
    exog_train = _safe_exog_for_sarimax(train_df, features)
    exog_test = _safe_exog_for_sarimax(test_df, features)
    
    # FIXED: Store exog template properly
    exog_templates[target] = exog_train.copy() if exog_train is not None else None

    if exog_train is not None and exog_test is not None:
        # Align columns
        if not exog_train.columns.equals(exog_test.columns):
            logging.warning(
                f"[{target}] Exogenous mismatch: "
                f"train={list(exog_train.columns)}, test={list(exog_test.columns)}"
            )
            common_cols = exog_train.columns.intersection(exog_test.columns)
            if common_cols.empty:
                logging.error(f"[{target}] No overlapping exogenous features. Dropping exog.")
                exog_train, exog_test = None, None
            else:
                exog_train = exog_train.reindex(columns=common_cols, fill_value=0.0)
                exog_test = exog_test.reindex(columns=common_cols, fill_value=0.0)

    y_train = train_df[target].dropna()
    if exog_train is not None:
        exog_train = exog_train.loc[y_train.index]

    # --- Small data fallback ---
    if len(y_train) < 3:
        logging.warning(f"[{target}] Very small training set. Fallback to mean.")
        order, seasonal_order = (1, 0, 0), (0, 0, 0, 0)
        preds = pd.Series(np.full(len(test_df), y_train.mean()), index=test_df.index)
        metadata = {"order": order, "seasonal_order": seasonal_order, "note": "fallback"}
        return None, preds, metadata

    # --- Param selection ---
    if target in sarimax_params_cache:
        order, seasonal_order = sarimax_params_cache[target]
        logging.debug(f"[{target}] Using cached params: order={order}, seasonal_order={seasonal_order}")
    else:
        try:
            auto_model = auto_arima(
                y_train,
                X=exog_train,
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
            logging.debug(f"[{target}] Auto-selected params: order={order}, seasonal_order={seasonal_order}")
        except Exception as e:
            logging.error(f"[{target}] auto_arima failed: {e}")
            order, seasonal_order = (1, 0, 0), (0, 0, 0, 0)

    metadata = {"order": order, "seasonal_order": seasonal_order}

    # --- Fit model ---
    try:
        model = SARIMAX(
            y_train,
            exog=exog_train,
            order=order,
            seasonal_order=seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False,
        ).fit(disp=False)
        
        # FIXED: Store exogenous column names on the model
        model.exog_names = list(exog_train.columns) if exog_train is not None else []
        
        logging.info(f"[{target}] SARIMAX fit complete. order={order}, seasonal_order={seasonal_order}")
        logging.debug(f"[{target}] Exog names stored: {model.exog_names}")
    except Exception as e:
        logging.error(f"[{target}] SARIMAX fit failed: {e}")
        preds = pd.Series(np.full(len(test_df), y_train.mean()), index=test_df.index)
        metadata["note"] = "fit_failed"
        return None, preds, metadata

    # --- Forecast ---
    try:
        # Ensure exog_test has the same columns as exog_train if both exist
        if exog_train is not None and exog_test is not None:
            # Align columns to match training data
            exog_test_aligned = exog_test.reindex(columns=exog_train.columns, fill_value=0.0)
            sarimax_forecast = model.get_forecast(steps=len(test_df), exog=exog_test_aligned)
        elif exog_train is not None:
            # If we have exog_train but no exog_test, create zeros
            exog_test_zeros = pd.DataFrame(0, index=test_df.index, columns=exog_train.columns)
            sarimax_forecast = model.get_forecast(steps=len(test_df), exog=exog_test_zeros)
        else:
            # No exogenous variables
            sarimax_forecast = model.get_forecast(steps=len(test_df))
        
        preds = pd.Series(sarimax_forecast.predicted_mean, index=test_df.index)
    except Exception as e:
        logging.error(f"[{target}] Forecast failed: {e}")
        preds = pd.Series(np.full(len(test_df), y_train.mean()), index=test_df.index)
        metadata["note"] = "forecast_failed"

    preds = preds.clip(
        lower=0,
        upper=(train_df[target].max() * 1.5 if train_df[target].max() > 0 else 1.0)
    )

    metadata["base_preds"] = preds.copy()

    logging.debug(f"[{target}] Predictions length={len(preds)}, "
                  f"sample={preds.head(5).tolist()}, note={metadata.get('note','success')}")

    return model, preds, metadata


def run_arima(train_df: pd.DataFrame, test_df: pd.DataFrame, features: list[str], target: str):
    """True ARIMA with exogenous regressors, no seasonal components."""
    metadata = {}

    logging.info(f"[{target}] Starting ARIMA...")

    # Validate inputs
    if target not in train_df.columns or target not in test_df.columns:
        raise ValueError(f"Target {target} not found in train_df or test_df")
    missing_features = [f for f in features if f not in train_df.columns or f not in test_df.columns]
    if missing_features:
        logging.warning(f"[{target}] Missing features: {missing_features}")

    train_df = train_df.reindex(index=train_df.index.sort_values())
    test_df = test_df.reindex(index=test_df.index.sort_values())

    exog_train = _safe_exog_for_sarimax(train_df, features)
    exog_test = _safe_exog_for_sarimax(test_df, features)
    if exog_train is not None and exog_test is not None:
        missing_cols = set(exog_train.columns) - set(exog_test.columns)
        if missing_cols:
            logging.warning(f"[{target}] Exogenous columns mismatch: {missing_cols}")

    # Fit ARIMA (non-seasonal)
    try:
        model = auto_arima(
            train_df[target],
            X=exog_train,
            seasonal=False,
            suppress_warnings=True,
            stepwise=True,
            error_action="ignore",
            with_intercept=True,
        )
        
        # FIXED: Store exogenous column names on the model
        model.exog_names = list(exog_train.columns) if exog_train is not None else []
        
        metadata = {"order": model.order, "seasonal_order": model.seasonal_order}
        logging.debug(f"[{target}] ARIMA fitted: order={model.order}, seasonal_order={model.seasonal_order}")
        logging.debug(f"[{target}] Exog names stored: {model.exog_names}")
    except Exception as e:
        logging.error(f"[{target}] ARIMA fitting failed: {e}")
        preds = pd.Series(np.full(len(test_df), train_df[target].mean()), index=test_df.index)
        metadata = {"order": None, "seasonal_order": None, "note": "fit_failed"}
        return None, preds, metadata

    # Forecast
    try:
        preds = pd.Series(
            model.predict(n_periods=len(test_df), X=exog_test),
            index=test_df.index
        )
    except Exception as e:
        logging.error(f"[{target}] ARIMA forecast failed: {e}")
        preds = pd.Series(np.full(len(test_df), train_df[target].mean()), index=test_df.index)
        metadata["note"] = "forecast_failed"

    preds = preds.clip(
        lower=0,
        upper=(train_df[target].max() * 1.5 if train_df[target].max() > 0 else 1.0)
    )

    metadata["base_preds"] = preds.copy()

    logging.debug(f"[{target}] Predictions length={len(preds)}, "
                  f"sample={preds.head(5).tolist()}, note={metadata.get('note','success')}")

    return model, preds, metadata