from __future__ import annotations
from xml.parsers.expat import model
import pandas as pd
import numpy as np
from pmdarima import auto_arima
from sklearn.impute import SimpleImputer
import logging
import signal
import time

from ..utils.seasonality import detect_seasonal_period

# Logging setup
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')

# FIXED: Define exog_templates as a module-level dictionary
exog_templates = {}

class TimeoutError(Exception):
    pass

def timeout_handler(signum, frame):
    raise TimeoutError("ARIMA training timed out")

def run_with_timeout(func, timeout_seconds=60):
    """Run a function with a timeout."""
    old_handler = signal.signal(signal.SIGALRM, timeout_handler)
    signal.alarm(timeout_seconds)
    try:
        result = func()
        return result
    except TimeoutError:
        logging.warning(f"Function timed out after {timeout_seconds} seconds")
        return None
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_handler)

def _safe_exog_for_arima(df: pd.DataFrame, features: list[str]) -> pd.DataFrame | None:
    """
    Filter down to a safe subset of exogenous variables for ARIMA.
    Prefers 'exog_*', holiday, and trend-related features.
    """
    if not features:
        logging.warning("No features provided for ARIMA exogenous variables")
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

    exog_train = _safe_exog_for_arima(train_df, features)
    exog_test = _safe_exog_for_arima(test_df, features)
    if exog_train is not None and exog_test is not None:
        missing_cols = set(exog_train.columns) - set(exog_test.columns)
        if missing_cols:
            logging.warning(f"[{target}] Exogenous columns mismatch: {missing_cols}")

    # Fit ARIMA (non-seasonal)
    try:
        def _run_arima():
            return auto_arima(
                train_df[target],
                X=exog_train,
                seasonal=False,
                max_p=2, max_q=2, max_d=1,  # Reduced parameters
                suppress_warnings=True,
                stepwise=True,
                error_action="ignore",
                with_intercept=True,
                n_jobs=1,  # Single thread
                maxiter=50,  # Limit iterations
            )
        
        model = run_with_timeout(_run_arima, timeout_seconds=120)  # 2 minute timeout
        if model is None:
            logging.warning(f"[{target}] ARIMA timed out, using fallback")
            preds = pd.Series(np.full(len(test_df), train_df[target].mean()), index=test_df.index)
            metadata = {"order": None, "seasonal_order": None, "note": "timeout"}
            return None, preds, metadata
        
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

    # More reasonable clipping based on historical data
    y_mean = train_df[target].mean()
    y_std = train_df[target].std()
    y_min = train_df[target].min()
    y_max = train_df[target].max()
    
    # Clip to reasonable range: mean ± 3*std, but within [0, 2*max]
    lower_bound = max(0, y_mean - 3 * y_std)
    upper_bound = min(2 * y_max, y_mean + 3 * y_std)
    
    preds = preds.clip(lower=lower_bound, upper=upper_bound)
    
    # Log prediction statistics for debugging
    logging.debug(f"[{target}] ARIMA predictions - mean: {preds.mean():.2f}, std: {preds.std():.2f}, range: [{preds.min():.2f}, {preds.max():.2f}]")

    metadata["base_preds"] = preds.copy()

    logging.debug(f"[{target}] Predictions length={len(preds)}, "
                  f"sample={preds.head(5).tolist()}, note={metadata.get('note','success')}")

    return model, preds, metadata