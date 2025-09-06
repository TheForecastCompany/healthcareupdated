from __future__ import annotations
import numpy as np
import pandas as pd
import logging

from ..config import FREQ

logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')


def _acf_best_period(y: np.ndarray, max_lag: int | None = None, min_strength: float = 0.2) -> int:
    """Compute the best seasonal period using ACF."""
    try:
        if not isinstance(y, np.ndarray):
            raise ValueError(f"y must be a numpy array, got {type(y)}")
        if len(y) == 0:
            raise ValueError("Input array is empty")

        # Minimal sample check
        min_samples = 104 if FREQ.startswith('W') else 24
        if len(y) < min_samples:
            logging.warning(f"Insufficient data for ACF ({len(y)} samples), returning default period")
            return 52 if FREQ.startswith('W') else 12

        # Impute NaNs and infinities
        mask = np.isfinite(y)
        if not np.any(mask):
            logging.warning("All values NaN/infinite, returning default period")
            return 52 if FREQ.startswith('W') else 12
        y_clean = np.where(mask, y, np.mean(y[mask]))

        # Center the series
        y_clean = y_clean - np.mean(y_clean)
        n = len(y_clean)

        # Determine max_lag
        if max_lag is None:
            max_lag = max(2, n // 3)
        max_lag = max(2, min(max_lag, n - 1))

        # Compute autocorrelation
        denom = np.dot(y_clean, y_clean)
        if denom < 1e-8:
            return 52 if FREQ.startswith('W') else 12

        acf_full = np.correlate(y_clean, y_clean, mode='full') / denom
        acf = acf_full[n: n + max_lag]
        if acf.size == 0:
            return 52 if FREQ.startswith('W') else 12

        best_lag = int(np.argmax(acf) + 1)
        best_val = float(np.max(acf))
        default_period = 52 if FREQ.startswith('W') else 12
        period = best_lag if best_val >= min_strength and best_lag >= 2 else default_period
        logging.debug(f"ACF best period: lag={best_lag}, value={best_val:.4f}, selected period={period}")
        return period

    except Exception as e:
        logging.error(f"ACF calculation failed: {e}")
        return 52 if FREQ.startswith('W') else 12


def detect_seasonal_period(series: pd.Series, max_lag: int | None = None, min_strength: float = 0.2) -> int:
    """Detect the seasonal period of a time series using ACF."""
    try:
        if not isinstance(series, pd.Series):
            raise ValueError(f"series must be a pandas Series, got {type(series)}")
        if series.empty:
            raise ValueError("Input series is empty")

        y = series.dropna().values
        min_samples = 104 if FREQ.startswith('W') else 24
        if len(y) < min_samples:
            logging.warning(f"Insufficient data after dropping NaNs: {len(y)} samples, returning default period")
            return 52 if FREQ.startswith('W') else 12

        period = _acf_best_period(y, max_lag=max_lag, min_strength=min_strength)
        logging.info(f"Detected seasonal period for series '{series.name}': {period}")
        return period

    except Exception as e:
        logging.error(f"Seasonality detection failed for series '{series.name}': {e}")
        return 52 if FREQ.startswith('W') else 12
