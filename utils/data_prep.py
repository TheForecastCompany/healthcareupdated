from __future__ import annotations
import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar
from sklearn.impute import SimpleImputer
from typing import List, Tuple
import logging

from ..config import FREQ, TARGET_COLUMNS, DATE_COLUMN

# Set up logging
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')

# -------------------- CSV LOADING --------------------

def auto_format_csv(file_path: str, freq: str = FREQ) -> pd.DataFrame:
    """
    Load CSV, normalize columns, set index to DATE_COLUMN, and resample.
    Keeps ALL numeric columns to be used as features/targets.
    """
    try:
        df = pd.read_csv(file_path)
        df.columns = [c.lower().strip() for c in df.columns]
        if DATE_COLUMN not in df.columns:
            logging.error(f"CSV must have a date column named '{DATE_COLUMN}'. Found: {df.columns.tolist()}")
            raise ValueError(f"CSV must have a date column named '{DATE_COLUMN}'. Found: {df.columns.tolist()}")
        df[DATE_COLUMN] = pd.to_datetime(df[DATE_COLUMN], errors='coerce')
        if df[DATE_COLUMN].isna().any():
            logging.error("Invalid dates found in DATE_COLUMN after conversion")
            raise ValueError("Invalid dates found in DATE_COLUMN")
        df = df.sort_values(DATE_COLUMN).set_index(DATE_COLUMN)

        # Resample to target frequency
        df_sum = df.select_dtypes(include=[np.number]).resample(freq).sum()

        # Use mean for percent/ratio columns
        pct_cols = [c for c in df_sum.columns if c.endswith("_pct") or c.endswith("_rate")]
        if pct_cols:
            df_mean = df.select_dtypes(include=[np.number]).resample(freq).mean()
            df_sum[pct_cols] = df_mean[pct_cols]

        df = df_sum.dropna(how="all")
        if df.empty:
            logging.error("DataFrame is empty after resampling")
            raise ValueError("DataFrame is empty after resampling")
        logging.debug(f"Loaded and resampled CSV: shape={df.shape}, columns={df.columns.tolist()}")
        return df
    except Exception as e:
        logging.error(f"Failed to load and format CSV {file_path}: {e}")
        raise

# -------------------- FEATURE ENGINEERING --------------------

def add_holiday_feature(df: pd.DataFrame) -> pd.DataFrame:
    """Add US federal holiday flag based on the DataFrame's index."""
    if not isinstance(df, pd.DataFrame):
        logging.error(f"Invalid input type: df must be a pandas DataFrame, got {type(df)}")
        raise ValueError("df must be a pandas DataFrame")
    if not isinstance(df.index, pd.DatetimeIndex):
        logging.error("DataFrame index must be a DatetimeIndex")
        raise ValueError("DataFrame index must be a DatetimeIndex")
    
    try:
        if 'is_holiday' not in df.columns:
            cal = USFederalHolidayCalendar()
            start = df.index.min() if len(df.index) else pd.Timestamp.today().normalize()
            end = df.index.max() if len(df.index) else start
            holidays = cal.holidays(start=start, end=end)
            df['is_holiday'] = df.index.isin(holidays).astype(int)
            logging.debug("Added is_holiday feature")
        return df
    except Exception as e:
        logging.error(f"Failed to add holiday feature: {e}")
        raise

def _calendar_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Generate calendar features from a DatetimeIndex."""
    if not isinstance(index, pd.DatetimeIndex):
        logging.error(f"Invalid input type: index must be a DatetimeIndex, got {type(index)}")
        raise ValueError("index must be a DatetimeIndex")
    
    try:
        out = pd.DataFrame(index=index)
        out['exog_dow'] = index.dayofweek
        out['exog_week'] = index.isocalendar().week.astype(int)
        out['exog_month'] = index.month
        out['exog_quarter'] = index.quarter
        out['exog_year'] = index.year
        out['exog_is_weekend'] = index.dayofweek.isin([5, 6]).astype(int)
        logging.debug(f"Generated calendar features: {out.columns.tolist()}")
        return out
    except Exception as e:
        logging.error(f"Failed to generate calendar features: {e}")
        raise

def _build_target_lag_roll(df: pd.DataFrame, targets: List[str], max_lag: int = 5) -> pd.DataFrame:
    """
    Compute lag and rolling features from df.
    - Uses only past values (shift before any rolling/diff).
    - Respects NaNs (e.g., when test targets are wiped to prevent leakage).
    - Converts None to NaN to prevent math errors in diff/pct_change.
    """
    if not isinstance(df, pd.DataFrame):
        logging.error(f"Invalid input type: df must be a pandas DataFrame, got {type(df)}")
        raise ValueError("df must be a pandas DataFrame")
    
    try:
        feats = pd.DataFrame(index=df.index)
        for t in targets:
            if t not in df.columns:
                logging.warning(f"Target '{t}' not found in DataFrame columns")
                continue
            # Ensure numeric
            s = pd.to_numeric(df[t], errors="coerce")
            # Lags
            for lag in range(1, max_lag + 1):
                feats[f'exog_{t}_lag{lag}'] = s.shift(lag)
            # Rolling stats — strictly past values
            s_shifted = s.shift(1)
            feats[f'exog_{t}_rollmean_4'] = s_shifted.rolling(4, min_periods=1).mean()
            feats[f'exog_{t}_rollmean_8'] = s_shifted.rolling(8, min_periods=1).mean()
            feats[f'exog_{t}_rollstd_4'] = s_shifted.rolling(4, min_periods=1).std()
            # First differences & % change — also use strictly past values
            feats[f'exog_{t}_diff1'] = s_shifted.diff(1)
            feats[f'exog_{t}_pct1'] = s_shifted.pct_change(1)
        imputer = SimpleImputer(strategy='mean')
        feats = pd.DataFrame(imputer.fit_transform(feats), columns=feats.columns, index=feats.index)
        logging.debug(f"Generated lag/roll features: {feats.columns.tolist()}")
        return feats
    except Exception as e:
        logging.error(f"Failed to generate lag/roll features: {e}")
        raise

def create_features_combined(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    targets: List[str] = TARGET_COLUMNS,
    all_numeric_cols: List[str] | None = None,
    max_lag: int = 5
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    """
    STRICTLY no leakage:
      - Train lags/rollings use ONLY train_df.
      - Test lags/rollings are seeded from tail of train_df,
        with test targets set to NaN to avoid leakage.
      - No same-period target values are used as features.
      - Calendar & holiday features included.
    """
    # Validate inputs
    if not isinstance(train_df, pd.DataFrame) or not isinstance(test_df, pd.DataFrame):
        logging.error(f"Invalid input types: train_df={type(train_df)}, test_df={type(test_df)}")
        raise ValueError("train_df and test_df must be pandas DataFrames")
    if not isinstance(train_df.index, pd.DatetimeIndex) or not isinstance(test_df.index, pd.DatetimeIndex):
        logging.error("train_df and test_df must have a DatetimeIndex")
        raise ValueError("train_df and test_df must have a DatetimeIndex")
    if not targets:
        logging.error("No target columns provided")
        raise ValueError("No target columns provided")
    if all_numeric_cols is None:
        all_numeric_cols = [c for c in train_df.select_dtypes(include=[np.number]).columns]
        logging.debug(f"Auto-detected numeric columns: {all_numeric_cols}")
    if max_lag < 1:
        logging.error(f"Invalid max_lag: {max_lag}, must be >= 1")
        raise ValueError("max_lag must be >= 1")

    try:
        # Ensure indices are sorted
        train_df = train_df.copy().reindex(index=train_df.index.sort_values())
        test_df = test_df.copy().reindex(index=test_df.index.sort_values())

        # Identify exogenous (non-target) columns
        exog_cols = [c for c in all_numeric_cols if c not in targets]
        logging.debug(f"Exogenous columns: {exog_cols}")

        # ---------- TRAIN FEATURES ----------
        cal_train = add_holiday_feature(_calendar_features(train_df.index))
        lags_train = _build_target_lag_roll(train_df, targets, max_lag=max_lag)

        exog_train = pd.DataFrame(index=train_df.index)
        for c in exog_cols:
            if c in train_df.columns:
                exog_train[f'exog_{c}'] = train_df[c]
            else:
                exog_train[f'exog_{c}'] = np.nan
        imputer = SimpleImputer(strategy='mean')
        exog_train = pd.DataFrame(imputer.fit_transform(exog_train), columns=exog_train.columns, index=exog_train.index)

        train_feat = pd.concat([cal_train, lags_train, exog_train], axis=1)
        if train_feat.empty:
            logging.error("Train feature DataFrame is empty")
            raise ValueError("Train feature DataFrame is empty")

        # Drop initial NaN rows due to lagging
        train_feat = train_feat.iloc[max_lag:].copy()
        if train_feat.empty:
            logging.error("Train feature DataFrame is empty after dropping lag-induced NaNs")
            raise ValueError("Train feature DataFrame is empty after dropping lag-induced NaNs")

        # ---------- TEST FEATURES ----------
        # Seed lags with last max_lag rows from train
        context_df = pd.concat([train_df.tail(max_lag), test_df.copy()], axis=0)

        # Compute lag/rolling features BEFORE zeroing test targets
        cal_test_full = add_holiday_feature(_calendar_features(context_df.index))
        lags_test_full = _build_target_lag_roll(context_df, targets, max_lag=max_lag)

        # Zero out target columns for actual test rows (to prevent leakage)
        for t in targets:
            if t in context_df.columns:
                context_df.loc[test_df.index, t] = np.nan

        # Exogenous features
        exog_test_full = pd.DataFrame(index=context_df.index)
        for c in exog_cols:
            if c in context_df.columns:
                exog_test_full[f'exog_{c}'] = context_df[c]
            else:
                exog_test_full[f'exog_{c}'] = np.nan
        exog_test_full = pd.DataFrame(imputer.transform(exog_test_full), columns=exog_test_full.columns, index=exog_test_full.index)

        test_feat_full = pd.concat([cal_test_full, lags_test_full, exog_test_full], axis=1)
        if test_feat_full.empty:
            logging.error("Test feature DataFrame is empty")
            raise ValueError("Test feature DataFrame is empty")

        # Keep only the test period rows
        test_feat = test_feat_full.loc[test_df.index]
        if test_feat.empty:
            logging.error("Test feature DataFrame is empty after selecting test period")
            raise ValueError("Test feature DataFrame is empty after selecting test period")

        # ---------- ALIGN ----------
        feature_names = list(train_feat.columns)
        train_feat = train_feat.reindex(columns=feature_names)
        test_feat = test_feat.reindex(columns=feature_names)
        logging.debug(f"Feature names: {feature_names}")

        # Validate feature count (expected 112 from log)
        expected_features = 112
        if len(feature_names) != expected_features:
            logging.warning(f"Feature count mismatch: expected {expected_features}, got {len(feature_names)}")

        # ---------- CLEAN FEATURES ----------
        from ..utils.clean import clean_features
        valid_features = clean_features(train_feat, feature_names)
        if not valid_features:
            logging.error("No valid features remain after cleaning")
            raise ValueError("No valid features remain after cleaning")
        train_feat = train_feat[valid_features]
        test_feat = test_feat[valid_features]

        logging.debug(f"Final train_feat shape: {train_feat.shape}, test_feat shape: {test_feat.shape}")
        return train_feat, test_feat, valid_features
    
    except Exception as e:
        logging.error(f"Failed to create combined features: {e}")
        raise