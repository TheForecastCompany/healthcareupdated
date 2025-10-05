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
    """Load CSV, normalize columns, set index to DATE_COLUMN, and resample numeric data."""
    try:
        df = pd.read_csv(file_path)
        # Preserve original case for target columns and date column, lowercase others
        target_cols_lower = [c.lower().strip() for c in TARGET_COLUMNS]
        date_col_lower = DATE_COLUMN.lower().strip()
        
        # Create a mapping from lowercase to original case for preservation
        preserve_mapping = {}
        for target in TARGET_COLUMNS:
            preserve_mapping[target.lower().strip()] = target
        preserve_mapping[DATE_COLUMN.lower().strip()] = DATE_COLUMN
        
        # Apply column name normalization
        new_columns = []
        for col in df.columns:
            col_lower = col.lower().strip()
            if col_lower in preserve_mapping:
                new_columns.append(preserve_mapping[col_lower])
                logging.debug(f"Preserved column: '{col}' -> '{preserve_mapping[col_lower]}'")
            else:
                new_columns.append(col_lower)
                logging.debug(f"Lowercased column: '{col}' -> '{col_lower}'")
        df.columns = new_columns
        logging.debug(f"Final columns after mapping: {list(df.columns)}")
        if DATE_COLUMN not in df.columns:
            raise ValueError(f"CSV must have a date column named '{DATE_COLUMN}'")
        df[DATE_COLUMN] = pd.to_datetime(df[DATE_COLUMN], errors='coerce')
        df = df.sort_values(DATE_COLUMN).set_index(DATE_COLUMN)

        # Convert target columns to numeric before resampling
        for target in TARGET_COLUMNS:
            if target in df.columns:
                df[target] = pd.to_numeric(df[target], errors='coerce')

        # Resample numeric columns
        df_sum = df.select_dtypes(include=[np.number]).resample(freq).sum()

        # Percent/ratio columns use mean
        pct_cols = [c for c in df_sum.columns if c.endswith("_pct") or c.endswith("_rate")]
        if pct_cols:
            df_mean = df.select_dtypes(include=[np.number]).resample(freq).mean()
            df_sum[pct_cols] = df_mean[pct_cols]

        df = df_sum.dropna(how="all")
        return df
    except Exception as e:
        logging.error(f"Failed to load and format CSV: {e}")
        raise

# -------------------- FEATURE ENGINEERING --------------------

def add_holiday_feature(df: pd.DataFrame, freq: str = FREQ) -> pd.DataFrame:
    """Add US federal holiday flag. For weekly data, flag if any holiday occurs in that week."""
    if df.empty or not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("df must have a DatetimeIndex")

    cal = USFederalHolidayCalendar()
    start = df.index.min()
    end = df.index.max()
    holidays = cal.holidays(start=start, end=end)

    if freq.upper().startswith("W"):
        df['is_holiday'] = [
            int(any((idx - pd.Timedelta(days=6) <= holidays) & (holidays <= idx)))
            for idx in df.index
        ]
    else:
        df['is_holiday'] = df.index.isin(holidays).astype(int)

    return df

def _calendar_features(index: pd.DatetimeIndex, freq: str = FREQ) -> pd.DataFrame:
    """Generate calendar features. For weekly, only month/quarter/year and is_holiday."""
    out = pd.DataFrame(index=index)
    out['exog_week'] = index.isocalendar().week.astype(int)
    out['exog_month'] = index.month
    out['exog_quarter'] = index.quarter
    # FIXED: Normalize year to prevent extreme scaling values
    out['exog_year'] = index.year - 2020  # This will be 5 for 2025, much more reasonable
    return out

def _build_target_lag_roll(df: pd.DataFrame, targets: List[str], max_lag: int = 8) -> pd.DataFrame:
    """Compute lag and rolling features for targets using strictly past values, safely handling initial NaNs."""
    feats = pd.DataFrame(index=df.index)

    for t in targets:
        if t not in df.columns:
            continue
        s = pd.to_numeric(df[t], errors="coerce")
        t_safe = t.replace(' ', '_')  # Use underscores to match saved models

        # Lags - generate up to lag8 to match saved models
        for lag in range(1, max_lag + 1):
            feats[f'exog_{t_safe}_lag{lag}'] = s.shift(lag)

        s_shifted = s.shift(1)

        # Rolling stats
        feats[f'exog_{t_safe}_rollmean_4'] = s_shifted.rolling(4, min_periods=1).mean()
        feats[f'exog_{t_safe}_rollmean_8'] = s_shifted.rolling(8, min_periods=1).mean()
        feats[f'exog_{t_safe}_rollstd_4'] = s_shifted.rolling(4, min_periods=1).std()

        # Differences & pct change
        feats[f'exog_{t_safe}_diff1'] = s_shifted.diff(1)
        feats[f'exog_{t_safe}_pct1'] = s_shifted.pct_change(1)

    # Impute any remaining NaNs and handle infinity values (safe for iterative prediction)
    # Replace infinity values with NaN first
    feats = feats.replace([np.inf, -np.inf], np.nan)
    
    feats = pd.DataFrame(
        SimpleImputer(strategy='mean').fit_transform(feats),
        columns=feats.columns,
        index=feats.index
    )

    return feats

def create_features_combined(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    targets: List[str] = TARGET_COLUMNS,
    max_lag: int = 8,
    iterative: bool = False,
    model=None
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, List[str]]:
    """
    Generate lagged/calendar features for train/test with strict no-leakage.
    Returns:
        X_train, X_test, y_train, y_test, valid_features
    """

    # ---------- TRAIN FEATURES ----------
    cal_train = add_holiday_feature(_calendar_features(train_df.index, freq=FREQ), freq=FREQ)
    lags_train = _build_target_lag_roll(train_df[targets], targets, max_lag=max_lag)

    X_train = pd.concat([cal_train, lags_train], axis=1).iloc[max_lag:]
    y_train = train_df[targets].iloc[max_lag:]

    # ---------- TEST FEATURES ----------
    if not iterative:
        # Batch mode: build lags with train tail + test
        context_df = pd.concat([train_df[targets].tail(max_lag), test_df[targets]], axis=0)

        cal_test_full = add_holiday_feature(_calendar_features(context_df.index, freq=FREQ), freq=FREQ)
        lags_test_full = _build_target_lag_roll(context_df, targets, max_lag=max_lag)

        X_test_full = pd.concat([cal_test_full, lags_test_full], axis=1)

        # Align with training features
        imputer = SimpleImputer(strategy="mean").fit(X_train)
        X_test_full = pd.DataFrame(
            imputer.transform(X_test_full),
            columns=X_test_full.columns,
            index=X_test_full.index,
        )
        X_test = X_test_full.loc[test_df.index]
        y_test = test_df[targets]

    else:
        # ---------- ITERATIVE TEST FEATURES ----------
        history = train_df[targets].copy()
        X_test_list, y_test_list = [], []

        # Use a SimpleImputer fitted on training to handle any remaining NaNs consistently
        imputer = SimpleImputer(strategy='mean')
        imputer.fit(X_train)

        for idx in test_df.index:
            # Only last max_lag rows needed for lag calculation
            history_window = history.tail(max_lag)

            # Calendar features for current step
            cal_step = add_holiday_feature(
                _calendar_features(history_window.index.append(pd.Index([idx])), freq=FREQ),
                freq=FREQ
            )

            # Lag & rolling features, fill NaNs immediately
            lags_step = _build_target_lag_roll(history_window, targets, max_lag=max_lag, fillna=True)

            # Combine features
            feat_step = pd.concat([cal_step, lags_step], axis=1).iloc[[-1]]

            # Ensure feature names match training
            feat_step = feat_step.reindex(columns=X_train.columns, fill_value=0.0)

            # Optional: impute using training statistics for absolute safety
            feat_step = pd.DataFrame(
                imputer.transform(feat_step),
                columns=feat_step.columns,
                index=feat_step.index
            )

            # Predict & append (not using ground truth)
            y_pred = pd.Series(
                model.predict(feat_step, expected_features=list(feat_step.columns)),
                index=targets
            )
            history = pd.concat([history, pd.DataFrame([y_pred], index=[idx])])

            X_test_list.append(feat_step)
            y_test_list.append(test_df.loc[idx, targets])

        X_test = pd.concat(X_test_list, axis=0)
        y_test = pd.DataFrame(y_test_list, index=test_df.index)


    # ---------- ALIGN ----------
    feature_names = list(X_train.columns)
    X_train = X_train[feature_names]
    X_test = X_test[feature_names]

    # ---------- CLEAN FEATURES ----------
    from ..utils.clean import clean_features
    valid_features = clean_features(X_train, feature_names)
    X_train = X_train[valid_features]
    X_test = X_test[valid_features]

    return X_train, X_test, y_train, y_test, valid_features
