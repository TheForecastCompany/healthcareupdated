from __future__ import annotations
import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar
from sklearn.impute import SimpleImputer
from typing import List, Tuple
import logging

# Set up logging
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')


def add_retail_calendar_features(df: pd.DataFrame, freq: str = "W-SUN") -> pd.DataFrame:
    """Add comprehensive retail/restaurant calendar features."""
    if df.empty or not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("df must have a DatetimeIndex")
    
    out = pd.DataFrame(index=df.index)
    
    # Basic calendar features
    out['exog_week'] = df.index.isocalendar().week.astype(int)
    out['exog_month'] = df.index.month
    out['exog_quarter'] = df.index.quarter
    out['exog_year'] = df.index.year
    out['exog_day_of_year'] = df.index.dayofyear
    out['exog_week_of_year'] = df.index.isocalendar().week.astype(int)
    
    # Retail-specific calendar features
    out['exog_is_month_start'] = df.index.is_month_start.astype(int)
    out['exog_is_month_end'] = df.index.is_month_end.astype(int)
    out['exog_is_quarter_start'] = df.index.is_quarter_start.astype(int)
    out['exog_is_quarter_end'] = df.index.is_quarter_end.astype(int)
    out['exog_is_year_start'] = df.index.is_year_start.astype(int)
    out['exog_is_year_end'] = df.index.is_year_end.astype(int)
    
    # Seasonal features (important for retail/restaurant)
    out['exog_sin_month'] = np.sin(2 * np.pi * df.index.month / 12)
    out['exog_cos_month'] = np.cos(2 * np.pi * df.index.month / 12)
    out['exog_sin_quarter'] = np.sin(2 * np.pi * df.index.quarter / 4)
    out['exog_cos_quarter'] = np.cos(2 * np.pi * df.index.quarter / 4)
    out['exog_sin_week'] = np.sin(2 * np.pi * df.index.isocalendar().week / 52)
    out['exog_cos_week'] = np.cos(2 * np.pi * df.index.isocalendar().week / 52)
    
    # Holiday features
    cal = USFederalHolidayCalendar()
    start = df.index.min()
    end = df.index.max()
    holidays = cal.holidays(start=start, end=end)
    
    if freq.upper().startswith("W"):
        # For weekly data, check if any holiday occurs in that week
        out['is_holiday'] = [
            int(any((idx - pd.Timedelta(days=6) <= holidays) & (holidays <= idx)))
            for idx in df.index
        ]
    else:
        out['is_holiday'] = df.index.isin(holidays).astype(int)
    
    # Major retail holidays
    out['exog_is_black_friday_week'] = _is_black_friday_week(df.index)
    out['exog_is_christmas_week'] = _is_christmas_week(df.index)
    out['exog_is_new_year_week'] = _is_new_year_week(df.index)
    out['exog_is_valentine_week'] = _is_valentine_week(df.index)
    out['exog_is_mother_day_week'] = _is_mother_day_week(df.index)
    out['exog_is_father_day_week'] = _is_father_day_week(df.index)
    out['exog_is_halloween_week'] = _is_halloween_week(df.index)
    out['exog_is_super_bowl_week'] = _is_super_bowl_week(df.index)
    
    # Back-to-school season (August-September)
    out['exog_is_back_to_school'] = ((df.index.month == 8) | (df.index.month == 9)).astype(int)
    
    # Summer season (June-August)
    out['exog_is_summer'] = ((df.index.month >= 6) & (df.index.month <= 8)).astype(int)
    
    # Winter holiday season (November-December)
    out['exog_is_holiday_season'] = ((df.index.month == 11) | (df.index.month == 12)).astype(int)
    
    return out


def _is_black_friday_week(dates):
    """Check if dates fall in Black Friday week (4th Thursday of November)."""
    result = []
    for date in dates:
        if date.month == 11:
            # Find 4th Thursday of November
            first_thursday = pd.Timestamp(year=date.year, month=11, day=1)
            while first_thursday.weekday() != 3:  # Thursday
                first_thursday += pd.Timedelta(days=1)
            fourth_thursday = first_thursday + pd.Timedelta(weeks=3)
            black_friday = fourth_thursday + pd.Timedelta(days=1)
            # Check if date is within Black Friday week
            week_start = black_friday - pd.Timedelta(days=black_friday.weekday())
            week_end = week_start + pd.Timedelta(days=6)
            result.append(int(week_start <= date <= week_end))
        else:
            result.append(0)
    return result


def _is_christmas_week(dates):
    """Check if dates fall in Christmas week."""
    result = []
    for date in dates:
        christmas = pd.Timestamp(year=date.year, month=12, day=25)
        week_start = christmas - pd.Timedelta(days=christmas.weekday())
        week_end = week_start + pd.Timedelta(days=6)
        result.append(int(week_start <= date <= week_end))
    return result


def _is_new_year_week(dates):
    """Check if dates fall in New Year week."""
    result = []
    for date in dates:
        new_year = pd.Timestamp(year=date.year, month=1, day=1)
        week_start = new_year - pd.Timedelta(days=new_year.weekday())
        week_end = week_start + pd.Timedelta(days=6)
        result.append(int(week_start <= date <= week_end))
    return result


def _is_valentine_week(dates):
    """Check if dates fall in Valentine's Day week."""
    result = []
    for date in dates:
        valentine = pd.Timestamp(year=date.year, month=2, day=14)
        week_start = valentine - pd.Timedelta(days=valentine.weekday())
        week_end = week_start + pd.Timedelta(days=6)
        result.append(int(week_start <= date <= week_end))
    return result


def _is_mother_day_week(dates):
    """Check if dates fall in Mother's Day week (2nd Sunday of May)."""
    result = []
    for date in dates:
        if date.month == 5:
            first_sunday = pd.Timestamp(year=date.year, month=5, day=1)
            while first_sunday.weekday() != 6:  # Sunday
                first_sunday += pd.Timedelta(days=1)
            second_sunday = first_sunday + pd.Timedelta(weeks=1)
            week_start = second_sunday - pd.Timedelta(days=second_sunday.weekday())
            week_end = week_start + pd.Timedelta(days=6)
            result.append(int(week_start <= date <= week_end))
        else:
            result.append(0)
    return result


def _is_father_day_week(dates):
    """Check if dates fall in Father's Day week (3rd Sunday of June)."""
    result = []
    for date in dates:
        if date.month == 6:
            first_sunday = pd.Timestamp(year=date.year, month=6, day=1)
            while first_sunday.weekday() != 6:  # Sunday
                first_sunday += pd.Timedelta(days=1)
            third_sunday = first_sunday + pd.Timedelta(weeks=2)
            week_start = third_sunday - pd.Timedelta(days=third_sunday.weekday())
            week_end = week_start + pd.Timedelta(days=6)
            result.append(int(week_start <= date <= week_end))
        else:
            result.append(0)
    return result


def _is_halloween_week(dates):
    """Check if dates fall in Halloween week."""
    result = []
    for date in dates:
        halloween = pd.Timestamp(year=date.year, month=10, day=31)
        week_start = halloween - pd.Timedelta(days=halloween.weekday())
        week_end = week_start + pd.Timedelta(days=6)
        result.append(int(week_start <= date <= week_end))
    return result


def _is_super_bowl_week(dates):
    """Check if dates fall in Super Bowl week (1st Sunday of February)."""
    result = []
    for date in dates:
        if date.month == 2:
            first_sunday = pd.Timestamp(year=date.year, month=2, day=1)
            while first_sunday.weekday() != 6:  # Sunday
                first_sunday += pd.Timedelta(days=1)
            week_start = first_sunday - pd.Timedelta(days=first_sunday.weekday())
            week_end = week_start + pd.Timedelta(days=6)
            result.append(int(week_start <= date <= week_end))
        else:
            result.append(0)
    return result


def add_retail_lag_features(df: pd.DataFrame, targets: List[str], max_lag: int = 8) -> pd.DataFrame:
    """Enhanced lag and rolling features for retail/restaurant sales."""
    feats_dict = {}
    
    for target in targets:
        if target not in df.columns:
            continue
        
        s = pd.to_numeric(df[target], errors="coerce")
        
        # Extended lags (more important for retail)
        for lag in range(1, min(max_lag + 1, len(s))):
            feats_dict[f'exog_{target}_lag{lag}'] = s.shift(lag)
        
        # Seasonal lags (52 weeks for yearly seasonality) - only if we have enough data
        if len(s) > 52:
            feats_dict[f'exog_{target}_lag52'] = s.shift(52)
        if len(s) > 104:
            feats_dict[f'exog_{target}_lag104'] = s.shift(104)  # 2 years
        
        s_shifted = s.shift(1)
        
        # Multiple rolling windows (reduced set for performance)
        for window in [3, 4, 8, 12, 26]:
            if len(s_shifted) >= window:
                feats_dict[f'exog_{target}_rollmean_{window}'] = s_shifted.rolling(window, min_periods=1).mean()
                feats_dict[f'exog_{target}_rollstd_{window}'] = s_shifted.rolling(window, min_periods=1).std()
        
        # Exponential moving averages (reduced set)
        for alpha in [0.1, 0.3]:
            feats_dict[f'exog_{target}_ema_{alpha}'] = s_shifted.ewm(alpha=alpha).mean()
        
        # Differences and percentage changes (reduced set)
        for diff in [1, 7, 14, 28]:
            if len(s_shifted) > diff:
                feats_dict[f'exog_{target}_diff{diff}'] = s_shifted.diff(diff)
                feats_dict[f'exog_{target}_pct{diff}'] = s_shifted.pct_change(diff)
        
        # Volatility features
        if len(s_shifted) >= 4:
            feats_dict[f'exog_{target}_volatility_4'] = s_shifted.rolling(4).std()
        if len(s_shifted) >= 12:
            feats_dict[f'exog_{target}_volatility_12'] = s_shifted.rolling(12).std()
        
        # Momentum features
        if len(s_shifted) > 4:
            feats_dict[f'exog_{target}_momentum_4'] = s_shifted / s_shifted.shift(4) - 1
        if len(s_shifted) > 12:
            feats_dict[f'exog_{target}_momentum_12'] = s_shifted / s_shifted.shift(12) - 1
        
        # Acceleration (second derivative)
        if len(s_shifted) > 2:
            feats_dict[f'exog_{target}_acceleration'] = s_shifted.diff().diff()
    
    # Create DataFrame from dictionary
    if feats_dict:
        feats = pd.DataFrame(feats_dict, index=df.index)
        
        # Impute any remaining NaNs
        if not feats.empty:
            feats = pd.DataFrame(
                SimpleImputer(strategy='mean').fit_transform(feats),
                columns=feats.columns,
                index=feats.index
            )
    else:
        # Return empty DataFrame with correct index if no features
        feats = pd.DataFrame(index=df.index)
    
    return feats


def add_retail_interaction_features(df: pd.DataFrame, targets: List[str]) -> pd.DataFrame:
    """Add interaction features between different targets (important for retail)."""
    feats_dict = {}
    
    # Cross-target interactions (simplified)
    for i, target1 in enumerate(targets):
        for j, target2 in enumerate(targets):
            if i < j and target1 in df.columns and target2 in df.columns:
                s1 = pd.to_numeric(df[target1], errors="coerce")
                s2 = pd.to_numeric(df[target2], errors="coerce")
                
                # Ratio features
                feats_dict[f'exog_{target1}_to_{target2}_ratio'] = s1 / (s2 + 1e-8)
                feats_dict[f'exog_{target2}_to_{target1}_ratio'] = s2 / (s1 + 1e-8)
                
                # Product features
                feats_dict[f'exog_{target1}_times_{target2}'] = s1 * s2
    
    # Market share features (if multiple targets represent different products/categories)
    if len(targets) > 1:
        total_sales = df[targets].sum(axis=1)
        for target in targets:
            if target in df.columns:
                feats_dict[f'exog_{target}_market_share'] = df[target] / (total_sales + 1e-8)
    
    # Create DataFrame from dictionary
    if feats_dict:
        feats = pd.DataFrame(feats_dict, index=df.index)
        
        # Impute any remaining NaNs
        if not feats.empty:
            feats = pd.DataFrame(
                SimpleImputer(strategy='mean').fit_transform(feats),
                columns=feats.columns,
                index=feats.index
            )
    else:
        # Return empty DataFrame with correct index if no features
        feats = pd.DataFrame(index=df.index)
    
    return feats


def add_retail_external_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return no placeholder external features (remove synthetic exog variables)."""
    # We currently do not have reliable external data sources wired in.
    # To avoid injecting noise or zeros, return an empty DataFrame.
    return pd.DataFrame(index=df.index)


def create_retail_features_combined(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    targets: List[str],
    max_lag: int = 8,
    iterative: bool = False,
    model=None
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, List[str]]:
    """
    Generate comprehensive retail/restaurant features for train/test with strict no-leakage.
    Returns:
        X_train, X_test, y_train, y_test, valid_features
    """
    
    # ---------- TRAIN FEATURES ----------
    cal_train = add_retail_calendar_features(train_df, freq="W-SUN")
    lags_train = add_retail_lag_features(train_df[targets], targets, max_lag=max_lag)
    interactions_train = add_retail_interaction_features(train_df, targets)
    external_train = add_retail_external_features(train_df)
    
    X_train = pd.concat([cal_train, lags_train, interactions_train, external_train], axis=1).iloc[max_lag:]
    y_train = train_df[targets].iloc[max_lag:]
    
    # ---------- TEST FEATURES ----------
    if not iterative:
        # Batch mode: build lags with train tail + test
        context_df = pd.concat([train_df[targets].tail(max_lag), test_df[targets]], axis=0)
        
        cal_test_full = add_retail_calendar_features(context_df, freq="W-SUN")
        lags_test_full = add_retail_lag_features(context_df, targets, max_lag=max_lag)
        interactions_test_full = add_retail_interaction_features(context_df, targets)
        external_test_full = add_retail_external_features(context_df)
        
        X_test_full = pd.concat([cal_test_full, lags_test_full, interactions_test_full, external_test_full], axis=1)
        
        # Align with training features
        # Ensure test features have the same columns as training features
        X_test_full = X_test_full.reindex(columns=X_train.columns, fill_value=0.0)
        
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
            cal_step = add_retail_calendar_features(
                history_window.index.append(pd.Index([idx])), freq="W-SUN"
            )
            
            # Lag & rolling features
            lags_step = add_retail_lag_features(history_window, targets, max_lag=max_lag)
            interactions_step = add_retail_interaction_features(history_window, targets)
            external_step = add_retail_external_features(history_window)
            
            # Combine features
            feat_step = pd.concat([cal_step, lags_step, interactions_step, external_step], axis=1).iloc[[-1]]
            
            # Ensure feature names match training
            feat_step = feat_step.reindex(columns=X_train.columns, fill_value=0.0)
            
            # Impute using training statistics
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
