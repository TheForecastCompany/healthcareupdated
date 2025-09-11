"""
SIMPLIFIED retail features to prevent overfitting.
Target: ~20-30 features total instead of 200+
"""

import pandas as pd
import numpy as np
from typing import List
from .data_prep import add_holiday_feature


def add_retail_calendar_features(df: pd.DataFrame, freq: str = "D") -> pd.DataFrame:
    """Simplified calendar features - only essential ones."""
    index = df.index
    out = pd.DataFrame(index=index)
    
    # Basic calendar features only
    out['exog_week'] = index.isocalendar().week.astype(int)
    out['exog_month'] = index.month
    out['exog_quarter'] = index.quarter
    out['exog_year'] = index.year
    out['exog_day_of_year'] = index.dayofyear
    
    # Basic seasonal features
    out['exog_sin_month'] = np.sin(2 * np.pi * index.month / 12)
    out['exog_cos_month'] = np.cos(2 * np.pi * index.month / 12)
    out['exog_sin_week'] = np.sin(2 * np.pi * index.isocalendar().week / 52)
    out['exog_cos_week'] = np.cos(2 * np.pi * index.isocalendar().week / 52)
    
    # Holiday feature
    out = add_holiday_feature(out, freq=freq)
    
    return out


def add_retail_lag_features(df: pd.DataFrame, targets: List[str], max_lag: int = 8) -> pd.DataFrame:
    """SIMPLIFIED lag features - only essential ones to prevent overfitting."""
    feats_dict = {}
    
    for target in targets:
        if target not in df.columns:
            continue
        
        s = pd.to_numeric(df[target], errors="coerce")
        target_safe = target.replace(' ', '_')
        
        # Essential lags - use max_lag=5 to match training
        for lag in range(1, min(max_lag + 1, len(s))):
            feats_dict[f'exog_{target_safe}_lag{lag}'] = s.shift(lag)
        
        s_shifted = s.shift(1)
        
        # Essential rolling features - include rollstd_4 that models expect
        for window in [4, 8]:  # Only 2 rolling windows
            if len(s_shifted) >= window:
                feats_dict[f'exog_{target_safe}_rollmean_{window}'] = s_shifted.rolling(window, min_periods=1).mean()
        
        # Add rollstd_4 that LightGBM models expect
        if len(s_shifted) >= 4:
            feats_dict[f'exog_{target_safe}_rollstd_4'] = s_shifted.rolling(4, min_periods=1).std()
        
        # Differences and percentage changes
        diff_values = s_shifted.diff(1)
        pct_values = s_shifted.pct_change(1)
        
        # Handle NaN and infinity values
        diff_values = diff_values.replace([np.inf, -np.inf], 0).fillna(0)
        pct_values = pct_values.replace([np.inf, -np.inf], 0).fillna(0)
        
        feats_dict[f'exog_{target_safe}_diff1'] = diff_values
        feats_dict[f'exog_{target_safe}_pct1'] = pct_values
        
        # VOLATILITY FEATURES - measure of variability
        # 7-day rolling volatility (standard deviation)
        if len(s_shifted) >= 7:
            vol_7d = s_shifted.rolling(7, min_periods=1).std()
            feats_dict[f'exog_{target_safe}_volatility_7d'] = vol_7d.replace([np.inf, -np.inf], 0).fillna(0)
        else:
            feats_dict[f'exog_{target_safe}_volatility_7d'] = 0.0
            
        # 30-day rolling volatility
        if len(s_shifted) >= 30:
            vol_30d = s_shifted.rolling(30, min_periods=1).std()
            feats_dict[f'exog_{target_safe}_volatility_30d'] = vol_30d.replace([np.inf, -np.inf], 0).fillna(0)
        else:
            feats_dict[f'exog_{target_safe}_volatility_30d'] = 0.0
        
        # MOMENTUM FEATURES - trend direction and strength
        # 3-day momentum (current vs 3 days ago)
        if len(s_shifted) >= 3:
            momentum_3d = s_shifted - s_shifted.shift(3)
            feats_dict[f'exog_{target_safe}_momentum_3d'] = momentum_3d.replace([np.inf, -np.inf], 0).fillna(0)
        else:
            feats_dict[f'exog_{target_safe}_momentum_3d'] = 0.0
            
        # 7-day momentum
        if len(s_shifted) >= 7:
            momentum_7d = s_shifted - s_shifted.shift(7)
            feats_dict[f'exog_{target_safe}_momentum_7d'] = momentum_7d.replace([np.inf, -np.inf], 0).fillna(0)
        else:
            feats_dict[f'exog_{target_safe}_momentum_7d'] = 0.0
        
        # ACCELERATION FEATURES - rate of change in momentum
        # 3-day acceleration (change in 3-day momentum)
        if len(s_shifted) >= 6:
            momentum_3d = s_shifted - s_shifted.shift(3)
            acceleration_3d = momentum_3d.diff(1)
            feats_dict[f'exog_{target_safe}_acceleration_3d'] = acceleration_3d.replace([np.inf, -np.inf], 0).fillna(0)
        else:
            feats_dict[f'exog_{target_safe}_acceleration_3d'] = 0.0
            
        # 7-day acceleration
        if len(s_shifted) >= 14:
            momentum_7d = s_shifted - s_shifted.shift(7)
            acceleration_7d = momentum_7d.diff(1)
            feats_dict[f'exog_{target_safe}_acceleration_7d'] = acceleration_7d.replace([np.inf, -np.inf], 0).fillna(0)
        else:
            feats_dict[f'exog_{target_safe}_acceleration_7d'] = 0.0
        
        # TREND STRENGTH FEATURES
        # Linear trend over 7 days (slope of linear regression)
        if len(s_shifted) >= 7:
            def linear_trend_slope(series):
                if len(series) < 2:
                    return 0.0
                x = np.arange(len(series))
                y = series.values
                valid_mask = ~np.isnan(y)
                if np.sum(valid_mask) < 2:
                    return 0.0
                try:
                    slope = np.polyfit(x[valid_mask], y[valid_mask], 1)[0]
                    return slope if not np.isnan(slope) and not np.isinf(slope) else 0.0
                except:
                    return 0.0
            
            trend_7d = s_shifted.rolling(7, min_periods=1).apply(linear_trend_slope, raw=False)
            feats_dict[f'exog_{target_safe}_trend_7d'] = trend_7d.replace([np.inf, -np.inf], 0).fillna(0)
        else:
            feats_dict[f'exog_{target_safe}_trend_7d'] = 0.0
    
    return pd.DataFrame(feats_dict, index=df.index)


def add_retail_interaction_features(df: pd.DataFrame, targets: List[str]) -> pd.DataFrame:
    """SIMPLIFIED interaction features - only essential ratios."""
    feats_dict = {}
    
    # Only the most important ratios - reduce from 20 to 5
    if len(targets) >= 2:
        target1, target2 = targets[0], targets[1]
        t1_safe = target1.replace(' ', '_')
        t2_safe = target2.replace(' ', '_')
        
        # Only 2 key ratios instead of 20
        feats_dict[f'exog_{t1_safe}_to_{t2_safe}_ratio'] = (
            pd.to_numeric(df[target1], errors="coerce") / 
            pd.to_numeric(df[target2], errors="coerce")
        )
        feats_dict[f'exog_{t2_safe}_to_{t1_safe}_ratio'] = (
            pd.to_numeric(df[target2], errors="coerce") / 
            pd.to_numeric(df[target1], errors="coerce")
        )
    
    return pd.DataFrame(feats_dict, index=df.index)


def add_retail_external_features(df: pd.DataFrame) -> pd.DataFrame:
    """Hospital-specific external features including flu season, holidays, seasonal patterns, and weather."""
    import logging
    feats_dict = {}
    
    # Ensure we have a datetime index
    if not isinstance(df.index, pd.DatetimeIndex):
        if 'Date' in df.columns:
            df = df.set_index('Date')
        else:
            logging.warning("No datetime index or Date column found for external features")
            return pd.DataFrame(index=df.index)
    
    # 0. WEATHER FEATURES - ALWAYS USE REAL API
    try:
        logging.info(f"Attempting to generate weather features for {len(df)} dates")
        logging.info(f"Date range: {df.index.min()} to {df.index.max()}")
        
        from .weather_data import get_weather_features_for_dates
        weather_features = get_weather_features_for_dates(df.index, use_forecast=True)
        
        logging.info(f"Weather features generated: {weather_features.shape}")
        logging.info(f"Weather feature columns: {list(weather_features.columns)}")
        
        # Add weather features to the main features dictionary
        for col in weather_features.columns:
            feats_dict[col] = weather_features[col]
            
        logging.info(f"Added {len(weather_features.columns)} weather features from weather API")
        logging.info(f"Weather feature names: {list(weather_features.columns)}")
        
    except Exception as e:
        logging.error(f"CRITICAL: Failed to fetch weather data: {e}")
        logging.error("Weather data is required for hospital forecasting.")
        import traceback
        traceback.print_exc()
        raise RuntimeError(f"Weather data fetch failed: {e}. Hospital forecasting requires real weather data.")
    
    # 1. FLU SEASON FEATURES
    # Flu season typically runs from October to March in the Northern Hemisphere
    month = df.index.month
    day_of_year = df.index.dayofyear
    
    # Binary flu season indicator (Oct-Mar)
    feats_dict['exog_flu_season'] = ((month >= 10) | (month <= 3)).astype(int)
    
    # Flu season intensity (peak in Dec-Feb)
    flu_intensity = np.zeros(len(df))
    for i, (m, d) in enumerate(zip(month, day_of_year)):
        if m in [10, 11]:  # Early flu season
            flu_intensity[i] = 0.3
        elif m in [12, 1, 2]:  # Peak flu season
            flu_intensity[i] = 1.0
        elif m == 3:  # Late flu season
            flu_intensity[i] = 0.5
        else:  # Off season
            flu_intensity[i] = 0.0
    feats_dict['exog_flu_intensity'] = flu_intensity
    
    # 2. SEASONAL FEATURES
    # Day of week (Monday=0, Sunday=6)
    feats_dict['exog_day_of_week'] = df.index.dayofweek
    
    # Weekend indicator
    feats_dict['exog_is_weekend'] = (df.index.dayofweek >= 5).astype(int)
    
    # Month of year (1-12)
    feats_dict['exog_month'] = month
    
    # Quarter of year (1-4)
    feats_dict['exog_quarter'] = ((month - 1) // 3) + 1
    
    # 3. HOLIDAY FEATURES
    # Major holidays that affect hospital admissions
    feats_dict['exog_is_holiday'] = np.zeros(len(df))
    
    for i, date in enumerate(df.index):
        # New Year's Day
        if date.month == 1 and date.day == 1:
            feats_dict['exog_is_holiday'][i] = 1
        # Memorial Day (last Monday in May)
        elif date.month == 5 and date.day >= 25 and date.weekday() == 0:
            feats_dict['exog_is_holiday'][i] = 1
        # Independence Day
        elif date.month == 7 and date.day == 4:
            feats_dict['exog_is_holiday'][i] = 1
        # Labor Day (first Monday in September)
        elif date.month == 9 and date.day <= 7 and date.weekday() == 0:
            feats_dict['exog_is_holiday'][i] = 1
        # Thanksgiving (4th Thursday in November)
        elif date.month == 11 and date.day >= 22 and date.day <= 28 and date.weekday() == 3:
            feats_dict['exog_is_holiday'][i] = 1
        # Christmas
        elif date.month == 12 and date.day == 25:
            feats_dict['exog_is_holiday'][i] = 1
    
    # 4. CYCLICAL TIME FEATURES
    # Encode cyclical patterns using sine/cosine transformations
    feats_dict['exog_day_of_year_sin'] = np.sin(2 * np.pi * day_of_year / 365.25)
    feats_dict['exog_day_of_year_cos'] = np.cos(2 * np.pi * day_of_year / 365.25)
    
    feats_dict['exog_day_of_week_sin'] = np.sin(2 * np.pi * df.index.dayofweek / 7)
    feats_dict['exog_day_of_week_cos'] = np.cos(2 * np.pi * df.index.dayofweek / 7)
    
    # 5. HOSPITAL-SPECIFIC PATTERNS
    # End of month effect (hospitals often have different patterns)
    feats_dict['exog_is_month_end'] = (df.index.day >= 28).astype(int)
    
    # Beginning of month effect
    feats_dict['exog_is_month_start'] = (df.index.day <= 3).astype(int)
    
    # Mid-month (around 15th)
    feats_dict['exog_is_mid_month'] = ((df.index.day >= 14) & (df.index.day <= 16)).astype(int)
    
    logging.info(f"Generated {len(feats_dict)} hospital-specific external features")
    
    return pd.DataFrame(feats_dict, index=df.index)


def create_retail_features_combined(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    targets: List[str],
     max_lag: int = 8,  # Match training max_lag
    iterative: bool = False,
    model=None
) -> tuple:
    """
    SIMPLIFIED feature generation to prevent overfitting.
    Target: ~20-30 features instead of 200+
    """
    import logging
    from sklearn.impute import SimpleImputer
    
    # Calendar features
    cal_train = add_retail_calendar_features(train_df, freq="D")
    cal_test = add_retail_calendar_features(test_df, freq="D")
    
    # Lag features
    lags_train = add_retail_lag_features(train_df[targets], targets, max_lag=max_lag)
    lags_test = add_retail_lag_features(test_df[targets], targets, max_lag=max_lag)
    
    # Interaction features
    interaction_train = add_retail_interaction_features(train_df[targets], targets)
    interaction_test = add_retail_interaction_features(test_df[targets], targets)
    
    # External features - need full dataframe for datetime index
    # For test_df, we need to ensure it has the same datetime index structure
    if len(test_df) == 1 and test_df.index[0] not in train_df.index:
        # If test_df is a single future row, create a combined df for external features
        combined_for_external = pd.concat([train_df, test_df], axis=0)
        external_train = add_retail_external_features(combined_for_external)
        external_test = add_retail_external_features(combined_for_external)
        # Then filter to get the right portions
        external_train = external_train.loc[train_df.index]
        external_test = external_test.loc[test_df.index]
    else:
        external_train = add_retail_external_features(train_df)
        external_test = add_retail_external_features(test_df)
    
    # Combine all features
    X_train = pd.concat([cal_train, lags_train, interaction_train, external_train], axis=1)
    X_test = pd.concat([cal_test, lags_test, interaction_test, external_test], axis=1)
    
    # CRITICAL: Handle infinity values before any further processing
    X_train = X_train.replace([np.inf, -np.inf], 0).fillna(0)
    X_test = X_test.replace([np.inf, -np.inf], 0).fillna(0)
    
    # Align features and sort for consistency
    logging.info(f"X_train columns before alignment: {len(X_train.columns)}")
    logging.info(f"X_test columns before alignment: {len(X_test.columns)}")
    
    # CRITICAL: Remove duplicate columns before reindexing
    X_train = X_train.loc[:, ~X_train.columns.duplicated()]
    X_test = X_test.loc[:, ~X_test.columns.duplicated()]
    
    # Use ALL features from training set, fill missing features in test set with 0
    all_features = sorted(list(X_train.columns))
    logging.info(f"All features from training set: {len(all_features)}")
    
    # Check for weather features specifically
    weather_features_in_all = [col for col in all_features if col.startswith('weather_')]
    logging.info(f"Weather features in all features: {len(weather_features_in_all)}")
    if weather_features_in_all:
        logging.info(f"Weather feature names: {weather_features_in_all[:10]}")
    
    # Check for lag features
    lag_features_in_all = [col for col in all_features if 'lag' in col]
    logging.info(f"Lag features in all features: {len(lag_features_in_all)}")
    if lag_features_in_all:
        logging.info(f"Lag feature names: {lag_features_in_all[:10]}")
    
    # Align both datasets to have the same features
    X_train = X_train.reindex(columns=all_features, fill_value=0)
    X_test = X_test.reindex(columns=all_features, fill_value=0)
    
    logging.info(f"Final feature count: {len(all_features)}")
    
    # Handle missing values
    imputer = SimpleImputer(strategy="mean")
    X_train = pd.DataFrame(
        imputer.fit_transform(X_train),
        columns=X_train.columns,
        index=X_train.index
    )
    X_test = pd.DataFrame(
        imputer.transform(X_test),
        columns=X_test.columns,
        index=X_test.index
    )
    
    # Target variables
    y_train = train_df[targets]
    y_test = test_df[targets]
    
    return X_train, X_test, y_train, y_test, all_features
