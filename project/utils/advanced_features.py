"""
Advanced feature engineering for improved forecasting accuracy.
"""
import numpy as np
import pandas as pd
from typing import List, Dict
import logging
from sklearn.preprocessing import StandardScaler
from scipy import stats
from scipy.signal import find_peaks

def add_advanced_time_features(df: pd.DataFrame, targets: List[str]) -> pd.DataFrame:
    """
    Add advanced time-based features for better temporal understanding.
    """
    feats = pd.DataFrame(index=df.index)
    
    for target in targets:
        if target not in df.columns:
            continue
            
        s = pd.to_numeric(df[target], errors="coerce")
        target_safe = target.replace(' ', '_')
        
        # Advanced lag features with different patterns
        for lag in [1, 2, 3, 7, 14, 21]:  # Daily, weekly, bi-weekly, monthly patterns
            if len(s) > lag:
                feats[f'exog_{target_safe}_lag{lag}'] = s.shift(lag)
        
        # Multi-scale rolling features
        for window in [3, 7, 14, 21, 30]:
            if len(s) >= window:
                feats[f'exog_{target_safe}_rollmean_{window}'] = s.rolling(window, min_periods=1).mean()
                feats[f'exog_{target_safe}_rollstd_{window}'] = s.rolling(window, min_periods=1).std()
                feats[f'exog_{target_safe}_rollmin_{window}'] = s.rolling(window, min_periods=1).min()
                feats[f'exog_{target_safe}_rollmax_{window}'] = s.rolling(window, min_periods=1).max()
                
                # Rolling quantiles
                feats[f'exog_{target_safe}_rollq25_{window}'] = s.rolling(window, min_periods=1).quantile(0.25)
                feats[f'exog_{target_safe}_rollq75_{window}'] = s.rolling(window, min_periods=1).quantile(0.75)
        
        # Trend features
        feats[f'exog_{target_safe}_trend_7d'] = s.rolling(7, min_periods=1).apply(lambda x: np.polyfit(range(len(x)), x, 1)[0] if len(x) > 1 else 0)
        feats[f'exog_{target_safe}_trend_14d'] = s.rolling(14, min_periods=1).apply(lambda x: np.polyfit(range(len(x)), x, 1)[0] if len(x) > 1 else 0)
        
        # Volatility clustering (GARCH-like)
        returns = s.pct_change().fillna(0)
        feats[f'exog_{target_safe}_volatility_7d'] = returns.rolling(7, min_periods=1).std()
        feats[f'exog_{target_safe}_volatility_14d'] = returns.rolling(14, min_periods=1).std()
        
        # Momentum and acceleration
        feats[f'exog_{target_safe}_momentum_7d'] = s.diff(7).fillna(0)
        feats[f'exog_{target_safe}_momentum_14d'] = s.diff(14).fillna(0)
        feats[f'exog_{target_safe}_acceleration_7d'] = s.diff(7).diff(7).fillna(0)
        
        # Seasonal decomposition features
        if len(s) >= 28:  # Need at least 4 weeks
            # Simple seasonal component
            seasonal_period = 7
            seasonal_component = s.rolling(seasonal_period, min_periods=1).mean()
            feats[f'exog_{target_safe}_seasonal_7d'] = seasonal_component
            
            # Detrended series
            trend = s.rolling(14, min_periods=1).mean()
            detrended = s - trend
            feats[f'exog_{target_safe}_detrended'] = detrended.fillna(0)
        
        # Change point detection
        if len(s) >= 14:
            # Simple change point using rolling variance
            rolling_var = s.rolling(7, min_periods=1).var()
            change_points = rolling_var.diff().abs() > rolling_var.std()
            feats[f'exog_{target_safe}_changepoint'] = change_points.astype(int).fillna(0)
        
        # Autocorrelation features
        if len(s) >= 14:
            for lag in [1, 7, 14]:
                if len(s) > lag:
                    autocorr = s.rolling(14, min_periods=1).apply(
                        lambda x: np.corrcoef(x[:-lag], x[lag:])[0, 1] if len(x) > lag and np.std(x) > 0 else 0
                    )
                    feats[f'exog_{target_safe}_autocorr_{lag}'] = autocorr.fillna(0)
    
    return feats.replace([np.inf, -np.inf], 0).fillna(0)

def add_calendar_features_enhanced(df: pd.DataFrame) -> pd.DataFrame:
    """
    Enhanced calendar features with more granular time information.
    """
    feats = pd.DataFrame(index=df.index)
    
    # Basic calendar features
    feats['day_of_week'] = df.index.dayofweek
    feats['day_of_month'] = df.index.day
    feats['month'] = df.index.month
    feats['quarter'] = df.index.quarter
    feats['year'] = df.index.year - 2020  # Normalized year
    feats['week_of_year'] = df.index.isocalendar().week
    
    # Cyclical encoding for periodic features
    feats['day_of_week_sin'] = np.sin(2 * np.pi * feats['day_of_week'] / 7)
    feats['day_of_week_cos'] = np.cos(2 * np.pi * feats['day_of_week'] / 7)
    feats['month_sin'] = np.sin(2 * np.pi * feats['month'] / 12)
    feats['month_cos'] = np.cos(2 * np.pi * feats['month'] / 12)
    feats['day_of_year_sin'] = np.sin(2 * np.pi * df.index.dayofyear / 365)
    feats['day_of_year_cos'] = np.cos(2 * np.pi * df.index.dayofyear / 365)
    
    # Business day features
    feats['is_weekend'] = (df.index.dayofweek >= 5).astype(int)
    feats['is_month_start'] = (df.index.day <= 3).astype(int)
    feats['is_month_end'] = (df.index.day >= 28).astype(int)
    feats['is_quarter_start'] = ((df.index.month % 3 == 1) & (df.index.day <= 3)).astype(int)
    
    # Holiday proximity (simplified)
    feats['days_from_month_start'] = df.index.day
    feats['days_from_month_end'] = df.index.days_in_month - df.index.day
    
    return feats

def add_interaction_features(df: pd.DataFrame, targets: List[str]) -> pd.DataFrame:
    """
    Add interaction features between targets and calendar features.
    """
    feats = pd.DataFrame(index=df.index)
    
    # Calendar features for interactions
    calendar_feats = add_calendar_features_enhanced(df)
    
    for target in targets:
        if target not in df.columns:
            continue
            
        s = pd.to_numeric(df[target], errors="coerce")
        target_safe = target.replace(' ', '_')
        
        # Target-calendar interactions
        feats[f'exog_{target_safe}_weekend_interaction'] = s * calendar_feats['is_weekend']
        feats[f'exog_{target_safe}_month_start_interaction'] = s * calendar_feats['is_month_start']
        feats[f'exog_{target_safe}_month_end_interaction'] = s * calendar_feats['is_month_end']
        
        # Target-day of week interactions
        for dow in range(7):
            dow_mask = (calendar_feats['day_of_week'] == dow).astype(int)
            feats[f'exog_{target_safe}_dow{dow}_interaction'] = s * dow_mask
    
    return feats.replace([np.inf, -np.inf], 0).fillna(0)

def add_statistical_features(df: pd.DataFrame, targets: List[str]) -> pd.DataFrame:
    """
    Add statistical features for better pattern recognition.
    """
    feats = pd.DataFrame(index=df.index)
    
    for target in targets:
        if target not in df.columns:
            continue
            
        s = pd.to_numeric(df[target], errors="coerce")
        target_safe = target.replace(' ', '_')
        
        # Statistical moments
        for window in [7, 14, 21]:
            if len(s) >= window:
                rolling_series = s.rolling(window, min_periods=1)
                feats[f'exog_{target_safe}_skew_{window}'] = rolling_series.skew().fillna(0)
                feats[f'exog_{target_safe}_kurt_{window}'] = rolling_series.kurt().fillna(0)
        
        # Percentile ranks
        for window in [7, 14]:
            if len(s) >= window:
                feats[f'exog_{target_safe}_percentile_rank_{window}'] = s.rolling(window, min_periods=1).rank(pct=True).fillna(0.5)
        
        # Z-scores
        for window in [7, 14]:
            if len(s) >= window:
                rolling_mean = s.rolling(window, min_periods=1).mean()
                rolling_std = s.rolling(window, min_periods=1).std()
                feats[f'exog_{target_safe}_zscore_{window}'] = ((s - rolling_mean) / rolling_std).fillna(0)
        
        # Entropy (measure of randomness)
        if len(s) >= 14:
            def calculate_entropy(x):
                if len(x) < 2:
                    return 0
                # Discretize into bins
                bins = np.linspace(x.min(), x.max(), 5)
                hist, _ = np.histogram(x, bins=bins)
                hist = hist[hist > 0]  # Remove zero counts
                prob = hist / hist.sum()
                return -np.sum(prob * np.log2(prob))
            
            feats[f'exog_{target_safe}_entropy_14d'] = s.rolling(14, min_periods=1).apply(calculate_entropy).fillna(0)
    
    return feats.replace([np.inf, -np.inf], 0).fillna(0)

def create_advanced_features_combined(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    targets: List[str],
    max_lag: int = 21
) -> tuple:
    """
    Create comprehensive advanced features for improved accuracy.
    """
    logging.info(f"Creating advanced features for {len(targets)} targets")
    
    # Advanced time features
    time_train = add_advanced_time_features(train_df, targets)
    time_test = add_advanced_time_features(test_df, targets)
    
    # Enhanced calendar features
    cal_train = add_calendar_features_enhanced(train_df)
    cal_test = add_calendar_features_enhanced(test_df)
    
    # Interaction features
    interaction_train = add_interaction_features(train_df, targets)
    interaction_test = add_interaction_features(test_df, targets)
    
    # Statistical features
    stat_train = add_statistical_features(train_df, targets)
    stat_test = add_statistical_features(test_df, targets)
    
    # Combine all features
    X_train = pd.concat([time_train, cal_train, interaction_train, stat_train], axis=1)
    X_test = pd.concat([time_test, cal_test, interaction_test, stat_test], axis=1)
    
    # Handle missing values and infinity
    X_train = X_train.replace([np.inf, -np.inf], 0).fillna(0)
    X_test = X_test.replace([np.inf, -np.inf], 0).fillna(0)
    
    # Align features
    all_features = sorted(list(X_train.columns))
    X_train = X_train.reindex(columns=all_features, fill_value=0)
    X_test = X_test.reindex(columns=all_features, fill_value=0)
    
    logging.info(f"Created {len(all_features)} advanced features")
    
    return X_train, X_test, all_features


