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
    out['exog_week_of_year'] = index.isocalendar().week.astype(int)
    
    # Basic seasonal features
    out['exog_sin_month'] = np.sin(2 * np.pi * index.month / 12)
    out['exog_cos_month'] = np.cos(2 * np.pi * index.month / 12)
    out['exog_sin_week'] = np.sin(2 * np.pi * index.isocalendar().week / 52)
    out['exog_cos_week'] = np.cos(2 * np.pi * index.isocalendar().week / 52)
    
    # Holiday feature
    out = add_holiday_feature(out, freq=freq)
    
    return out


def add_retail_lag_features(df: pd.DataFrame, targets: List[str], max_lag: int = 5) -> pd.DataFrame:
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
        
        # ONLY essential differences - reduce from 4 to 1
        feats_dict[f'exog_{target_safe}_diff1'] = s_shifted.diff(1)
        feats_dict[f'exog_{target_safe}_pct1'] = s_shifted.pct_change(1)
    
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
    """SIMPLIFIED external features - removed market share features."""
    # Return empty DataFrame - no external features to prevent overfitting
    return pd.DataFrame(index=df.index)


def create_retail_features_combined(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    targets: List[str],
    max_lag: int = 5,  # Match training max_lag
    iterative: bool = False,
    model=None
) -> tuple:
    """
    SIMPLIFIED feature generation to prevent overfitting.
    Target: ~20-30 features instead of 200+
    """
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
    
    # External features
    external_train = add_retail_external_features(train_df[targets])
    external_test = add_retail_external_features(test_df[targets])
    
    # Combine all features
    X_train = pd.concat([cal_train, lags_train, interaction_train, external_train], axis=1)
    X_test = pd.concat([cal_test, lags_test, interaction_test, external_test], axis=1)
    
    # Align features
    common_features = list(set(X_train.columns) & set(X_test.columns))
    X_train = X_train[common_features]
    X_test = X_test[common_features]
    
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
    
    return X_train, X_test, y_train, y_test, common_features
