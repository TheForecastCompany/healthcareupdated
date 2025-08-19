from __future__ import annotations
import pandas as pd
import numpy as np
import logging

# Set up logging
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')

def clean_features(df: pd.DataFrame, features: list[str]) -> list[str]:
    """Remove entirely invalid features (all-NaN or all-constant), preserving features with transient NaNs."""
    # Validate inputs
    if not isinstance(df, pd.DataFrame):
        logging.error(f"Invalid input type: df must be a pandas DataFrame, got {type(df)}")
        raise ValueError("df must be a pandas DataFrame")
    if not isinstance(features, list):
        logging.error(f"Invalid input type: features must be a list, got {type(features)}")
        raise ValueError("features must be a list")
    if not features:
        logging.warning("No features provided to clean_features")
        return []

    good = []
    for f in features:
        if f not in df.columns:
            logging.warning(f"Feature '{f}' not found in DataFrame columns")
            continue
        series = df[f]
        # Check for all-NaN
        if series.isna().all():
            logging.debug(f"Feature '{f}' is all NaN, excluding")
            continue
        # Check for constant values (excluding NaNs)
        non_na_values = series.dropna()
        if non_na_values.nunique() <= 1 and not non_na_values.empty:
            logging.debug(f"Feature '{f}' is constant (nunique={non_na_values.nunique()}), excluding")
            continue
        # Allow features with infinite values, as SimpleImputer in data_prep.py handles them
        good.append(f)

    if not good:
        logging.warning("No valid features remain after cleaning")
    else:
        logging.debug(f"Valid features after cleaning: {good}")
    
    # Log actual feature count instead of hardcoding
    logging.info(f"Final feature count after cleaning: {len(good)}")

    return good

def clean_features_fixed(df: pd.DataFrame, features: list[str]) -> list[str]:
    """Cleans features and fixes duplicate exog prefixes."""
    # First apply your original checks
    good = clean_features(df, features)

    # Fix duplicated exog_ prefixes
    cleaned = []
    for f in good:
        while f.startswith("exog_exog_"):
            f = f.replace("exog_exog_", "exog_")
        cleaned.append(f)

    # Ensure numeric
    for col in cleaned:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    logging.debug(f"Features after prefix cleaning and numeric coercion: {cleaned}")
    return cleaned
