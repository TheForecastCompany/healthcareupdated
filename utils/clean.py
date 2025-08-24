from __future__ import annotations
import pandas as pd
import numpy as np
import logging

# Set up logging
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')

def clean_features(df: pd.DataFrame, features: list[str]) -> list[str]:
    """
    Remove entirely invalid features (all-NaN or all-constant), preserving features with transient NaNs.
    Also ensures numeric type and prevents duplicate 'exog_' prefixes.
    """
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

    valid_features = []

    for f in features:
        if f not in df.columns:
            logging.warning(f"Feature '{f}' not found in DataFrame columns")
            continue

        # Check all-NaN
        if df[f].isna().all():
            logging.debug(f"Feature '{f}' is all NaN, excluding")
            continue

        # Check for constant values (ignoring NaNs)
        non_na_values = df[f].dropna()
        if non_na_values.nunique() <= 1 and not non_na_values.empty:
            logging.debug(f"Feature '{f}' is constant (nunique={non_na_values.nunique()}), excluding")
            continue

        # Fix duplicate exog_ prefixes
        if f.startswith("exog_exog_"):
            f = f.replace("exog_exog_", "exog_")

        # Ensure numeric
        df[f] = pd.to_numeric(df[f], errors='coerce')

        valid_features.append(f)

    if not valid_features:
        logging.warning("No valid features remain after cleaning")
    else:
        logging.debug(f"Valid features after cleaning: {valid_features}")
        logging.info(f"Final feature count after cleaning: {len(valid_features)}")

    return valid_features

