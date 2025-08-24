from __future__ import annotations
import os
import warnings
import random
import numpy as np
import tensorflow as tf
import pandas as pd
import logging

# Set up logging
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')

# ----------------------------- CONFIG -----------------------------
SEED: int = 42
FREQ: str = os.getenv("FREQ", "W-SUN")  # Weekly frequency, Sunday-aligned
METRIC: str = os.getenv("METRIC", "mape")
DATE_COLUMN: str = os.getenv("DATE_COLUMN", "week_start")

# All targets we will forecast
TARGET_COLUMNS: list[str] = [
    c.strip() for c in os.getenv(
        "TARGET_COLUMNS",
        "arrivals,admitted,boarded,boarding_hours,lwbs"
    ).split(",")
]

# Remove EXOG_COLUMNS entirely, only use targets for features
EXOG_COLUMNS: list[str] = []

CSV_PATH: str = os.getenv("CSV_PATH", "abington_ed_synthetic_weekly_2019_present.csv")
N_SPLITS: int = int(os.getenv("N_SPLITS", 5))
LSTM_EPOCHS: int = int(os.getenv("LSTM_EPOCHS", 25))
LSTM_BATCH: int = int(os.getenv("LSTM_BATCH", 16))
LOOKBACK: int = int(os.getenv("LOOKBACK", 8))
FEATURE_COUNT: int = 112  # Expected number of features from log

# Directory for saving per-target models
MODEL_DIR: str = os.getenv("MODEL_DIR", "models/")

# Number of weeks ahead to forecast
FORECAST_WEEKS: int = 13

# ----------------------------- VALIDATION -----------------------------
def validate_config():
    """Validate configuration settings against CSV data."""
    try:
        if not os.path.exists(CSV_PATH):
            logging.error(f"CSV file not found: {CSV_PATH}")
            raise FileNotFoundError(f"CSV file not found: {CSV_PATH}")

        df = pd.read_csv(CSV_PATH, nrows=1)
        df.columns = [c.lower().strip() for c in df.columns]
        
        # Check date column
        if DATE_COLUMN not in df.columns:
            logging.error(f"DATE_COLUMN '{DATE_COLUMN}' not found in CSV columns: {df.columns.tolist()}")
            raise ValueError(f"DATE_COLUMN '{DATE_COLUMN}' not found in CSV")

        # Check target columns
        missing_targets = [t for t in TARGET_COLUMNS if t not in df.columns]
        if missing_targets:
            logging.error(f"TARGET_COLUMNS missing in CSV: {missing_targets}")
            raise ValueError(f"TARGET_COLUMNS missing in CSV: {missing_targets}")

        logging.debug(f"Validated CSV_PATH: {CSV_PATH}, DATE_COLUMN: {DATE_COLUMN}, "
                      f"TARGET_COLUMNS: {TARGET_COLUMNS}")
    except Exception as e:
        logging.error(f"Configuration validation failed: {e}")
        raise

# Run validation on import
validate_config()

# ----------------------------- REPRODUCIBILITY -----------------------------
np.random.seed(SEED)
random.seed(SEED)
tf.random.set_seed(SEED)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="statsmodels")
