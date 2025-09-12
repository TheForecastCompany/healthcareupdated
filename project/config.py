from __future__ import annotations
import os

# Force CPU usage to avoid MPS GPU issues - MUST be set before any TensorFlow imports
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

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
FREQ: str = os.getenv("FREQ", "D")  # Daily frequency for Scott Admission Data
METRIC: str = os.getenv("METRIC", "mape")
DATE_COLUMN: str = os.getenv("DATE_COLUMN", "Date")

# All targets we will forecast - Scott Admission Data columns
TARGET_COLUMNS: list[str] = [
    c.strip() for c in os.getenv(
        "TARGET_COLUMNS",
        "Total Encounters, Total Discharges, Total Admissions, Total Inpatient Admissions, Total OBV, Total LBBS, Pct LBBS, Pct LWTC, Med Boarding Minutes, Total ED Boarders, Med LOS (D/C), Med LOS (ADM), Med LOS (OBV), Med LOS- ALL"
    ).split(",") if c.strip()  # Filter out empty strings
]

# Remove EXOG_COLUMNS entirely, only use targets for features
EXOG_COLUMNS: list[str] = []

CSV_PATH: str = os.getenv("CSV_PATH", "Scott Admission Data.csv")
N_SPLITS: int = int(os.getenv("N_SPLITS", 8))
LSTM_EPOCHS: int = int(os.getenv("LSTM_EPOCHS", 60))
LSTM_BATCH: int = int(os.getenv("LSTM_BATCH", 8))
LOOKBACK: int = int(os.getenv("LOOKBACK", 12))
FEATURE_COUNT: int = 100  # Expected number of features from reduced feature set

# Directory for saving per-target models
MODEL_DIR: str = os.getenv("MODEL_DIR", "models/")

# Number of days ahead to forecast (equivalent to ~4 weeks for daily data)
FORECAST_WEEKS: int = 28

# Force meta-ensemble models as final output (disable single model selection)
FORCE_META_ENSEMBLE: bool = True

# ----------------------------- VALIDATION -----------------------------
def validate_config():
    """Validate configuration settings against CSV data."""
    try:
        if not os.path.exists(CSV_PATH):
            logging.error(f"CSV file not found: {CSV_PATH}")
            raise FileNotFoundError(f"CSV file not found: {CSV_PATH}")

        df = pd.read_csv(CSV_PATH, nrows=1)
        df.columns = [c.lower().strip() for c in df.columns]
        
        # Check date column (case-insensitive)
        date_col_lower = DATE_COLUMN.lower().strip()
        if date_col_lower not in df.columns:
            logging.error(f"DATE_COLUMN '{DATE_COLUMN}' not found in CSV columns: {df.columns.tolist()}")
            raise ValueError(f"DATE_COLUMN '{DATE_COLUMN}' not found in CSV")

        # Check target columns (case-insensitive)
        target_cols_lower = [t.lower().strip() for t in TARGET_COLUMNS]
        missing_targets = [t for t, t_lower in zip(TARGET_COLUMNS, target_cols_lower) if t_lower not in df.columns]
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
