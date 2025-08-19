from __future__ import annotations
import pandas as pd
import numpy as np

# Dummy version of your create_features_combined function
# Replace with: from your_project.utils.data_prep import create_features_combined
def create_features_combined(df, future_stub, targets, all_numeric_cols):
    """
    Simplified mock of your feature engineering.
    Produces lag and rolling features to simulate NaNs at the start.
    """
    X_full = df.copy()
    for col in all_numeric_cols:
        X_full[f"{col}_lag1"] = X_full[col].shift(1)
        X_full[f"{col}_lag2"] = X_full[col].shift(2)
        X_full[f"{col}_rolling3"] = X_full[col].rolling(3).mean()
    # Simulate test_feats for the next step
    test_feats = future_stub.copy()
    for col in all_numeric_cols:
        test_feats[f"{col}_lag1"] = X_full[f"{col}_lag1"].iloc[-1]
        test_feats[f"{col}_lag2"] = X_full[f"{col}_lag2"].iloc[-1]
        test_feats[f"{col}_rolling3"] = X_full[f"{col}_rolling3"].iloc[-1]
    return X_full, test_feats, None

# --- Dummy data ---
dates = pd.date_range("2025-01-01", periods=10, freq="W")
df = pd.DataFrame({
    "sales": np.arange(10) * 10 + np.random.randn(10),
    "price": np.linspace(5, 15, 10)
}, index=dates)

TARGET_COLUMNS = ["sales"]
all_numeric_cols = df.columns.tolist()

# --- Feature creation ---
future_stub = pd.DataFrame(index=[df.index[-1] + pd.Timedelta(weeks=1)], columns=df.columns)
X_full, test_feats, _ = create_features_combined(df, future_stub, TARGET_COLUMNS, all_numeric_cols)

# --- Inspect NaNs ---
nan_cols = test_feats.columns[test_feats.isna().any()]
print("Columns with NaNs in test_feats:", nan_cols.tolist())
print(test_feats[nan_cols])
