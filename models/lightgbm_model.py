from __future__ import annotations
import pandas as pd
import numpy as np
from lightgbm import LGBMRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.impute import SimpleImputer
import logging

from ..config import SEED

# Set up logging
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')

def run_lightgbm(train_df: pd.DataFrame, test_df: pd.DataFrame, features: list[str], target: str):
    """Train a LightGBM model with optional quantile prediction for uncertainty bounds."""
    
    if not isinstance(train_df, pd.DataFrame) or not isinstance(test_df, pd.DataFrame):
        logging.error(f"Invalid input types: train_df={type(train_df)}, test_df={type(test_df)}")
        raise ValueError("train_df and test_df must be pandas DataFrames")

    # Ensure indices are sorted
    train_df = train_df.copy().reindex(index=train_df.index.sort_values())
    test_df = test_df.copy().reindex(index=test_df.index.sort_values())

    # Validate features
    missing_features = [f for f in features if f not in train_df.columns or f not in test_df.columns]
    if missing_features:
        logging.error(f"Features missing in train_df or test_df: {missing_features}")
        raise ValueError(f"Features {missing_features} not found in train_df or test_df")

    X_train, y_train = train_df[features].copy(), train_df[target].copy()
    X_test = test_df[features].copy()

    # Validate feature count (expected 112 from log)
    expected_features = 112
    if X_train.shape[1] != expected_features or X_test.shape[1] != expected_features:
        logging.warning(f"Feature count mismatch: expected {expected_features}, got {X_train.shape[1]} in train, {X_test.shape[1]} in test")

    # Impute NaNs and infinite values
    imputer = SimpleImputer(strategy='mean')
    X_train = pd.DataFrame(imputer.fit_transform(X_train), columns=X_train.columns, index=X_train.index)
    X_test = pd.DataFrame(imputer.transform(X_test), columns=X_test.columns, index=X_test.index)
    y_train = y_train.replace([np.inf, -np.inf], np.nan).fillna(y_train.mean())
    logging.debug(f"X_train shape: {X_train.shape}, X_test shape: {X_test.shape}")

    # Skip if training data is too small
    if len(X_train) < 5 or y_train.isna().all():
        logging.warning(f"Training set too small or all NaN for {target} ({len(X_train)} rows). Returning mean.")
        mean_value = float(y_train.mean()) if np.isfinite(y_train.mean()) else 0.0
        dummy_preds = np.full(len(X_test), mean_value)
        return None, dummy_preds, (dummy_preds, dummy_preds)

    # Hyperparameter grid
    params = {
        'num_leaves': [31, 63],
        'learning_rate': [0.1, 0.05],
        'n_estimators': [200, 400],
        'subsample': [0.8, 1.0],
        'colsample_bytree': [0.8, 1.0],
    }

    # Base model with GridSearchCV
    try:
        base_model = LGBMRegressor(random_state=SEED, verbose=-1)
        grid = GridSearchCV(base_model, params, scoring='r2', cv=3, n_jobs=-1)
        grid.fit(X_train, y_train)
        best_model = grid.best_estimator_
        logging.debug(f"Best LightGBM parameters: {grid.best_params_}")
    except Exception as e:
        logging.error(f"GridSearchCV failed for {target}: {e}")
        mean_value = float(y_train.mean()) if np.isfinite(y_train.mean()) else 0.0
        return None, np.full(len(X_test), mean_value), (np.full(len(X_test), mean_value), np.full(len(X_test), mean_value))

    # Ensure X_test aligns with training features
    X_test = X_test.reindex(columns=X_train.columns)
    try:
        preds = best_model.predict(X_test)
        preds = np.nan_to_num(preds, nan=float(y_train.mean()))
        logging.debug(f"LightGBM predictions shape: {preds.shape}")
    except Exception as e:
        logging.error(f"Prediction failed for {target}: {e}")
        mean_value = float(y_train.mean()) if np.isfinite(y_train.mean()) else 0.0
        preds = np.full(len(X_test), mean_value)

    # Quantile models for prediction intervals
    try:
        lower_model = LGBMRegressor(
            objective='quantile', alpha=0.05,
            random_state=SEED, verbose=-1, **grid.best_params_
        )
        upper_model = LGBMRegressor(
            objective='quantile', alpha=0.95,
            random_state=SEED, verbose=-1, **grid.best_params_
        )
        lower_model.fit(X_train, y_train)
        upper_model.fit(X_train, y_train)
        lower_preds = lower_model.predict(X_test)
        upper_preds = upper_model.predict(X_test)
        lower_preds = np.nan_to_num(lower_preds, nan=float(y_train.mean()))
        upper_preds = np.nan_to_num(upper_preds, nan=float(y_train.mean()))
        logging.debug(f"Quantile predictions: lower shape={lower_preds.shape}, upper shape={upper_preds.shape}")
    except Exception as e:
        logging.error(f"Quantile model training/prediction failed for {target}: {e}")
        mean_value = float(y_train.mean()) if np.isfinite(y_train.mean()) else 0.0
        lower_preds = np.full(len(X_test), mean_value)
        upper_preds = np.full(len(X_test), mean_value)

    return best_model, preds, (lower_preds, upper_preds)