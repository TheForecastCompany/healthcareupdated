from __future__ import annotations
import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.impute import SimpleImputer
import logging

from ..config import SEED
from ..utils.clean import clean_features

# Set up logging
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')

def run_xgboost(train_df: pd.DataFrame, test_df: pd.DataFrame, features: list[str], target: str):
    """Train an XGBoost model with hyperparameter tuning and robust safeguards."""

    # Validate inputs
    if not isinstance(train_df, pd.DataFrame) or not isinstance(test_df, pd.DataFrame):
        logging.error(f"Invalid input types: train_df={type(train_df)}, test_df={type(test_df)}")
        raise ValueError("train_df and test_df must be pandas DataFrames")
    if target not in train_df.columns or target not in test_df.columns:
        logging.error(f"Target {target} not found in train_df or test_df")
        raise ValueError(f"Target {target} not found in train_df or test_df")
    if not features:
        logging.error(f"No features provided for XGBoost for target {target}")
        raise ValueError(f"No features provided for XGBoost for target '{target}'.")

    # Ensure indices are sorted
    train_df = train_df.copy().reindex(index=train_df.index.sort_values())
    test_df = test_df.copy().reindex(index=test_df.index.sort_values())

    # Filter feature names
    good_features = clean_features(train_df, features)
    if not good_features:
        logging.error(f"No valid features after cleaning for target {target}")
        raise ValueError(f"No valid features for XGBoost for target '{target}'.")

    # Validate features
    missing_features = [f for f in good_features if f not in train_df.columns or f not in test_df.columns]
    if missing_features:
        logging.error(f"Features missing in train_df or test_df: {missing_features}")
        raise ValueError(f"Features {missing_features} not found in train_df or test_df")

    # Prepare train/test
    try:
        imputer = SimpleImputer(strategy='mean')
        X_train = pd.DataFrame(imputer.fit_transform(train_df[good_features]), columns=good_features, index=train_df.index)
        y_train = pd.Series(imputer.fit_transform(train_df[[target]]).flatten(), index=train_df.index, name=target)
        X_test = pd.DataFrame(imputer.transform(test_df[good_features]), columns=good_features, index=test_df.index)
        logging.debug(f"X_train shape: {X_train.shape}, y_train shape: {y_train.shape}, X_test shape: {X_test.shape}")
    except Exception as e:
        logging.error(f"Data preparation failed for {target}: {e}")
        mean_value = float(y_train.mean()) if np.isfinite(y_train.mean()) else 0.0
        return None, pd.Series(np.full(len(test_df), mean_value), index=test_df.index)

    # Skip if training data is too small
    if len(X_train) < 5 or y_train.isna().all():
        logging.warning(f"Training set too small or all NaN for {target} ({len(X_train)} rows)")
        mean_value = float(y_train.mean()) if np.isfinite(y_train.mean()) else 0.0
        return None, pd.Series(np.full(len(test_df), mean_value), index=test_df.index)

    # Hyperparameter grid
    params = {
        'n_estimators': [150, 300],
        'max_depth': [3, 5, 7],
        'learning_rate': [0.1, 0.05],
        'subsample': [0.8, 1.0],
        'colsample_bytree': [0.8, 1.0],
        'reg_lambda': [1.0, 2.0],
    }

    # Train model with GridSearchCV
    try:
        model = XGBRegressor(random_state=SEED, objective='reg:squarederror')
        grid = GridSearchCV(model, params, scoring='r2', cv=min(3, len(X_train)), n_jobs=-1)
        grid.fit(X_train, y_train)
        best_model = grid.best_estimator_
        logging.debug(f"Best XGBoost parameters for {target}: {grid.best_params_}")
    except Exception as e:
        logging.error(f"GridSearchCV failed for {target}: {e}")
        mean_value = float(y_train.mean()) if np.isfinite(y_train.mean()) else 0.0
        return None, pd.Series(np.full(len(test_df), mean_value), index=test_df.index)

    # Predict
    try:
        X_test = X_test.reindex(columns=X_train.columns)
        preds = pd.Series(best_model.predict(X_test), index=test_df.index)
        preds = preds.fillna(float(y_train.mean()))
        logging.debug(f"XGBoost predictions shape for {target}: {preds.shape}")
    except Exception as e:
        logging.error(f"Prediction failed for {target}: {e}")
        mean_value = float(y_train.mean()) if np.isfinite(y_train.mean()) else 0.0
        preds = pd.Series(np.full(len(test_df), mean_value), index=test_df.index)

    # Clip predictions to realistic range
    try:
        upper_bound = y_train.max() * 1.5 if y_train.max() > 0 else 1.0
        preds = preds.clip(lower=0, upper=upper_bound)
        logging.debug(f"Predictions clipped to range [0, {upper_bound}] for {target}")
    except Exception as e:
        logging.error(f"Prediction clipping failed for {target}: {e}")
        mean_value = float(y_train.mean()) if np.isfinite(y_train.mean()) else 0.0
        preds = pd.Series(np.full(len(test_df), mean_value), index=test_df.index)

    return best_model, preds
