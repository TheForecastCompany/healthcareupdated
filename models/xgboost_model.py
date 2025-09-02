from __future__ import annotations
import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.impute import SimpleImputer
import logging

from ..config import SEED
from ..utils.clean import clean_features

logging.basicConfig(level=logging.DEBUG, format="%(asctime)s - %(levelname)s - %(message)s")


def run_xgboost(train_X: pd.DataFrame, test_X: pd.DataFrame,
                y_train: pd.Series, y_test: pd.Series,
                features: list[str], target: str,
                base_preds: pd.Series | None = None):
    """Train an XGBoost model with optional base_preds for stacking."""
    metadata = {}

    logging.info(f"[{target}] Starting XGBoost training")
    logging.debug(f"[{target}] Input shapes: train_X={train_X.shape}, test_X={test_X.shape}, "
                  f"y_train={y_train.shape}, y_test={y_test.shape}")
    logging.debug(f"[{target}] Initial features: {features[:10]}{'...' if len(features) > 10 else ''}")

    # ----------------- VALIDATION -----------------
    if not isinstance(train_X, pd.DataFrame) or not isinstance(test_X, pd.DataFrame):
        raise ValueError("train_X and test_X must be pandas DataFrames")
    if not isinstance(y_train, pd.Series) or not isinstance(y_test, pd.Series):
        raise ValueError("y_train and y_test must be pandas Series")
    if y_train.name != target or y_test.name != target:
        raise ValueError(f"y_train/y_test name does not match target: {target}")
    if not features:
        raise ValueError(f"No features provided for target '{target}'")

    # ----------------- FEATURE CLEANING -----------------
    good_features = clean_features(train_X, features)
    logging.debug(f"[{target}] Features after cleaning: {good_features}")

    if not good_features:
        logging.warning(f"[{target}] No valid features left after cleaning")
        mean_value = float(y_train.mean()) if np.isfinite(y_train.mean()) else 0.0
        metadata = {"used_features": [], "note": "no_valid_features"}
        return None, pd.Series(np.full(len(test_X), mean_value), index=test_X.index), metadata

    # ----------------- BASE PREDS -----------------
    if base_preds is not None:
        logging.debug(f"[{target}] Adding base_preds to features")
        base_train = base_preds.reindex(train_X.index).fillna(0.0)
        base_test = base_preds.reindex(test_X.index).fillna(0.0)
        train_X = train_X.copy()
        test_X = test_X.copy()
        train_X["base_preds"] = base_train
        test_X["base_preds"] = base_test
        good_features = good_features + ["base_preds"]

    # ----------------- ALIGN FEATURE SETS -----------------
    missing_in_train = [f for f in good_features if f not in train_X.columns]
    missing_in_test = [f for f in good_features if f not in test_X.columns]
    if missing_in_train or missing_in_test:
        logging.warning(f"[{target}] Critical features missing. "
                        f"Train missing={missing_in_train}, Test missing={missing_in_test}")
        good_features = [f for f in good_features
                         if f in train_X.columns and f in test_X.columns]
        if not good_features:
            mean_value = float(y_train.mean()) if np.isfinite(y_train.mean()) else 0.0
            metadata = {"used_features": [], "note": "all_features_missing"}
            return None, pd.Series(np.full(len(test_X), mean_value), index=test_X.index), metadata

    # ----------------- IMPUTATION -----------------
    try:
        imputer = SimpleImputer(strategy="mean")
        X_train_clean = imputer.fit_transform(train_X[good_features])
        X_test_clean = imputer.transform(test_X[good_features])
        y_train_clean = imputer.fit_transform(y_train.to_frame()).ravel()
        logging.debug(f"[{target}] Shapes after imputation: X_train={X_train_clean.shape}, X_test={X_test_clean.shape}")
    except Exception as e:
        logging.error(f"[{target}] Imputation failed: {e}")
        mean_value = float(y_train.mean()) if np.isfinite(y_train.mean()) else 0.0
        metadata = {"used_features": good_features, "note": "imputation_failed"}
        return None, pd.Series(np.full(len(test_X), mean_value), index=test_X.index), metadata

    # ----------------- SANITY CHECKS -----------------
    if len(X_train_clean) < 10 or np.all(np.isnan(y_train_clean)) \
       or np.any(pd.DataFrame(X_train_clean).nunique().le(1)):
        logging.warning(f"[{target}] Insufficient training data or constant features")
        mean_value = float(np.nanmean(y_train_clean)) if np.isfinite(np.nanmean(y_train_clean)) else 0.0
        metadata = {"used_features": good_features, "note": "insufficient_training_or_constant"}
        return None, pd.Series(np.full(len(test_X), mean_value), index=test_X.index), metadata

    # ----------------- MODEL TRAINING -----------------
    params = {
    "n_estimators": [100, 200],        # smaller, faster
    "max_depth": [3, 5],              # shallow trees run fast
    "learning_rate": [0.05, 0.1],     # practical sweet spot
    "subsample": [0.8, 1.0],          # stable values
    "colsample_bytree": [0.7, 1.0],   # modest range
    "reg_lambda": [1, 5],             # regularization only where it matters
}

    best_model = None
    try:
        logging.info(f"[{target}] Running GridSearchCV for XGBoost")
        model = XGBRegressor(random_state=SEED, objective="reg:squarederror")
        grid = GridSearchCV(model, params, scoring="r2",
                            cv=min(3, len(X_train_clean)), n_jobs=-1,
                            error_score="raise")
        grid.fit(X_train_clean, y_train_clean)
        best_model = grid.best_estimator_
        metadata = {"used_features": good_features, "best_params": grid.best_params_}
        logging.debug(f"[{target}] Best XGBoost parameters: {grid.best_params_}")
    except Exception as e:
        logging.error(f"[{target}] GridSearchCV failed: {e}")
        try:
            best_model = XGBRegressor(
                n_estimators=200, max_depth=3, learning_rate=0.1,
                subsample=0.8, colsample_bytree=0.8,
                random_state=SEED, objective="reg:squarederror"
            )
            best_model.fit(X_train_clean, y_train_clean)
            metadata = {"used_features": good_features, "note": "fallback_model_used"}
            logging.warning(f"[{target}] Fallback XGBoost model used")
        except Exception as e2:
            logging.error(f"[{target}] Fallback training failed: {e2}")
            mean_value = float(np.nanmean(y_train_clean)) if np.isfinite(np.nanmean(y_train_clean)) else 0.0
            metadata = {"used_features": good_features, "note": "training_failed"}
            return None, pd.Series(np.full(len(test_X), mean_value), index=test_X.index), metadata

    # ----------------- PREDICTION -----------------
    try:
        preds = pd.Series(best_model.predict(X_test_clean), index=test_X.index)
        logging.debug(f"[{target}] Prediction sample: {preds.head(5).tolist()}")
    except Exception as e:
        logging.error(f"[{target}] Prediction failed: {e}")
        mean_value = float(np.nanmean(y_train_clean)) if np.isfinite(np.nanmean(y_train_clean)) else 0.0
        preds = pd.Series(np.full(len(test_X), mean_value), index=test_X.index)
        metadata["note"] = "prediction_failed"

    # ----------------- CLIPPING -----------------
    try:
        upper_bound = np.nanmax(y_train_clean) * 1.5 if np.nanmax(y_train_clean) > 0 else 1.0
        preds = preds.fillna(np.nanmean(y_train_clean)).clip(lower=0, upper=upper_bound)
    except Exception as e:
        logging.error(f"[{target}] Prediction clipping failed: {e}")
        mean_value = float(np.nanmean(y_train_clean)) if np.isfinite(np.nanmean(y_train_clean)) else 0.0
        preds = pd.Series(np.full(len(test_X), mean_value), index=test_X.index)
        metadata["note"] = "clipping_failed"

    logging.info(f"[{target}] XGBoost training complete. "
                 f"Features used={len(good_features)}, preds length={len(preds)}")

    return best_model, preds, metadata

