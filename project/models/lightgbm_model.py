from __future__ import annotations
import pandas as pd
import numpy as np
from lightgbm import LGBMRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.impute import SimpleImputer
import logging

from ..config import SEED

logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')


def run_lightgbm(
    train_X: pd.DataFrame,
    test_X: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    features: list[str],
    target: str,
    base_preds: dict | None = None
):
    # Create DataFrames with target column for compatibility
    train_df = train_X.copy()
    train_df[target] = y_train
    test_df = test_X.copy()
    test_df[target] = y_test
    """
    Train a LightGBM model compatible with multiple features, 
    with error handling and feature alignment.
    Returns: (trained_model, predictions, metadata)
    """
    try:
        train_df = train_df.copy().sort_index()
        test_df = test_df.copy().sort_index()

        # --- Check for missing features ---
        missing_features = [f for f in features if f not in train_df.columns or f not in test_df.columns]
        if missing_features:
            logging.warning(f"Critical features missing for {target}: {missing_features[:10]}{'...' if len(missing_features) > 10 else ''}")

        # --- Select available features ---
        available_features = [f for f in features if f in train_df.columns and f in test_df.columns]
        if not available_features:
            logging.error(f"No usable features found for {target}. Falling back to mean forecast.")
            mean_val = float(train_df[target].mean()) if np.isfinite(train_df[target].mean()) else 0.0
            preds = np.full(len(test_df), mean_val)
            metadata = {
                "lower_preds": preds,
                "upper_preds": preds,
                "note": "fallback",
                "base_preds": {"lgbm": pd.Series(preds, index=test_df.index)}
            }
            logging.debug(f"[{target}] Fallback preds length={len(preds)}, sample={preds[:5]}")
            return None, preds, metadata
        
        # --- Additional validation ---
        if len(available_features) < len(features) * 0.5:  # Less than 50% of features available
            logging.warning(f"[{target}] Only {len(available_features)}/{len(features)} features available. This may affect model performance.")

        # --- Extract train/test ---
        X_train, y_train = train_df[available_features].copy(), train_df[target].copy()
        X_test = test_df[available_features].copy()

        # --- Impute missing values ---
        imputer = SimpleImputer(strategy="mean")
        X_train = pd.DataFrame(imputer.fit_transform(X_train), columns=available_features, index=X_train.index)
        X_test = pd.DataFrame(imputer.transform(X_test), columns=available_features, index=X_test.index)
        y_train = y_train.replace([np.inf, -np.inf], np.nan).fillna(y_train.mean())

        # --- Fallback for very small dataset ---
        if len(X_train) < 5 or y_train.isna().all():
            logging.warning(f"Small training set for {target}. Returning mean prediction.")
            mean_val = float(y_train.mean()) if np.isfinite(y_train.mean()) else 0.0
            preds = np.full(len(X_test), mean_val)
            metadata = {
                "lower_preds": preds,
                "upper_preds": preds,
                "note": "fallback",
                "base_preds": {"lgbm": pd.Series(preds, index=X_test.index)}
            }
            logging.debug(f"[{target}] Fallback preds length={len(preds)}, sample={preds[:5]}")
            return None, preds, metadata

        # --- Hyperparameter grid ---
        params = {
            "num_leaves": [15, 31],
            "learning_rate": [0.1, 0.15],
            "n_estimators": [50, 100, 150],
            "subsample": [0.8, 0.9],
            "colsample_bytree": [0.8, 0.9],
            "reg_lambda": [0.5],
            "reg_alpha": [0.0],
            "min_child_samples": [10],
            "max_depth": [3, 5]
        }


        # --- Train with GridSearchCV ---
        try:
            model = LGBMRegressor(random_state=SEED, verbose=-1)
            grid = GridSearchCV(model, params, scoring="r2", cv=3, n_jobs=-1)
            grid.fit(X_train, y_train)
            best_model = grid.best_estimator_
            
            # Store feature names on the model for prediction
            best_model.feature_names_ = list(X_train.columns)
            
            logging.debug(f"Best params for {target}: {grid.best_params_}")
        except Exception as e:
            logging.error(f"GridSearchCV failed for {target}: {e}")
            mean_val = float(y_train.mean()) if np.isfinite(y_train.mean()) else 0.0
            preds = np.full(len(X_test), mean_val)
            metadata = {
                "lower_preds": preds,
                "upper_preds": preds,
                "note": "fallback",
                "base_preds": {"lgbm": pd.Series(preds, index=X_test.index)}
            }
            logging.debug(f"[{target}] GridSearch fallback preds length={len(preds)}, sample={preds[:5]}")
            return None, preds, metadata

        # --- Feature alignment ---
        X_test = X_test.reindex(columns=X_train.columns, fill_value=0.0)

        # --- Predictions ---
        try:
            preds = best_model.predict(X_test)
            preds = np.nan_to_num(preds, nan=float(y_train.mean()))
        except Exception as e:
            logging.error(f"Prediction failed for {target}: {e}")
            preds = np.full(len(X_test), float(y_train.mean()))

        # --- Quantile bounds ---
        try:
            lower_model = LGBMRegressor(objective="quantile", alpha=0.05, random_state=SEED, verbose=-1, **grid.best_params_)
            upper_model = LGBMRegressor(objective="quantile", alpha=0.95, random_state=SEED, verbose=-1, **grid.best_params_)
            lower_model.fit(X_train, y_train)
            upper_model.fit(X_train, y_train)
            lower_preds = np.nan_to_num(lower_model.predict(X_test), nan=float(y_train.mean()))
            upper_preds = np.nan_to_num(upper_model.predict(X_test), nan=float(y_train.mean()))
        except Exception as e:
            logging.warning(f"Quantile prediction failed for {target}: {e}")
            lower_preds = np.full(len(X_test), float(y_train.mean()))
            upper_preds = np.full(len(X_test), float(y_train.mean()))

        # --- Metadata including base_preds for meta-ensemble ---
        metadata = {
            "lower_preds": lower_preds,
            "upper_preds": upper_preds,
            "note": "success",
            "base_preds": {"lgbm": pd.Series(preds, index=X_test.index)}
        }

        logging.info(f"[{target}] LightGBM model trained and predictions ready.")
        logging.debug(f"[{target}] LightGBM preds length={len(preds)}, sample={preds[:10]}, note={metadata['note']}, used_features={available_features}")

        return best_model, preds, metadata

    except Exception as e:
        logging.error(f"LightGBM model failed for target '{target}': {e}")
        preds = np.full(len(test_df), 0.0)
        metadata = {
            "lower_preds": preds,
            "upper_preds": preds,
            "note": "failed",
            "base_preds": {"lgbm": pd.Series(preds, index=test_df.index)}
        }
        logging.debug(f"[{target}] Hard failure preds length={len(preds)}, sample={preds[:5]}")
        return None, preds, metadata
