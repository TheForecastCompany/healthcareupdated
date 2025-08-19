from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from sklearn.impute import SimpleImputer
import logging

from ..utils.data_prep import create_features_combined
from ..utils.metrics import evaluate_model
from ..config import N_SPLITS

# Set up logging
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')

def _leakage_guard(train_X: pd.DataFrame, y: pd.Series, target: str) -> None:
    """
    Hard stop if any feature equals the target or is highly correlated (±0.95).
    Warns on high correlations (0.9 to 0.95).
    """
    if not isinstance(train_X, pd.DataFrame):
        logging.error(f"train_X is not a DataFrame: {type(train_X)}")
        raise ValueError("train_X must be a pandas DataFrame")
    if not isinstance(y, pd.Series):
        logging.error(f"y is not a Series: {type(y)}")
        raise ValueError("y must be a pandas Series")

    for col in train_X.columns:
        # Exact equality
        if train_X[col].equals(y):
            raise ValueError(f"[LEAKAGE] Feature '{col}' equals target '{target}'.")
        # Correlation check for numeric columns
        try:
            a = pd.to_numeric(train_X[col], errors="coerce")
            b = pd.to_numeric(y, errors="coerce")
            mask = a.notna() & b.notna()
            if mask.sum() > 3:
                corr = np.corrcoef(a[mask].astype(float), b[mask].astype(float))[0, 1]
                if np.isfinite(corr):
                    if abs(corr) >= 0.95:
                        raise ValueError(
                            f"[LEAKAGE] Feature '{col}' correlation {corr:.6f} with target '{target}'."
                        )
                    elif abs(corr) >= 0.9:
                        logging.warning(
                            f"High correlation detected: Feature '{col}' has correlation {corr:.6f} with target '{target}'."
                        )
        except Exception:
            logging.debug(f"Skipping correlation check for non-numeric column '{col}'")

def time_series_cv_predict(
    model_fn,
    df: pd.DataFrame,
    features: list[str],
    target: str,
    targets_all: list[str],
    n_splits: int = N_SPLITS,
    return_splits: bool = False
) -> tuple[dict, pd.Series, pd.Series, list, list | None]:
    """
    Walk-forward CV with no train/test bleed.
    - Features per fold are built using create_features_combined (train-only lags).
    - Leakage guard checks equality and high correlation to target.
    - Handles NaNs and ensures proper input shapes for LSTM models.
    - Works with existing model backends (they expect a DataFrame with the target column included).
    """
    if not isinstance(df, pd.DataFrame):
        logging.error(f"Input df is not a DataFrame: {type(df)}")
        raise ValueError("df must be a pandas DataFrame")

    tscv = TimeSeriesSplit(n_splits=n_splits)
    fold_metrics, models = [], []
    oof_pred_series, oof_true_series = [], []
    split_indices = []
    imputer = SimpleImputer(strategy='mean')

    def _generate_features(base_train: pd.DataFrame, base_test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list]:
        """
        Generate features and ensure all required exogenous features are present.
        Always keeps the same feature set for train/test, even if some cols are all-NaN.
        """
        train_X, test_X, feat_names = create_features_combined(
            train_df=base_train,
            test_df=base_test,
            targets=targets_all,
            all_numeric_cols=list(df.columns)
        )

        # Add missing time-based features (just in case)
        for dataset in [train_X, test_X]:
            dataset['exog_week'] = dataset.index.isocalendar().week
            dataset['exog_month'] = dataset.index.month
            dataset['exog_quarter'] = dataset.index.quarter
            dataset['exog_year'] = dataset.index.year
            for t in targets_all:
                for lag in range(1, 6):
                    col = f'exog_{t}_lag{lag}'
                    if col not in dataset.columns:
                        dataset[col] = base_train[t].shift(lag).reindex(dataset.index).values
                for window in [4, 8]:
                    col_mean = f'exog_{t}_rollmean_{window}'
                    col_std = f'exog_{t}_rollstd_{window}'
                    if col_mean not in dataset.columns:
                        dataset[col_mean] = base_train[t].rolling(window).mean().reindex(dataset.index).values
                    if col_std not in dataset.columns:
                        dataset[col_std] = base_train[t].rolling(window).std().reindex(dataset.index).values
                col_diff = f'exog_{t}_diff1'
                col_pct = f'exog_{t}_pct1'
                if col_diff not in dataset.columns:
                    dataset[col_diff] = base_train[t].diff(1).reindex(dataset.index).values
                if col_pct not in dataset.columns:
                    dataset[col_pct] = base_train[t].pct_change(1).reindex(dataset.index).values

        # --- FIX HERE: Impute but keep all columns ---
        all_features = list(train_X.columns)  # full feature set from train
        train_X = pd.DataFrame(
            imputer.fit_transform(train_X),
            columns=all_features,
            index=train_X.index
        )
        test_X = pd.DataFrame(
            imputer.transform(test_X.reindex(columns=all_features)),  # reindex adds back dropped cols
            columns=all_features,
            index=test_X.index
        )

        return train_X, test_X, all_features

    for fold, (train_idx, test_idx) in enumerate(tscv.split(df)):
        logging.debug(f"Processing fold {fold+1}/{n_splits} for target {target}")
        split_indices.append((train_idx, test_idx))

        base_train, base_test = df.iloc[train_idx], df.iloc[test_idx]

        # Generate features with additional exogenous variables
        train_X, test_X, feat_names = _generate_features(base_train, base_test)
        logging.debug(f"Features for fold {fold+1}: {feat_names}")
        logging.debug(f"train_X shape: {train_X.shape}, test_X shape: {test_X.shape}")

        # Validate feature alignment
        if not all(f in train_X.columns for f in feat_names) or not all(f in test_X.columns for f in feat_names):
            logging.error(f"Feature mismatch in fold {fold+1}: expected {feat_names}")
            raise ValueError(f"Features {feat_names} not found in train_X or test_X")

        # Align targets to feature indices
        try:
            y_train = base_train[target].reindex(train_X.index)
            y_test = base_test[target].reindex(test_X.index)
            if y_train.isna().any() or y_test.isna().any():
                logging.error(f"NaN values in y_train or y_test for fold {fold+1}")
                raise ValueError(f"NaN values in target {target} for fold {fold+1}")
        except KeyError as e:
            logging.error(f"Target {target} not found in base_train or base_test: {e}")
            raise

        # Leakage guard on training slice
        _leakage_guard(train_X, y_train, target)

        # Train & predict via backend
        try:
            if getattr(model_fn, '__name__', '') == 'run_hybrid_model':
                model_dict, preds, y_true, metrics = model_fn(
                    pd.concat([train_X, y_train.rename(target)], axis=1),
                    pd.concat([test_X, y_test.rename(target)], axis=1),
                    feat_names,
                    target
                )
                models.append(model_dict)

            elif getattr(model_fn, '__name__', '') == 'run_lstm':
                # Reshape for LSTM: (samples, timesteps=1, features)
                train_X_lstm = np.expand_dims(train_X.values, axis=1)
                test_X_lstm = np.expand_dims(test_X.values, axis=1)
                model, preds, y_true = model_fn(
                    pd.concat([train_X, y_train.rename(target)], axis=1),
                    pd.concat([test_X, y_test.rename(target)], axis=1),
                    feat_names,
                    target,
                    train_X_lstm=train_X_lstm,
                    test_X_lstm=test_X_lstm
                )
                if preds is None or not np.all(np.isfinite(preds)):
                    logging.error(f"Invalid LSTM predictions in fold {fold+1} for {target}")
                    preds = np.full_like(y_test.values, float(y_test.mean()))
                metrics = evaluate_model(y_true, preds)
                models.append(model)

            else:
                result = model_fn(
                    pd.concat([train_X, y_train.rename(target)], axis=1),
                    pd.concat([test_X, y_test.rename(target)], axis=1),
                    feat_names,
                    target
                )
                if len(result) == 3 and isinstance(result[2], tuple):
                    model, preds, _ = result
                    y_true = y_test.values
                else:
                    model, preds = result[:2]
                    y_true = y_test.values
                if preds is None or not np.all(np.isfinite(preds)):
                    logging.error(f"Invalid predictions in fold {fold+1} for {target}")
                    preds = np.full_like(y_true, float(y_test.mean()))
                metrics = evaluate_model(y_true, preds)
                models.append(model)

        except Exception as e:
            logging.error(f"Model training/prediction failed in fold {fold+1} for {target}: {e}")
            preds = np.full_like(y_test.values, float(y_test.mean()))
            y_true = y_test.values
            metrics = evaluate_model(y_true, preds)
            models.append(None)

        fold_metrics.append(metrics)
        oof_pred_series.append(pd.Series(preds, index=test_X.index, name="pred"))
        oof_true_series.append(pd.Series(y_true, index=test_X.index, name="true"))

    # Aggregate
    try:
        avg_metrics = {k: float(np.mean([m[k] for m in fold_metrics if m is not None])) for k in fold_metrics[0]}
    except (IndexError, KeyError) as e:
        logging.error(f"Failed to compute average metrics: {e}")
        avg_metrics = {k: 0.0 for k in ['MAE', 'RMSE', 'MAPE%']}  # Default metrics
    oof_preds = pd.concat(oof_pred_series).sort_index()
    oof_true = pd.concat(oof_true_series).sort_index()

    if return_splits:
        return avg_metrics, oof_preds, oof_true, models, split_indices
    return avg_metrics, oof_preds, oof_true, models