from __future__ import annotations
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.impute import SimpleImputer
import logging
import tensorflow as tf

from ..config import FREQ, TARGET_COLUMNS
from ..utils.data_prep import create_features_combined
from ..utils.clean import clean_features_fixed

logging.basicConfig(level=logging.DEBUG, format="%(asctime)s - %(levelname)s - %(message)s")


def predict_multi_target_next_n_weeks(
    best_models: dict,
    df_with_feats: pd.DataFrame,
    base_df: pd.DataFrame,
    features_by_target: dict,
    n_weeks: int,
    meta_info: dict | None = None,
    oof_predictions: dict | None = None,
    retrain_during_forecast: bool = True,
) -> tuple[pd.DataFrame, dict]:

    FREQ = df_with_feats.index.freqstr or "W-SUN"
    TARGET_COLUMNS = list(best_models.keys())
    meta_buffers = {t: {"meta_train_X": [], "meta_train_y": []} for t in TARGET_COLUMNS}

    # ----------------------------
    # Remove targets from features for imputer and model
    # ----------------------------
    feature_cols = [c for c in df_with_feats.columns if c not in TARGET_COLUMNS]
    imputer = SimpleImputer(strategy="mean")
    imputer.fit(df_with_feats[feature_cols])  # Fit only on features

    # ----------------------------
    # Helper: align features for model
    # ----------------------------
    def _align_features_for_model(X_df: pd.DataFrame, model_obj, fallback_cols: list) -> pd.DataFrame:
        """
        Ensure X_df has exactly the columns the model expects.
        Missing columns are filled with 0.
        Extra columns are dropped.
        """
        model_feat_names = getattr(model_obj, "feature_names_in_", fallback_cols)
        X_aligned = X_df.reindex(columns=model_feat_names, fill_value=0.0)
        return X_aligned

    # ----------------------------
    # Generate future features
    # ----------------------------
    def _generate_future_features(history: pd.DataFrame, next_index: pd.DatetimeIndex) -> pd.DataFrame:
        future_stub = pd.DataFrame(index=next_index, columns=history.columns)
    
        # Adjust to new signature: train, test, cal, exog
        _, test_feats, _ = create_features_combined(
            history,        # train
            future_stub,    # test
            cal=None,       # or your calendar df if you have one
            exog=None       # or your exogenous df if you have one
        )

        # Keep only feature columns seen during training
        test_feats = test_feats[feature_cols]

        # --- STEP 1: clean features ---
        cleaned_features = clean_features_fixed(test_feats, list(test_feats.columns))
        test_feats = test_feats[cleaned_features]

        # --- STEP 2: impute ---
        test_feats = pd.DataFrame(imputer.transform(test_feats), columns=test_feats.columns, index=test_feats.index)

        return test_feats


    # ----------------------------
    # Safe prediction
    # ----------------------------
    def _predict_with_any_model(model_obj, X_next_df: pd.DataFrame, target: str, step: int) -> float:
        try:
            if not isinstance(X_next_df, pd.DataFrame):
                return float(base_df[target].mean())

            # SARIMAX
            if hasattr(model_obj, "get_forecast"):
                exog_cols = getattr(model_obj, "exog_names", None)
                exog_cols = list(exog_cols) if exog_cols is not None else []
                exog_next = X_next_df.reindex(columns=exog_cols).iloc[:1] if exog_cols else None
                fc = model_obj.get_forecast(steps=1, exog=exog_next)
                pred = float(fc.predicted_mean.iloc[0])
                return pred if np.isfinite(pred) else float(base_df[target].mean())

            # ML / LGBM / XGB / HGB / TensorFlow
            if hasattr(model_obj, "predict"):
                X_next = _align_features_for_model(X_next_df, model_obj, list(X_next_df.columns))

                arr = np.asarray(X_next, dtype=np.float32)
                if arr.ndim == 1:
                    arr = arr.reshape(1, -1)

                if "tensorflow" in str(type(model_obj)).lower():
                    pred = model_obj.predict(arr, verbose=0)
                else:
                    pred = model_obj.predict(arr)

                pred = np.nan_to_num(np.asarray(pred).flatten()[0], nan=float(base_df[target].mean()))
                return float(pred) if np.isfinite(pred) else float(base_df[target].mean())

        except Exception as e:
            logging.error(f"Model prediction failed for {target} at step {step}: {e}")
            return float(base_df[target].mean())

    # ----------------------------
    # Retraining helper
    # ----------------------------
    def _safe_retrain_model(model_obj, X_train, y_train, target: str, step: int):
        if not retrain_during_forecast:
            return
        try:
            X_train = np.asarray(X_train)
            y_train = np.asarray(y_train)
            mask = np.isfinite(y_train)
            X_train, y_train = X_train[mask], y_train[mask]
            if len(y_train) < 5 or np.nanstd(y_train) > 1e6:
                return

            # Transform only
            X_train = pd.DataFrame(imputer.transform(X_train), columns=getattr(model_obj, "feature_names_in_", feature_cols))

            if hasattr(model_obj, "partial_fit"):
                model_obj.partial_fit(X_train, y_train)
            elif hasattr(model_obj, "fit"):
                model_feat_names = getattr(model_obj, "feature_names_in_", feature_cols)
                X_train = X_train.reindex(columns=model_feat_names, fill_value=0.0)
                model_obj.fit(X_train, y_train)
        except Exception as e:
            logging.error(f"Retraining failed for {target} at step {step}: {e}")

    # ----------------------------
    # Forecast loop
    # ----------------------------
    history = base_df.copy()
    preds_per_target = {t: [] for t in TARGET_COLUMNS}

    for step in range(n_weeks):
        next_index = pd.date_range(start=history.index.max() + pd.Timedelta(weeks=1), periods=1, freq=FREQ)
        history = pd.concat([history, pd.DataFrame(index=next_index, columns=history.columns)])

        test_feats = _generate_future_features(history, next_index)

        for target in TARGET_COLUMNS:
            pred_value = 0.0
            if target not in best_models:
                preds_per_target[target].append(pred_value)
                history.at[next_index[0], target] = pred_value
                continue

            best_name, best_model = best_models[target]

            # --- Build safe X_next ---
            feature_list = (features_by_target.get(target) or [])
            cols_for_next = feature_list or list(test_feats.columns)
            X_next = _align_features_for_model(test_feats.iloc[:1], best_model, cols_for_next)

            try:
                # Meta-Ensemble
                if best_name == "Meta-Ensemble":
                    base_models, meta_model = meta_info[target]
                    model_preds = [_predict_with_any_model(base_models[m], X_next, target, step) for m in sorted(base_models.keys())]
                    pred_value = float(np.asarray(meta_model.predict([model_preds]))[0]) if all(np.isfinite(model_preds)) else float(base_df[target].mean())

                    if retrain_during_forecast:
                        meta_buffers[target]["meta_train_X"].append(model_preds)
                        meta_buffers[target]["meta_train_y"].append(pred_value)
                        _safe_retrain_model(meta_model, np.asarray(meta_buffers[target]["meta_train_X"]),
                                            np.asarray(meta_buffers[target]["meta_train_y"]), target, step)

                # Hybrid SARIMAX
                elif isinstance(best_name, str) and "Hybrid SARIMAX" in best_name:
                    sarimax = best_model["sarimax"]
                    ml_model = best_model["ml_model"]
                    res_scale = best_model.get("residual_scale", 1.0)
                    exog_cols = getattr(sarimax, "exog_names", [])
                    exog_next = X_next.reindex(columns=exog_cols) if exog_cols else None

                    sarimax_part = float(sarimax.get_forecast(steps=1, exog=exog_next).predicted_mean.iloc[0]) if exog_next is not None else float(base_df[target].mean())
                    res_part = _predict_with_any_model(ml_model, X_next, target, step) * res_scale
                    pred_value = sarimax_part + res_part

                    if retrain_during_forecast:
                        res_train_target = history[target] - sarimax.predict(start=history.index[0], end=history.index[-1])
                        _safe_retrain_model(ml_model, df_with_feats.reindex(columns=cols_for_next).loc[history.index], res_train_target, target, step)

                # Plain ML / LSTM
                else:
                    pred_value = _predict_with_any_model(best_model, X_next, target, step)
                    if retrain_during_forecast:
                        _safe_retrain_model(best_model, df_with_feats.reindex(columns=cols_for_next).loc[history.index],
                                            history[target], target, step)

            except Exception as e:
                logging.error(f"Prediction failed for target '{target}' at step {step+1}: {e}")
                pred_value = float(base_df[target].mean())

            preds_per_target[target].append(pred_value)
            history.at[next_index[0], target] = pred_value

        # carry-forward safety
        for t in TARGET_COLUMNS:
            if len(preds_per_target[t]) < step + 1:
                last_value = history[t].iloc[-2] if len(history[t]) > 1 else float(base_df[t].mean())
                preds_per_target[t].append(last_value)
                history.at[next_index[0], t] = last_value

    forecast_index = pd.date_range(start=base_df.index.max() + pd.Timedelta(weeks=1), periods=n_weeks, freq=FREQ)
    forecast_df = pd.DataFrame({t: preds_per_target[t] for t in TARGET_COLUMNS}, index=forecast_index)

    metrics_dict = {}
    if oof_predictions:
        for target, (y_true_raw, y_pred_raw) in oof_predictions.items():
            y_true = np.asarray(y_true_raw, dtype=float)
            y_pred = np.asarray(y_pred_raw, dtype=float)
            mask = np.isfinite(y_true) & np.isfinite(y_pred)
            if mask.sum() == 0:
                continue
            mae = mean_absolute_error(y_true[mask], y_pred[mask])
            rmse = mean_squared_error(y_true[mask], y_pred[mask]) ** 0.5
            denom = np.where(y_true[mask] == 0, np.nan, y_true[mask])
            mape = np.nanmean(np.abs((y_true[mask] - y_pred[mask]) / denom)) * 100
            metrics_dict[target] = {"MAE": mae, "RMSE": rmse, "MAPE%": mape}

    return forecast_df, metrics_dict
