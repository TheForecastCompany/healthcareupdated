import os
import pandas as pd
import numpy as np
import logging
from collections import defaultdict
from ..utils.save_load import load_model, predict
from ..utils.data_prep import create_features_combined
from ..config import TARGET_COLUMNS, FORECAST_WEEKS, MODEL_DIR

def forecast_with_saved_models(base_df: pd.DataFrame) -> pd.DataFrame:
    """
    Multi-target forecasting with maximal debug logging for single, hybrid, and meta-ensemble models.
    """

    logging.debug("=== Starting forecast_with_saved_models ===")
    logging.debug(f"Base dataframe shape: {base_df.shape} | Columns: {base_df.columns.tolist()}")
    df = base_df.copy()
    all_forecasts = []
    missing_features_summary = defaultdict(set)

    # ---- metrics helper ----
    def evaluate_model(y_true, y_pred) -> dict:
        from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
        y_true = np.array(y_true) if isinstance(y_true, (pd.Series, list)) else y_true
        y_pred = np.array(y_pred) if isinstance(y_pred, (pd.Series, list)) else y_pred
        logging.debug(f"Evaluating model: y_true.shape={y_true.shape}, y_pred.shape={y_pred.shape}")
        mask = np.isfinite(y_true) & np.isfinite(y_pred)
        y_true_clean, y_pred_clean = y_true[mask], y_pred[mask]
        y_true = np.where(np.isfinite(y_true), y_true, np.mean(y_true_clean))
        y_pred = np.where(np.isfinite(y_pred), y_pred, np.mean(y_pred_clean))
        out = {}
        try: out["r2"] = r2_score(y_true, y_pred) if np.std(y_true) > 1e-8 and np.std(y_pred) > 1e-8 else np.nan
        except Exception as e: 
            logging.debug(f"R2 calculation failed: {e}")
            out["r2"] = np.nan
        try: out["mae"] = mean_absolute_error(y_true, y_pred)
        except Exception as e:
            logging.debug(f"MAE calculation failed: {e}")
            out["mae"] = np.nan
        try: out["rmse"] = np.sqrt(mean_squared_error(y_true, y_pred))
        except Exception as e:
            logging.debug(f"RMSE calculation failed: {e}")
            out["rmse"] = np.nan
        try: out["corr"] = np.corrcoef(y_true, y_pred)[0, 1] if np.std(y_true) > 1e-8 and np.std(y_pred) > 1e-8 else np.nan
        except Exception as e:
            logging.debug(f"Correlation calculation failed: {e}")
            out["corr"] = np.nan
        try:
            nz = np.abs(y_true) > 1e-8
            out["mape"] = np.mean(np.abs((y_true[nz] - y_pred[nz]) / y_true[nz])) * 100 if np.any(nz) else np.nan
        except Exception as e:
            logging.debug(f"MAPE calculation failed: {e}")
            out["mape"] = np.nan
        logging.debug(f"Computed metrics: {out}")
        return out

    # ---- main forecast loop ----
    for week in range(FORECAST_WEEKS):
        logging.debug(f"\n=== Forecasting week {week+1}/{FORECAST_WEEKS} ===")
        week_forecast = {}

        # ---- create features ----
        logging.debug("Creating features for next week...")
        X_next, _, _, _, _ = create_features_combined(df, df.iloc[[-1]], targets=TARGET_COLUMNS)
        logging.debug(f"Feature matrix shape: {X_next.shape} | Columns: {X_next.columns.tolist()}")

        current_date = df.index[-1] + pd.Timedelta(weeks=1)
        logging.debug(f"Forecast date: {current_date}")

        # ---- load models ----
        model_store = {}
        single_targets, meta_targets = [], []

        for target in TARGET_COLUMNS:
            try:
                model_name, model_obj, features = load_model(target)
                model_store[target] = (model_name, model_obj, features)
                logging.debug(f"Loaded model for '{target}': {model_name} | Features: {features} | Type: {type(model_obj)}")
                # ---- meta detection
                is_meta = isinstance(model_obj, dict) and "meta_model" in model_obj and "base_models" in model_obj
                (meta_targets if is_meta else single_targets).append(target)
            except FileNotFoundError:
                logging.error(f"Model file not found for '{target}', using last known value.")
                week_forecast[target] = float(df[target].iloc[-1])

        logging.debug(f"Single targets: {single_targets}")
        logging.debug(f"Meta targets: {meta_targets}")

        # -------- single/hybrid models --------
        for target in single_targets:
            try:
                model_name, model_obj, features = model_store[target]
                X_target_df = X_next.copy()
                for f in features:
                    if f not in X_target_df.columns:
                        logging.debug(f"Feature '{f}' missing for target '{target}', reconstructing as 0")
                        missing_features_summary[target].add(f)
                        X_target_df[f] = 0.0
                X_input = X_target_df[features].iloc[-1:]
                logging.debug(f"X_input shape for '{target}': {X_input.shape}")
                pred = predict(model_name, model_obj, X_input, expected_features=features)
                logging.debug(f"Raw prediction for '{target}': {pred}")

                if isinstance(pred, dict):
                    pred = np.mean([float(v.flatten()[0]) if hasattr(v, "flatten") else float(v) for v in pred.values()])
                elif isinstance(pred, (list, pd.Series, np.ndarray)):
                    arr = np.array(pred).flatten()
                    pred = float(arr[-1]) if arr.size > 0 else float(df[target].iloc[-1])
                elif np.isscalar(pred):
                    pred = float(pred)
                else:
                    pred = float(df[target].iloc[-1])

                week_forecast[target] = pred
                metrics = evaluate_model([df[target].iloc[-1]], [pred])
                logging.info(f"Week {week+1} | Target '{target}' | Metrics: {metrics}")
            except Exception as e:
                logging.warning(f"Failed to forecast '{target}' at week {week+1}: {e}")
                week_forecast[target] = float(df[target].iloc[-1])

                # -------- meta-ensemble models --------
        for target in meta_targets:
            try:
                model_name, model_obj, features = model_store[target]
                X_target_df = X_next.copy()
                for f in features:
                    if f not in X_target_df.columns:
                        X_target_df[f] = 0.0

                # --- compute base model predictions ---
                base_preds = []
                for base_name, base_model in model_obj["base_models"].items():
                    base_features = model_obj["base_features"][base_name]  # make sure you store this during training
                    X_base = X_target_df[base_features].iloc[-1:]
                    pred_base = predict(base_name, base_model, X_base, expected_features=base_features)
                    if isinstance(pred_base, (list, np.ndarray, pd.Series)):
                        pred_base = float(np.array(pred_base).flatten()[-1])
                    else:
                        pred_base = float(pred_base)
                    base_preds.append(pred_base)

                # --- stack base preds for meta-model ---
                meta_in = np.array([base_preds], dtype=float)
                meta_pred = model_obj["meta_model"].predict(meta_in)
                pred = float(meta_pred[0])

                week_forecast[target] = pred

            except Exception as e:
                logging.warning(f"Failed to forecast meta target '{target}' at week {week+1}: {e}")
                week_forecast[target] = float(df[target].iloc[-1])

        # ---- save weekly forecast ----
        df.loc[current_date] = week_forecast
        week_forecast["date"] = current_date
        all_forecasts.append(week_forecast)
        logging.debug(f"Week forecast saved: {week_forecast}")

    forecast_df = pd.DataFrame(all_forecasts).set_index("date")
    os.makedirs(MODEL_DIR, exist_ok=True)
    out_path = os.path.join(MODEL_DIR, "next_forecasts_all_targets.csv")
    forecast_df.to_csv(out_path)
    logging.info(f"Saved forecast CSV to {out_path}")

    for target, feats in missing_features_summary.items():
        if feats:
            logging.info(f"Target '{target}' had missing features reconstructed: {sorted(feats)}")

    logging.debug("=== Forecasting complete ===")
    return forecast_df
