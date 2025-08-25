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
    Multi-target forecasting compatible with models saved via save_model and build_best_models.
    Handles single, hybrid, and meta-ensemble models with robust feature alignment.
    """
    logging.debug("=== Starting forecast_with_saved_models ===")
    df = base_df.copy()
    all_forecasts = []
    missing_features_summary = defaultdict(set)

    # ---- metrics helper ----
    def evaluate_model(y_true, y_pred) -> dict:
        from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)
        mask = np.isfinite(y_true) & np.isfinite(y_pred)
        if mask.sum() == 0:
            return {"r2": np.nan, "mae": np.nan, "rmse": np.nan, "corr": np.nan, "mape": np.nan}
        y_true, y_pred = y_true[mask], y_pred[mask]
        out = {}
        try: out["r2"] = r2_score(y_true, y_pred) if np.std(y_true) > 1e-8 else np.nan
        except: out["r2"] = np.nan
        try: out["mae"] = mean_absolute_error(y_true, y_pred)
        except: out["mae"] = np.nan
        try: out["rmse"] = np.sqrt(mean_squared_error(y_true, y_pred))
        except: out["rmse"] = np.nan
        try: out["corr"] = np.corrcoef(y_true, y_pred)[0, 1] if np.std(y_pred) > 1e-8 else np.nan
        except: out["corr"] = np.nan
        try:
            nz = np.abs(y_true) > 1e-8
            out["mape"] = np.mean(np.abs((y_true[nz] - y_pred[nz]) / y_true[nz])) * 100 if np.any(nz) else np.nan
        except: out["mape"] = np.nan
        return out

    # ---- main forecast loop ----
    for week in range(FORECAST_WEEKS):
        logging.debug(f"\n=== Forecasting week {week+1}/{FORECAST_WEEKS} ===")
        week_forecast = {}

        # ---- create features ----
        X_next, *_ = create_features_combined(df, df.iloc[[-1]], targets=TARGET_COLUMNS)
        current_date = df.index[-1] + pd.Timedelta(weeks=1)

        # ---- load models ----
        model_store = {}
        single_targets, meta_targets = [], []

        for target in TARGET_COLUMNS:
            try:
                model_name, model_obj, features = load_model(target)
                if not features:
                    if hasattr(model_obj, "feature_names_in_"):
                        features = list(model_obj.feature_names_in_)
                    elif hasattr(model_obj, "features"):
                        features = list(model_obj.features)
                    else:
                        features = []

                model_store[target] = (model_name, model_obj, features)

                # meta-ensemble detection
                if isinstance(model_obj, dict) and "meta_model" in model_obj and "base_models" in model_obj:
                    meta_targets.append(target)
                else:
                    single_targets.append(target)
            except FileNotFoundError:
                logging.error(f"Model file not found for '{target}', using last known value.")
                week_forecast[target] = float(df[target].iloc[-1])

        # -------- single/hybrid models --------
        for target in single_targets:
            try:
                model_name, model_obj, features = model_store[target]
                X_target_df = X_next.copy()

                # Ensure all required features exist + order
                for f in features:
                    if f not in X_target_df.columns:
                        missing_features_summary[target].add(f)
                        X_target_df[f] = 0.0
                X_input = X_target_df.reindex(columns=features, fill_value=0.0).iloc[-1:].copy()

                # Convert datetimes/objects to numeric
                for col in X_input.columns:
                    if np.issubdtype(X_input[col].dtype, np.datetime64):
                        X_input[col] = X_input[col].view(np.int64)
                    elif X_input[col].dtype == "O":
                        X_input[col] = pd.to_numeric(X_input[col], errors="coerce").fillna(0.0)

                pred = predict(model_name, model_obj, X_input.to_numpy(), expected_features=features)

                # Flatten to scalar
                if isinstance(pred, dict):
                    pred = np.mean([float(np.array(v).flatten()[-1]) for v in pred.values()])
                elif isinstance(pred, (list, pd.Series, np.ndarray)):
                    arr = np.array(pred).flatten()
                    pred = float(arr[-1]) if arr.size > 0 else float(df[target].iloc[-1])
                else:
                    pred = float(pred)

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

                base_preds = []
                for base_name, base_model in model_obj["base_models"].items():
                    base_features = model_obj["base_features"].get(base_name, [])

                    for f in base_features:
                        if f not in X_target_df.columns:
                            missing_features_summary[target].add(f)
                            X_target_df[f] = 0.0
                    X_base = X_target_df.reindex(columns=base_features, fill_value=0.0).iloc[-1:].copy()

                    for col in X_base.columns:
                        if np.issubdtype(X_base[col].dtype, np.datetime64):
                            X_base[col] = X_base[col].view(np.int64)
                        elif X_base[col].dtype == "O":
                            X_base[col] = pd.to_numeric(X_base[col], errors="coerce").fillna(0.0)

                    try:
                        pred_base = predict(base_name, base_model, X_base.to_numpy(), expected_features=base_features)
                        pred_base = float(np.array(pred_base).flatten()[-1]) if np.ndim(pred_base) else float(pred_base)
                    except Exception as e:
                        logging.warning(f"Base model '{base_name}' failed for '{target}': {e}")
                        pred_base = float(df[target].iloc[-1])  # fallback to last known value
                    base_preds.append(pred_base)

                # --- ensure at least one prediction exists ---
                if not base_preds:
                    logging.warning(f"No valid base model predictions for '{target}' at week {week+1}, using last value fallback")
                    base_preds = [float(df[target].iloc[-1])]

                meta_in = np.array([base_preds], dtype=float)
                try:
                    meta_pred = model_obj["meta_model"].predict(meta_in)
                    week_forecast[target] = float(np.array(meta_pred).flatten()[0])
                except Exception as e:
                    logging.warning(f"Meta-model predict failed for '{target}': {e}")
                    week_forecast[target] = float(df[target].iloc[-1])

            except Exception as e:
                logging.warning(f"Failed to forecast meta target '{target}' at week {week+1}: {e}")
                week_forecast[target] = float(df[target].iloc[-1])


                # ---- save weekly forecast ----
                df.loc[current_date] = week_forecast
                week_forecast["date"] = current_date
                all_forecasts.append(week_forecast)

            # ---- final forecast DataFrame ----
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

