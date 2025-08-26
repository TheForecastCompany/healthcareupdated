import os
import pandas as pd
import numpy as np
import logging
from collections import defaultdict
from ..utils.save_load import load_model, predict
from ..utils.data_prep import create_features_combined
from ..config import TARGET_COLUMNS, FORECAST_WEEKS, MODEL_DIR


logging.basicConfig(
    level=logging.DEBUG,  # 👈 must be DEBUG
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),  # to console
        logging.FileHandler("forecast_debug.log", mode="w")  # optional, to file
    ]
)

def ensure_all_targets_present(week_forecast: dict) -> dict:
    """Ensure all targets are present in the forecast dict, filling with np.nan if missing."""
    for target in TARGET_COLUMNS:
        if target not in week_forecast:
            week_forecast[target] = np.nan
    return week_forecast

def update_lag_features(df: pd.DataFrame, targets, lags=[1, 7, 14]):
    """
    After appending a predicted row, update lagged features for iterative forecasting.
    """
    for target in targets:
        for lag in lags:
            col_name = f"{target}_lag_{lag}"
            df[col_name] = df[target].shift(lag)
    return df

def forecast_with_saved_models(base_df: pd.DataFrame) -> pd.DataFrame:
    """
    Multi-target forecasting compatible with models saved via save_model and build_best_models.
    Handles single, hybrid, and meta-ensemble models with robust feature alignment.
    """
    logging.debug("=== Starting forecast_with_saved_models ===")
    df = base_df.copy()
    all_forecasts = []
    single_targets = []
    meta_targets = []
    model_store = {}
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
    try:
        for week in range(FORECAST_WEEKS):
            logging.debug(f"\n=== Forecasting week {week+1}/{FORECAST_WEEKS} ===")
        week_forecast = {}

        # ---- create features for the next week iteratively ----
        if week == 0:
            last_known = df.iloc[[-1]].copy()  # first iteration: use real last row
        else:
            next_index = df.index[-1] + pd.Timedelta(weeks=1)
            # Ensure all TARGET_COLUMNS are present in week_forecast
            week_forecast_complete = {col: week_forecast.get(col, df[col].iloc[-1]) for col in TARGET_COLUMNS}
            last_known = pd.DataFrame([week_forecast_complete], index=[next_index])
            # Append to df so next iteration uses updated history
            df = pd.concat([df, last_known])

        X_next, *_ = create_features_combined(df, last_known, targets=TARGET_COLUMNS)
        current_date = df.index[-1] + pd.Timedelta(weeks=1)


        # ---- Imputer all-NaN warning: check for all-NaN columns ----
        nan_cols = X_next.columns[X_next.isna().all()].tolist()
        if nan_cols:
            logging.warning(f"All-NaN features in X_next: {nan_cols}")
            # Instead of dropping them, fill with 0.0
            for c in nan_cols:
                X_next[c] = 0.0

        # ---- enforce expected features for each model later ----


        # ---- load models ----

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

                # 🔥 ensure all features exist + no all-NaN
                for f in features:
                    if f not in X_next.columns:
                        X_next[f] = 0.0
                    elif X_next[f].isna().all():
                        X_next[f] = 0.0

                # 🔥 reorder to match training
                X_target_df = X_next[features]

                # --- DEBUG: log feature alignment for this target ---
                logging.debug(
                    f"[{target}] Feature alignment | expected={len(features)} | "
                    f"actual={X_target_df.shape[1]}"
                )
                logging.debug(f"[{target}] Expected features: {features}")
                logging.debug(f"[{target}] X_target_df columns: {list(X_target_df.columns)}")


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
                        # Use mean from df if available, else 0.0
                        X_target_df[f] = df[f].mean() if f in df.columns else 0.0
                # Use mean for NaNs in reindex
                fill_means = {f: (df[f].mean() if f in df.columns else 0.0) for f in features}
                X_input = X_target_df.reindex(columns=features).iloc[-1:].copy()
                for f in features:
                    if X_input[f].isna().any():
                        X_input[f].fillna(fill_means[f], inplace=True)

                # Convert datetimes/objects to numeric
                for col in X_input.columns:
                    if np.issubdtype(X_input[col].dtype, np.datetime64):
                        X_input[col] = X_input[col].view(np.int64)
                    elif X_input[col].dtype == "O":
                        X_input[col] = pd.to_numeric(X_input[col], errors="coerce").fillna(0.0)

                logging.debug(f"[{target}] X_input shape: {X_input.shape}, columns: {list(X_input.columns)}")
                logging.debug(f"[{target}] X_input values: {X_input.values}")

                pred = predict(model_name, model_obj, X_input.to_numpy(), expected_features=features)

                logging.debug(f"[{target}] Prediction raw output: {pred} (type: {type(pred)})")

                # Flatten to scalar
                if isinstance(pred, dict):
                    preds = [float(np.array(v).flatten()[-1]) for v in pred.values() if np.array(v).size > 0]
                    if preds:
                        pred = np.mean(preds)
                    else:
                        logging.warning(f"Empty dict prediction for '{target}' at week {week+1}, using last known value.")
                        pred = float(df[target].iloc[-1])
                elif isinstance(pred, (list, pd.Series, np.ndarray)):
                    arr = np.array(pred).flatten()
                    if arr.size > 0:
                        pred = float(arr[-1])
                    else:
                        logging.warning(f"Empty prediction for '{target}' at week {week+1}, using last known value.")
                        pred = float(df[target].iloc[-1])
                else:
                    pred = float(pred)

                logging.debug(f"[{target}] Final prediction used: {pred}")

                week_forecast[target] = pred
                metrics = evaluate_model([df[target].iloc[-1]], [pred])
                logging.info(f"Week {week+1} | Target '{target}' | Metrics: {metrics}")
            except Exception as e:
                logging.warning(f"Failed to forecast '{target}' at week {week+1}: {e}")
                week_forecast[target] = float(df[target].iloc[-1])

        # -------- meta-ensemble models --------
        for target in meta_targets:
            meta_ensemble_debug = {}
            try:
                model_name, model_obj, features = model_store[target]
                X_target_df = X_next.copy()

                base_preds = []

                # --- Base model predictions ---
                for base_name, base_model in model_obj.get("base_models", {}).items():
                    base_features = model_obj.get("base_features", {}).get(base_name, [])
                    meta_ensemble_debug[base_name] = {
                        "base_features": base_features,
                        "X_target_df_columns": list(X_target_df.columns)
                    }

                    # --- Ensure all required features exist ---
                    X_base = X_target_df.copy()
                    for f in base_features:
                        if f not in X_base.columns:
                            X_base[f] = df[f].iloc[-1] if f in df.columns else 0.0
                        elif X_base[f].isna().all():
                            X_base[f] = df[f].iloc[-1] if f in df.columns else 0.0

                    # --- Reorder and take last row ---
                    X_base = X_base.reindex(columns=base_features).iloc[-1:].copy()

                    # --- Fill remaining NaNs ---
                    for f in base_features:
                        if X_base[f].isna().any():
                            X_base[f].fillna(df[f].iloc[-1] if f in df.columns else 0.0, inplace=True)

                    # --- Convert objects/datetimes to numeric ---
                    for col in X_base.columns:
                        if np.issubdtype(X_base[col].dtype, np.datetime64):
                            X_base[col] = X_base[col].view(np.int64)
                        elif X_base[col].dtype == "O":
                            X_base[col] = pd.to_numeric(X_base[col], errors="coerce").fillna(0.0)

                    # --- Predict base model ---
                    try:
                        pred_base = predict(base_name, base_model, X_base.to_numpy(), expected_features=base_features)
                        arr = np.array(pred_base).flatten()
                        if arr.size > 0:
                            pred_base = float(arr[-1])
                        else:
                            pred_base = float(df[target].iloc[-1])
                    except Exception as e:
                        logging.warning(f"[{target}][{base_name}] base prediction failed: {e}")
                        pred_base = float(df[target].iloc[-1])

                    # 🔥 DEBUG LOG FOR EACH BASE MODEL
                    logging.debug(
                        f"[{target}][{base_name}] base prediction = {pred_base}, "
                        f"features used = {list(X_base.columns)}, "
                        f"X_base.values = {X_base.values.tolist()}"
                    )

                    base_preds.append(pred_base)


                # --- Ensure at least one valid base prediction ---
                if not base_preds:
                    logging.warning(f"[{target}] base_preds empty, filling with last known value")
                    base_preds = [float(df[target].iloc[-1])]

                # --- Prepare meta input ---
                logging.debug(f"[{target}] base_preds collected = {base_preds}")
                logging.debug(f"[{target}] meta_in shape = {meta_in.shape}, values = {meta_in.tolist()}")

                meta_in = np.array([base_preds], dtype=float)
                meta_ensemble_debug["base_preds"] = base_preds
                meta_ensemble_debug["meta_in"] = meta_in.tolist()

                # --- Meta-model prediction ---
                try:
                    if meta_in.shape[1] == 0:
                        logging.warning(f"[{target}] meta_in has zero columns, using last known value")
                        meta_pred = pd.Series([float(df[target].iloc[-1])]*len(X_base), index=X_base.index)
                    else:
                        meta_pred_values = model_obj["meta_model"].predict(meta_in)
                        logging.debug(f"[{target}] meta_model raw output = {meta_pred_values}")
                        meta_pred_values = np.nan_to_num(meta_pred_values, nan=float(df[target].iloc[-1]))
                        meta_pred = pd.Series(meta_pred_values, index=X_base.index)

                    # Scalar for single-row forecast
                    if len(meta_pred) == 1:
                        week_forecast[target] = float(meta_pred.iloc[0])
                    else:
                        week_forecast[target] = float(meta_pred.iloc[-1])

                except Exception as e:
                    logging.error(f"[{target}] Meta-model prediction failed: {e}", exc_info=True)
                    week_forecast[target] = float(df[target].iloc[-1])

                # --- Debug logging ---
                meta_ensemble_debug["meta_pred"] = week_forecast[target]
                logging.debug(f"[{target}] Meta-ensemble output for week {week+1}: {week_forecast[target]}")

            except Exception as e:
                logging.error(f"[{target}] Failed to forecast meta target at week {week+1}: {e}", exc_info=True)
                week_forecast[target] = float(df[target].iloc[-1])

            finally:
                import json
                dump_str = json.dumps(meta_ensemble_debug, indent=2, default=str)
                msg = f"[{target}] META-ENSEMBLE STRUCTURE DEBUG (week {week+1}):\n{dump_str}\n{'='*80}\n"
                logging.debug(msg)
                print(msg, flush=True)
                with open("meta_ensemble_debug.log", "a") as f:
                    f.write(msg + "\n")


        # ---- ensure all targets present and save weekly forecast ----
        week_forecast = ensure_all_targets_present(week_forecast)
        week_forecast["date"] = current_date

        # Force all columns to be present, even if missing in week_forecast
        week_forecast = {k: week_forecast.get(k, np.nan) for k in list(TARGET_COLUMNS) + ["date"]}

        all_forecasts.append(week_forecast)
        df.loc[current_date] = week_forecast
        df = update_lag_features(df, TARGET_COLUMNS)
        df.loc[current_date] = week_forecast

        # --- build final forecast dataframe ---
        forecast_df = pd.DataFrame(all_forecasts)
        forecast_df.set_index("date", inplace=True)

    
    except Exception as e:
        # log the original exception with traceback
        logging.error("Multi-target forecast failed: %s", e, exc_info=True)

        # --- ALWAYS DUMP META-ENSEMBLE DEBUG (even on failure) ---
        logging.info("==== META-ENSEMBLE DEBUG DUMP (ON ERROR) ====")
        # If meta_targets is empty, fall back to keys we did manage to load in model_store
        targets_to_debug = meta_targets if meta_targets else list(model_store.keys())
        for target in targets_to_debug:
            try:
                model_name, model_obj, features = model_store.get(target, (None, None, []))
                logging.info(f"[{target}] model_name: {model_name}")
                logging.info(f"[{target}] features: {features}")
                logging.info(
                    f"[{target}] model_obj keys: "
                    f"{list(model_obj.keys()) if isinstance(model_obj, dict) else type(model_obj)}"
                )
                if isinstance(model_obj, dict):
                    logging.info(f"[{target}] base_models: {list(model_obj.get('base_models', {}).keys())}")
                    logging.info(f"[{target}] base_features: {model_obj.get('base_features', {})}")
                    logging.info(f"[{target}] meta_model: {type(model_obj.get('meta_model', None))}")
                    for base_name, base_model in model_obj.get("base_models", {}).items():
                        logging.info(f"[{target}][{base_name}] base_model type: {type(base_model)}")
            except Exception as e2:
                logging.error(f"Failed meta-ensemble debug for {target}: {e2}", exc_info=True)

        # Also print to stdout (helps when logs are noisy) and persist a small JSON for offline inspection
        try:
            import json
            # Build a lightweight dump
            dump = {}
            for target in targets_to_debug:
                try:
                    m = model_store.get(target, (None, None, []))
                    dump[target] = {
                        "model_name": m[0],
                        "features": m[2] if len(m) > 2 else None,
                    }
                except Exception:
                    dump[target] = {"error": "failed to read model_store entry"}
            out_json = "meta_ensemble_debug_on_error.json"
            with open(out_json, "w") as fh:
                json.dump(dump, fh, indent=2, default=str)
            print(f"==== META-ENSEMBLE DEBUG DUMP (ON ERROR) written to {out_json} ====", flush=True)
        except Exception as e3:
            logging.error("Failed to write meta-ensemble debug file: %s", e3, exc_info=True)

        # re-raise so caller still sees the original failure
        raise

    # --- DataFrame shape debug ---
    logging.info(f"Final forecast_df shape: {forecast_df.shape}, columns: {list(forecast_df.columns)}")
    for i, row in enumerate(all_forecasts[:3]):
        logging.info(f"Sample forecast row {i}: {row}")

    return forecast_df