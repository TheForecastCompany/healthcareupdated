import os
import pandas as pd
import numpy as np
import pandas as pd
import logging
import os
from collections import defaultdict
from ..utils.save_load import load_model, predict
from ..utils.data_prep import create_features_combined
from ..config import TARGET_COLUMNS, FORECAST_WEEKS, MODEL_DIR
from ..utils.data_prep import add_holiday_feature, _calendar_features

def forecast_with_saved_models(base_df: pd.DataFrame) -> pd.DataFrame:
    """
    Multi-target forecasting with support for single, hybrid, and meta-ensemble models.
    Uses load_model(target) -> (model_name, model_obj, features).
    For meta-ensembles saved as a dict {'base_models': {...}, 'meta_model': ...},
    we compute base-model predictions first, then feed them to the meta-model.
    Feature reconstruction (lag/rolling/diff/pct/calendar) is done from history.
    """
    import os
    import numpy as np
    import pandas as pd
    import logging
    from collections import defaultdict
    from pandas.tseries.holiday import USFederalHolidayCalendar

    # ---- metrics helper ----
    def evaluate_model(y_true, y_pred) -> dict:
        from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
        y_true = np.array(y_true) if isinstance(y_true, (pd.Series, list)) else y_true
        y_pred = np.array(y_pred) if isinstance(y_pred, (pd.Series, list)) else y_pred
        if np.isscalar(y_pred):
            y_pred = np.full_like(y_true, fill_value=y_pred, dtype=float)
        mask = np.isfinite(y_true) & np.isfinite(y_pred)
        if not np.any(mask):
            return {"r2": np.nan, "mae": np.nan, "rmse": np.nan, "corr": np.nan, "mape": np.nan}
        y_true_clean, y_pred_clean = y_true[mask], y_pred[mask]
        y_true = np.where(np.isfinite(y_true), y_true, float(np.mean(y_true_clean)))
        y_pred = np.where(np.isfinite(y_pred), y_pred, float(np.mean(y_pred_clean)))
        out = {}
        try: out["r2"] = r2_score(y_true, y_pred) if np.std(y_true) > 1e-8 and np.std(y_pred) > 1e-8 else np.nan
        except: out["r2"] = np.nan
        try: out["mae"] = mean_absolute_error(y_true, y_pred)
        except: out["mae"] = np.nan
        try: out["rmse"] = np.sqrt(mean_squared_error(y_true, y_pred))
        except: out["rmse"] = np.nan
        try: out["corr"] = np.corrcoef(y_true, y_pred)[0, 1] if np.std(y_true) > 1e-8 and np.std(y_pred) > 1e-8 else np.nan
        except: out["corr"] = np.nan
        try:
            nz = np.abs(y_true) > 1e-8
            out["mape"] = np.mean(np.abs((y_true[nz] - y_pred[nz]) / y_true[nz])) * 100 if np.any(nz) else np.nan
        except: out["mape"] = np.nan
        return out

    # ---- helpers for feature reconstruction ----
    holiday_cal = USFederalHolidayCalendar()
    last_forecast_date = base_df.index[-1] + pd.Timedelta(weeks=FORECAST_WEEKS)
    holidays = holiday_cal.holidays(start=base_df.index.min(), end=last_forecast_date)

    def _source_series_for_feature(f: str, default_target: str) -> pd.Series:
        if f.startswith("exog_"):
            parts = f.split("_")
            if len(parts) >= 2:
                col = parts[1]
                if col in df.columns:
                    return df[col]
                if col in TARGET_COLUMNS:
                    return df[col]
        return df[default_target]

    def reconstruct_feature(f: str, target: str, current_date: pd.Timestamp) -> float:
        s = _source_series_for_feature(f, target)

        if "lag" in f:
            try: n = int(f.split("lag")[-1])
            except: n = 1
            return s.shift(n).iloc[-1] if len(s) > n else 0.0
        if "rollmean" in f or "rollstd" in f:
            try: window = int(f.split("_")[-1])
            except: window = 4
            base = s.shift(1)
            return (base.rolling(window).mean().iloc[-1] if "mean" in f else
                    base.rolling(window).std().iloc[-1]) if len(base) >= window else 0.0
        if "diff" in f:
            return s.diff(1).iloc[-1] if len(s) > 1 else 0.0
        if "pct" in f:
            return s.pct_change(1).iloc[-1] if len(s) > 1 else 0.0
        if f == "exog_week":
            return (current_date.isocalendar().week - 1) % 52 + 1
        if f == "exog_month":
            return current_date.month
        if f == "is_holiday":
            return int(current_date.normalize() in holidays)
        return 0.0

    # ---- main loop ----
    all_forecasts = []
    df = base_df.copy()
    missing_features_summary = defaultdict(set)

    for week in range(FORECAST_WEEKS):
        week_forecast = {}
        X_next, _, _, _, _ = create_features_combined(df, df.iloc[[-1]], targets=TARGET_COLUMNS)
        current_date = df.index[-1] + pd.Timedelta(weeks=1)

        # Load models
        model_store = {}
        single_targets, meta_targets = [], []
        for target in TARGET_COLUMNS:
            try:
                model_name, model_obj, features = load_model(target)
                model_store[target] = (model_name, model_obj, features)
                is_meta = (
                    isinstance(model_obj, dict) and ("meta_model" in model_obj or "base_models" in model_obj)
                ) or ("meta-ensemble" in model_name.lower())
                (meta_targets if is_meta else single_targets).append(target)
            except FileNotFoundError:
                logging.error(f"Model file not found for {target}, skipping forecast.")
                week_forecast[target] = float(df[target].iloc[-1])

        # -------- single/hybrid --------
        for target in single_targets:
            try:
                model_name, model_obj, features = model_store[target]
                X_target_df = X_next.copy()
                for f in features:
                    if f not in X_target_df.columns:
                        missing_features_summary[target].add(f)
                        X_target_df[f] = reconstruct_feature(f, target, current_date)
                X_input = X_target_df[features].iloc[-1:]
                pred = predict(model_name, model_obj, X_input, expected_features=features)
                if isinstance(pred, dict):
                    pred = np.mean([(v.flatten()[0] if hasattr(v, "flatten") else float(v)) for v in pred.values()])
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
                logging.warning(f"Failed to forecast {target} at week {week+1}: {e}")
                week_forecast[target] = float(df[target].iloc[-1])

        # -------- meta-ensembles --------
        for target in meta_targets:
            try:
                model_name, model_obj, features = model_store[target]
                X_target_df = X_next.copy()
                for f in features:
                    if f not in X_target_df.columns:
                        missing_features_summary[target].add(f)
                        X_target_df[f] = reconstruct_feature(f, target, current_date)
                X_input = X_target_df[features].iloc[-1:]

                if isinstance(model_obj, dict) and "meta_model" in model_obj and "base_models" in model_obj:
                    base_preds = []
                    for base_name, base_model in model_obj["base_models"].items():
                        bp = predict(base_name, base_model, X_input, expected_features=features)
                        if isinstance(bp, (list, pd.Series, np.ndarray)):
                            arr = np.array(bp).flatten()
                            bp_val = float(arr[-1]) if arr.size > 0 else float(df[target].iloc[-1])
                        elif np.isscalar(bp):
                            bp_val = float(bp)
                        else:
                            bp_val = float(df[target].iloc[-1])
                        base_preds.append(bp_val)
                    meta_in = np.array([base_preds], dtype=float)
                    meta_pred = model_obj["meta_model"].predict(meta_in)
                    pred = float(meta_pred[0]) if hasattr(meta_pred, "__getitem__") else float(meta_pred)
                else:
                    logging.warning(f"[{target}] Meta-ensemble model not structured as expected, fallback used.")
                    pred = float(df[target].iloc[-1])

                week_forecast[target] = pred
                metrics = evaluate_model([df[target].iloc[-1]], [pred])
                logging.info(f"Week {week+1} | Meta Target '{target}' | Metrics: {metrics}")
            except Exception as e:
                logging.warning(f"Failed to forecast meta target {target} at week {week+1}: {e}")
                week_forecast[target] = float(df[target].iloc[-1])

        df.loc[current_date] = week_forecast
        week_forecast["date"] = current_date
        all_forecasts.append(week_forecast)

    forecast_df = pd.DataFrame(all_forecasts).set_index("date")
    os.makedirs(MODEL_DIR, exist_ok=True)
    out_path = os.path.join(MODEL_DIR, "next_forecasts_all_targets.csv")
    forecast_df.to_csv(out_path)
    logging.info(f"Saved forecast CSV to {out_path}")

    for target, feats in missing_features_summary.items():
        if feats:
            logging.info(f"Target '{target}' had missing features reconstructed: {sorted(feats)}")

    return forecast_df
