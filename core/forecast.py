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
    Generate multi-target forecasts using saved models for FORECAST_WEEKS,
    with automatic reconstruction of missing calendar/lag features.
    Computes metrics safely for each forecast step.
    Saves the result to MODEL_DIR.
    """
    def evaluate_model(y_true, y_pred) -> dict:
        """Safe regression metrics, handles dict/array/Series predictions."""
        from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

        # Flatten dict predictions
        if isinstance(y_pred, dict):
            try:
                pred_values = [v.flatten()[0] if hasattr(v, "flatten") else v for v in y_pred.values()]
                y_pred = float(np.mean(pred_values))
            except Exception:
                y_pred = np.nan

        # Convert to arrays
        y_true = np.array(y_true) if isinstance(y_true, (pd.Series, list)) else y_true
        y_pred = np.array(y_pred) if isinstance(y_pred, (pd.Series, list)) else y_pred

        # Broadcast scalar predictions
        if np.isscalar(y_pred):
            y_pred = np.full_like(y_true, fill_value=y_pred, dtype=float)

        # Mask NaNs/Infs
        mask = np.isfinite(y_true) & np.isfinite(y_pred)
        if not np.any(mask):
            return {"r2": np.nan, "mae": np.nan, "rmse": np.nan, "corr": np.nan, "mape": np.nan}

        y_true_clean = y_true[mask]
        y_pred_clean = y_pred[mask]

        # Impute remaining NaNs/Infs
        y_true = np.where(np.isfinite(y_true), y_true, float(np.mean(y_true_clean)))
        y_pred = np.where(np.isfinite(y_pred), y_pred, float(np.mean(y_pred_clean)))

        metrics = {}
        try: metrics["r2"] = r2_score(y_true, y_pred) if np.std(y_true) > 1e-8 and np.std(y_pred) > 1e-8 else np.nan
        except: metrics["r2"] = np.nan
        try: metrics["mae"] = mean_absolute_error(y_true, y_pred)
        except: metrics["mae"] = np.nan
        try: metrics["rmse"] = np.sqrt(mean_squared_error(y_true, y_pred))
        except: metrics["rmse"] = np.nan
        try: metrics["corr"] = np.corrcoef(y_true, y_pred)[0,1] if np.std(y_true) > 1e-8 and np.std(y_pred) > 1e-8 else np.nan
        except: metrics["corr"] = np.nan
        try:
            nonzero_mask = np.abs(y_true) > 1e-8
            metrics["mape"] = np.mean(np.abs((y_true[nonzero_mask] - y_pred[nonzero_mask])/y_true[nonzero_mask]))*100 if np.any(nonzero_mask) else np.nan
        except: metrics["mape"] = np.nan

        return metrics

    all_forecasts = []
    df = base_df.copy()
    missing_features_summary = defaultdict(set)

    for week in range(FORECAST_WEEKS):
        week_forecast = {}

        # Generate features for the next week
        X_next, _, _, _, feature_names = create_features_combined(
            df, df.iloc[[-1]], targets=TARGET_COLUMNS
        )

        for target in TARGET_COLUMNS:
            try:
                model_name, model_obj, features = load_model(target)

                # -----------------------------
                # Align features & auto-generate missing
                # -----------------------------
                X_target_df = X_next.copy()
                
                # Reconstruct missing features if possible
                for f in features:
                    if f not in X_target_df.columns:
                        missing_features_summary[target].add(f)

                        # Reconstruct lags: 'exog_<target>_lagN'
                        if f.startswith(f"exog_{target}_lag"):
                            lag_n = int(f.split("lag")[-1])
                            X_target_df[f] = df[target].shift(lag_n).iloc[-1]
                        
                        # Reconstruct rolling: 'rollmean' or 'rollstd'
                        elif f.startswith(f"exog_{target}_roll"):
                            window = int(f.split("_")[-1])
                            if "mean" in f:
                                X_target_df[f] = df[target].shift(1).rolling(window).mean().iloc[-1]
                            else:
                                X_target_df[f] = df[target].shift(1).rolling(window).std().iloc[-1]
                        
                        # Reconstruct diff or pct change
                        elif f.startswith(f"exog_{target}_diff"):
                            X_target_df[f] = df[target].diff(1).iloc[-1]
                        elif f.startswith(f"exog_{target}_pct"):
                            X_target_df[f] = df[target].pct_change(1).iloc[-1]
                        
                        # Reconstruct calendar/holiday features
                        elif f.startswith("exog_") or f == "is_holiday":
                            cal_features = _calendar_features(pd.DatetimeIndex([df.index[-1] + pd.Timedelta(weeks=1)]))
                            cal_features = add_holiday_feature(cal_features)
                            X_target_df[f] = cal_features[f].iloc[-1]
                        
                        # Fallback: zero
                        else:
                            X_target_df[f] = 0

                # Subset to exactly the features model expects
                X_target_df = X_target_df[features]

                # Prepare input for predict
                X_input = X_target_df.iloc[-1:].to_numpy()

                # -----------------------------
                # Make prediction
                # -----------------------------
                pred = predict(model_name, model_obj, X_input, expected_features=features)

                # Hybrid/dict handling
                if isinstance(pred, dict):
                    pred = float(np.mean([v.flatten()[0] if hasattr(v, "flatten") else v 
                                          for v in pred.values()]))

                elif isinstance(pred, (list, pd.Series, np.ndarray)):
                    pred = float(np.array(pred).flatten()[0])

                week_forecast[target] = pred

                # -----------------------------
                # Compute metrics for this step
                # -----------------------------
                metrics = evaluate_model([df[target].iloc[-1]], [pred])
                logging.info(f"Week {week+1} | Target '{target}' | Metrics: {metrics}")

            except Exception as e:
                logging.warning(f"Failed to forecast for {target} at week {week+1}: {e}")
                week_forecast[target] = None

        # Append forecast to df for next iteration
        new_index = df.index[-1] + pd.Timedelta(weeks=1)
        df.loc[new_index] = week_forecast

        # Store the week's forecast
        week_forecast['date'] = new_index
        all_forecasts.append(week_forecast)

    forecast_df = pd.DataFrame(all_forecasts).set_index('date')

    # Save CSV
    os.makedirs(MODEL_DIR, exist_ok=True)
    out_path = os.path.join(MODEL_DIR, "next_forecasts_all_targets.csv")
    forecast_df.to_csv(out_path)
    logging.info(f"Saved forecast CSV to {out_path}")

    # Log missing features summary
    for target, feats in missing_features_summary.items():
        if feats:
            logging.info(f"Target '{target}' had missing features reconstructed: {sorted(feats)}")

    return forecast_df