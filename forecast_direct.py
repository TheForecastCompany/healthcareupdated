"""
Loads saved meta-ensemble models and performs forecasting with confidence intervals.

```
Args:
    model_dir (str): Directory where the models (model.pkl and features.pkl) are saved.
    csv_path (str): Path to the original CSV data file.
    forecast_weeks (int): Number of days to forecast (since the original data is daily).
    target_columns (list): A list of target column names to forecast.
    max_lag (int): Maximum lag to consider for feature generation.
    lookback (int): The number of recent data points to use for confidence interval calculation.
    confidence_level (float): The confidence level for the intervals (e.g., 0.95 for 95%).

Returns:
    A tuple containing three DataFrames:
    - forecast_df (pd.DataFrame): The forecasted values.
    - lower_bound_df (pd.DataFrame): The lower bounds of the confidence intervals.
    - upper_bound_df (pd.DataFrame): The upper bounds of the confidence intervals.
"""
import os
import logging
import pandas as pd
import pickle
import numpy as np
from sklearn.impute import SimpleImputer
from typing import Dict

# Define helper functions to be used inside this function
def infer_model_features(model, all_features):
    """
    Best-effort extraction of the feature *names* a model was trained on.
    Falls back to narrowing by count if names are unavailable.
    """
    if hasattr(model, "exog_names"):
        exog_names = getattr(model, "exog_names", [])
        if exog_names:
            return list(exog_names)
    
    names = getattr(model, "feature_names_in_", None)
    if names is not None:
        return list(names)

    for attr in ("_Booster", "booster_", "lgbm_model_", "regressor_"):
        sub = getattr(model, attr, None)
        if sub is not None:
            sub_names = getattr(sub, "feature_names_in_", None)
            if sub_names is not None:
                return list(sub_names)

    n = getattr(model, "n_features_in_", None)
    if isinstance(n, (int, np.integer)) and n > 0:
        return list(all_features)[: int(n)]

    return list(all_features)

def build_feature_value(col: str, df: pd.DataFrame, date: pd.Timestamp):
    """Return a safe value for a feature column on the next timestamp."""
    if col in df.columns:
        return df[col].iloc[-1]
    if col == "exog_week":
        return date.isocalendar().week
    if col == "exog_month":
        return date.month
    if col == "exog_quarter":
        return (date.month - 1) // 3 + 1
    if col == "exog_year":
        return date.year
    if col == "exog_dow":
        return date.dayofweek
    if col == "exog_is_weekend":
        return 1 if date.dayofweek >= 5 else 0
    if col == "is_holiday":
        return 0
    return np.nan
    
def update_features_consistent(df_current, df_forecast, target_cols, max_lag):
    """Dynamically updates features for each step of the forecast."""
    current_date = df_current.index[-1]
    
    # Lag features
    for lag in range(1, max_lag + 1):
        for target in target_cols:
            lag_col = f"{target}_lag{lag}"
            if len(df_current) >= lag:
                df_forecast[lag_col] = df_current[target].iloc[-lag]
            else:
                df_forecast[lag_col] = np.nan
    
    # Calendar features
    forecast_date = df_forecast.index[0]
    df_forecast["exog_year"] = forecast_date.year
    df_forecast["exog_month"] = forecast_date.month
    df_forecast["exog_week"] = forecast_date.isocalendar().week
    df_forecast["exog_quarter"] = (forecast_date.month - 1) // 3 + 1
    df_forecast["exog_dow"] = forecast_date.dayofweek
    df_forecast["exog_is_weekend"] = 1 if forecast_date.dayofweek >= 5 else 0
    df_forecast["is_holiday"] = 0
    
    # Remove extra columns
    df_forecast = df_forecast.loc[:, ~df_forecast.columns.duplicated()]

    return df_forecast
    
def forecast_with_confidence_intervals(
    base_df: pd.DataFrame,
    model_store: Dict,
    features_store: Dict,
    X_next: pd.DataFrame,
    FORECAST_WEEKS: int,
    TARGET_COLUMNS: list,
    max_lag: int,
    LOOKBACK: int,
    confidence_level: float = 0.95
):
    forecasts = pd.DataFrame(index=pd.date_range(start=X_next.index[0], periods=FORECAST_WEEKS, freq='D'))
    lower_bounds = pd.DataFrame(index=forecasts.index)
    upper_bounds = pd.DataFrame(index=forecasts.index)

    # Iterate through each forecast period
    temp_df = base_df.copy()
    for i in range(FORECAST_WEEKS):
        current_date = temp_df.index[-1]
        next_date = current_date + pd.Timedelta(days=1)
        X_step = pd.DataFrame(index=[next_date])

        for target in TARGET_COLUMNS:
            if target not in model_store:
                continue

            model = model_store[target]
            features = features_store[target]

            # Update features for the next step using the growing temp_df
            X_step = update_features_consistent(temp_df, X_step, TARGET_COLUMNS, max_lag)
            X_step = X_step[features]

            # Handle meta-ensembles vs. single models
            if isinstance(model, dict) and "meta_model" in model:
                meta_model = model["meta_model"]
                base_models = model["base_models"]
                base_features = model["base_features"]
                
                base_preds = pd.DataFrame(index=X_step.index)
                for base_name, base_mod in base_models.items():
                    base_feat_list = base_features.get(base_name, features)
                    if base_mod and not X_step[base_feat_list].empty:
                        base_preds[base_name] = base_mod.predict(X_step[base_feat_list])
                    else:
                        base_preds[base_name] = np.nan
                
                # Predict using the meta-model on the base predictions
                y_pred = meta_model.predict(base_preds[meta_model.feature_names_in_])

            else:
                # Single model prediction
                y_pred = model.predict(X_step[features])
            
            # Append to forecasts
            forecasts.loc[next_date, target] = y_pred[0]
            
            # --- Confidence Interval Calculation ---
            recent_data = temp_df[target].iloc[-LOOKBACK:].values
            
            if isinstance(model, dict) and "meta_model" in model:
                # For meta-ensembles, we need predictions on recent data to calculate residuals
                meta_model = model["meta_model"]
                base_models = model["base_models"]
                base_features = model["base_features"]
                
                recent_X = pd.DataFrame(index=temp_df.index[-LOOKBACK:])
                recent_X = update_features_consistent(temp_df.iloc[:len(temp_df) - LOOKBACK], recent_X, TARGET_COLUMNS, max_lag)
                recent_X = recent_X[features]
                
                base_preds_recent = pd.DataFrame(index=recent_X.index)
                for base_name, base_mod in base_models.items():
                    base_feat_list = base_features.get(base_name, features)
                    base_preds_recent[base_name] = base_mod.predict(recent_X[base_feat_list])
                    
                recent_preds = meta_model.predict(base_preds_recent)

            else:
                # Single model, predict on recent data
                recent_X = pd.DataFrame(index=temp_df.index[-LOOKBACK:])
                recent_X = update_features_consistent(temp_df.iloc[:len(temp_df) - LOOKBACK], recent_X, TARGET_COLUMNS, max_lag)
                recent_X = recent_X[features]
                recent_preds = model.predict(recent_X[features])

            # Calculate residuals
            residuals = recent_data - recent_preds
            
            # Calculate standard deviation of residuals
            residual_std = np.std(residuals)
            
            # Calculate confidence interval width
            from scipy.stats import norm
            z_score = norm.ppf(1 - (1 - confidence_level) / 2)
            ci_width = z_score * residual_std

            lower = y_pred[0] - ci_width
            upper = y_pred[0] + ci_width

            lower_bounds.loc[next_date, target] = lower
            upper_bounds.loc[next_date, target] = upper
        
        # Append the newly forecasted values to the temporary dataframe for the next iteration
        forecast_row = forecasts.loc[[next_date]].copy()
        forecast_row.index.name = 'Date'
        temp_df = pd.concat([temp_df, forecast_row])

    return forecasts, lower_bounds, upper_bounds

logging.basicConfig(level=logging.INFO)
logging.info("Starting forecast pipeline from saved models...")

# Load data
try:
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    df = df[(df['Month'] != 'Totals') & (df['Date'] != 'Totals')].copy()
    df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
    df = df.dropna(subset=['Date']).copy()
    df = df.set_index('Date')
    if df.index.duplicated().any():
        df = df[~df.index.duplicated(keep='first')]
    df = df.sort_index()
    
    numeric_columns = ['Total Encounters', 'Total Discharges', 'Total Admissions', 
                      'Total Inpatient Admissions', 'Total OBV', 'Total LBBS', 
                      'Total Other Dispos', 'Med Boarding Minutes', 'Total ED Boarders']
    for col in numeric_columns:
        if col in df.columns:
            df[col] = df[col].astype(str).str.replace(',', '').str.replace('"', '')
            df[col] = pd.to_numeric(df[col], errors='coerce')
    
    df = df.sort_index()

    if df.isna().any().any() or np.isinf(df.select_dtypes(include=[np.number])).any().any():
        imputer = SimpleImputer(strategy="mean")
        df = pd.DataFrame(imputer.fit_transform(df), columns=df.columns, index=df.index)

    df = df.drop(columns=["exog_dow", "exog_is_weekend"], errors="ignore")
    
    if df.empty:
        raise ValueError("Loaded DataFrame is empty after preprocessing.")
    logging.info(f"Data loaded and preprocessed. Shape: {df.shape}")

except Exception as e:
    logging.error(f"Failed to load or preprocess data: {e}")
    exit(1)

# Load models and feature lists
model_path = os.path.join(model_dir, "model.pkl")
features_path = os.path.join(model_dir, "features.pkl")

if not os.path.exists(model_path) or not os.path.exists(features_path):
    logging.error(f"Could not find model or feature files in {model_dir}")
    return None, None, None

try:
    with open(model_path, "rb") as f:
        model_store = pickle.load(f)
    
    with open(features_path, "rb") as f:
        features_store = pickle.load(f)

    logging.info(f"Successfully loaded models for targets: {list(model_store.keys())}")
    logging.info(f"Successfully loaded features for targets: {list(features_store.keys())}")
except Exception as e:
    logging.error(f"Failed to load models or features: {e}")
    return None, None, None

# Prepare for forecasting
next_date = df.index[-1] + pd.Timedelta(days=1)
X_next = pd.DataFrame(index=[next_date])

# Run the forecast
try:
    forecast_df, lower_bound_df, upper_bound_df = forecast_with_confidence_intervals(
        base_df=df,
        model_store=model_store,
        features_store=features_store,
        X_next=X_next,
        FORECAST_WEEKS=forecast_weeks,
        TARGET_COLUMNS=target_columns,
        max_lag=max_lag,
        LOOKBACK=lookback,
        confidence_level=confidence_level
    )
    
    logging.info(f"Forecast completed for {len(forecast_df)} days.")
    logging.info(f"Forecast results:\n{forecast_df}")
    
    return forecast_df, lower_bound_df, upper_bound_df
    
except Exception as e:
    logging.error(f"Forecasting failed: {e}")
    import traceback
    logging.error(f"Traceback: {traceback.format_exc()}")
    return None, None, None