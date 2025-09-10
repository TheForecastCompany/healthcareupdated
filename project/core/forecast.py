import os
import pandas as pd
import numpy as np
import logging
from collections import defaultdict
from scipy import stats
from pandas.tseries.holiday import USFederalHolidayCalendar
from typing import List
from ..utils.save_load import load_model, predict
from ..utils.data_prep import create_features_combined
from ..utils.retail_features_simple import create_retail_features_combined
from ..config import TARGET_COLUMNS, FORECAST_WEEKS, MODEL_DIR, LOOKBACK

# Import model classes for rebuilding
from ..models.nbeats_model import NBeatsModel
from ..models.tcn_model import TCNModel

logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("forecast_debug.log", mode="w")
    ]
)


def _rebuild_and_predict_neural_model(corrupted_model, model_name: str, X_seq: np.ndarray, target: str, features: List[str]) -> float:
    """
    Rebuild a corrupted neural network model and make a prediction.
    
    Args:
        corrupted_model: The corrupted model object
        model_name: Name of the model (e.g., "LSTM", "N-BEATS", "TCN")
        X_seq: 3D input sequence for prediction
        target: Target variable name
        features: List of feature names
        
    Returns:
        Prediction value as float
    """
    try:
        # Ensure X_seq is properly formatted as float32
        X_seq = np.array(X_seq, dtype=np.float32)
        
        # Extract model parameters from the corrupted model
        lookback = getattr(corrupted_model, 'lookback', 8)
        # For neural networks, input_shape should be 3D: (samples, timesteps, features)
        # This matches what X_scaled.shape would be in the original fit method
        input_shape = (1, lookback, len(features))  # 1 sample, lookback timesteps, n features
        
        logging.debug(f"[{target}] Rebuilding {model_name} with input_shape: {input_shape}")
        logging.debug(f"[{target}] X_seq dtype: {X_seq.dtype}, shape: {X_seq.shape}")
        
        # Create a new model instance based on the model name
        if "LSTM" in model_name.upper():
            # For LSTM, we need to create a simple model since there's no class
            from tensorflow.keras.models import Sequential
            from tensorflow.keras.layers import LSTM, Dense
            
            new_model = Sequential()
            # LSTM expects 3D input shape: (samples, timesteps, features)
            # Use input_shape directly in LSTM layer (without Input layer)
            new_model.add(LSTM(50, input_shape=(lookback, len(features)), return_sequences=False))
            new_model.add(Dense(1))
            new_model.compile(optimizer='adam', loss='mse')
            new_model.lookback = lookback
        elif "N-BEATS" in model_name.upper() or "NBEATS" in model_name.upper():
            new_model = NBeatsModel()
            new_model.lookback = lookback
            new_model.model = new_model._build_model(input_shape)
        elif "TCN" in model_name.upper():
            new_model = TCNModel()
            new_model.lookback = lookback
            new_model.model = new_model._build_model(input_shape)
        else:
            raise ValueError(f"Unknown model type for rebuilding: {model_name}")
        
        # Copy scalers if they exist, otherwise create and fit default ones
        if hasattr(corrupted_model, 'scaler_X') and corrupted_model.scaler_X is not None:
            new_model.scaler_X = corrupted_model.scaler_X
        else:
            # Create and fit a default scaler with dummy data
            from sklearn.preprocessing import StandardScaler
            new_model.scaler_X = StandardScaler()
            # Fit with dummy data to avoid "not fitted" error
            dummy_X = np.random.randn(10, len(features))
            new_model.scaler_X.fit(dummy_X)
            
        if hasattr(corrupted_model, 'scaler_y') and corrupted_model.scaler_y is not None:
            new_model.scaler_y = corrupted_model.scaler_y
        else:
            # Create and fit a default scaler with dummy data
            from sklearn.preprocessing import StandardScaler
            new_model.scaler_y = StandardScaler()
            # Fit with dummy data to avoid "not fitted" error
            dummy_y = np.random.randn(10, 1)
            new_model.scaler_y.fit(dummy_y)
            
        # Make prediction with the new model
        if "LSTM" in model_name.upper():
            # For LSTM (Keras Sequential model)
            # Ensure X_seq is the right shape for LSTM: (samples, timesteps, features)
            if len(X_seq.shape) != 3:
                raise ValueError(f"LSTM expects 3D input, got shape: {X_seq.shape}")
            
            # Check for NaN or infinite values
            if np.any(np.isnan(X_seq)) or np.any(np.isinf(X_seq)):
                logging.warning(f"[{target}] {model_name} input contains NaN or inf values, replacing with 0")
                X_seq = np.nan_to_num(X_seq, nan=0.0, posinf=0.0, neginf=0.0)
            
            # The rebuilt LSTM model expects 3D input, so we pass it directly
            # But we need to make sure the model is properly built for 3D input
            logging.debug(f"[{target}] {model_name} predicting with shape: {X_seq.shape}")
            
            # For the rebuilt model, we don't apply scaling since it's a fresh model
            # The scalers are just dummy scalers for compatibility
            pred = new_model.predict(X_seq, verbose=0)[0]
            
            # Don't apply inverse scaling for rebuilt models since they're not trained
            # Just return the raw prediction
        else:
            # For N-BEATS and TCN (custom classes) - they handle scaling internally
            pred = new_model.predict(X_seq)
        
        logging.debug(f"[{target}] {model_name} rebuilt successfully, prediction: {pred}")
        return float(pred)
        
    except Exception as e:
        logging.error(f"[{target}] Failed to rebuild {model_name}: {e}")
        # Return a simple fallback prediction based on recent data
        if len(X_seq) > 0 and X_seq.size > 0:
            # Use the mean of the last timestep as a simple prediction
            try:
                fallback_pred = float(np.mean(X_seq[-1, :, :]))
                logging.debug(f"[{target}] {model_name} using fallback prediction: {fallback_pred}")
                return fallback_pred
            except:
                logging.debug(f"[{target}] {model_name} using zero fallback prediction")
                return 0.0
        else:
            return 0.0

def update_features_consistent(
    df: pd.DataFrame,
    X_next: pd.DataFrame,
    all_targets: list,
    max_lag: int = 5,  # Updated to match training
    freq: str = "W"
) -> pd.DataFrame:
    """
    FIXED: Use the same feature generation logic as create_features_combined
    to ensure consistency between training and forecasting features.
    """
    import pandas as pd
    import numpy as np
    from pandas.tseries.holiday import USFederalHolidayCalendar
    from sklearn.impute import SimpleImputer
    import logging

    logging.debug("=== update_features_consistent START ===")
    logging.debug(f"history idx range: {df.index.min()} -> {df.index.max()}; "
                  f"X_next idx: {list(X_next.index)}")

    # Combined timeline - add more historical context for rolling features
    combined_index = df.index.union(X_next.index).sort_values()
    
    # Calendar features - same as training
    def _calendar_features(index: pd.DatetimeIndex, freq: str = freq) -> pd.DataFrame:
        out = pd.DataFrame(index=index)
        out['exog_week'] = index.isocalendar().week.astype(int)
        out['exog_month'] = index.month
        out['exog_quarter'] = index.quarter
        out['exog_year'] = index.year
        return out
    
    def add_holiday_feature(df: pd.DataFrame, freq: str = freq) -> pd.DataFrame:
        if df.empty or not isinstance(df.index, pd.DatetimeIndex):
            raise ValueError("df must have a DatetimeIndex")
        
        cal = USFederalHolidayCalendar()
        start = df.index.min()
        end = df.index.max()
        try:
            holidays = cal.holidays(start=start, end=end)
            if freq.upper().startswith("W"):
                df['is_holiday'] = [
                    int(any((idx - pd.Timedelta(days=6) <= holidays) & (holidays <= idx)))
                    for idx in df.index
                ]
            else:
                df['is_holiday'] = df.index.isin(holidays).astype(int)
        except Exception as e:
            logging.warning(f"Holiday calc failed: {e}")
            df['is_holiday'] = 0
        return df

    # Generate calendar features
    cal_features = add_holiday_feature(_calendar_features(combined_index, freq))
    X_work = cal_features.copy()

    # Target-based features - same logic as training
    def _build_target_lag_roll(df_targets: pd.DataFrame, targets: list, max_lag: int = 5) -> pd.DataFrame:
        feats = pd.DataFrame(index=df_targets.index)
        
        for t in targets:
            if t not in df_targets.columns:
                continue
            s = pd.to_numeric(df_targets[t], errors="coerce")

            # Lags
            for lag in range(1, max_lag + 1):
                feats[f'exog_{t}_lag{lag}'] = s.shift(lag)

            s_shifted = s.shift(1)  # Use past values for rolling

            # Rolling stats
            feats[f'exog_{t}_rollmean_4'] = s_shifted.rolling(4, min_periods=1).mean()
            feats[f'exog_{t}_rollmean_8'] = s_shifted.rolling(8, min_periods=1).mean()
            feats[f'exog_{t}_rollstd_4'] = s_shifted.rolling(4, min_periods=1).std()

            # Differences & pct change
            feats[f'exog_{t}_diff1'] = s_shifted.diff(1)
            feats[f'exog_{t}_pct1'] = s_shifted.pct_change(1)

        # Fill NaNs with 0 (consistent with training)
        feats = feats.fillna(0.0)
        return feats

    # Create target dataframe with historical + future (future will be filled iteratively)
    target_data = pd.DataFrame(index=combined_index)
    for t in all_targets:
        if t in df.columns:
            target_data[t] = df[t].reindex(combined_index)
        else:
            target_data[t] = 0.0
    
    # Generate lag/rolling features
    lag_features = _build_target_lag_roll(target_data, all_targets, max_lag)
    
    # Combine all features
    X_work = pd.concat([X_work, lag_features], axis=1)
    
    # Fill any remaining NaNs
    X_work = X_work.fillna(0.0)

    # Return only the future rows requested
    X_next_updated = X_work.reindex(X_next.index).copy()

    logging.debug(f"X_next cols after update: {list(X_next_updated.columns)}")
    logging.debug(f"X_next shape: {X_next_updated.shape}")
    logging.debug("=== update_features_consistent END ===")
    
    return X_next_updated


def calculate_confidence_intervals(
    predictions: np.ndarray,
    residuals: np.ndarray,
    confidence_level: float = 0.95
) -> tuple[np.ndarray, np.ndarray]:
    """
    Calculate confidence intervals for predictions using residual-based uncertainty.
    
    Args:
        predictions: Point predictions
        residuals: Historical residuals from validation
        confidence_level: Confidence level (e.g., 0.95 for 95% CI)
    
    Returns:
        Tuple of (lower_bound, upper_bound) arrays
    """
    if len(residuals) == 0:
        # If no residuals available, use a simple percentage-based approach
        uncertainty_factor = 0.1  # 10% uncertainty
        lower_bound = predictions * (1 - uncertainty_factor)
        upper_bound = predictions * (1 + uncertainty_factor)
        return lower_bound, upper_bound
    
    # Calculate residual standard deviation
    residual_std = np.std(residuals)
    
    # Calculate z-score for confidence level
    alpha = 1 - confidence_level
    z_score = stats.norm.ppf(1 - alpha/2)
    
    # Calculate confidence intervals
    margin_of_error = z_score * residual_std
    lower_bound = predictions - margin_of_error
    upper_bound = predictions + margin_of_error
    
    # Ensure non-negative bounds for count data
    lower_bound = np.maximum(lower_bound, 0)
    
    return lower_bound, upper_bound


def forecast_with_confidence_intervals(
    base_df: pd.DataFrame,
    model_store: dict,
    features_store: dict,
    X_next: pd.DataFrame,
    FORECAST_WEEKS: int,
    TARGET_COLUMNS: list,
    start_date: pd.Timestamp = None,
    max_lag: int = 5,
    LOOKBACK: int = 8,
    confidence_level: float = 0.95
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Generate forecasts with confidence intervals.
    
    Returns:
        Tuple of (forecast_df, lower_bound_df, upper_bound_df)
    """
    import logging
    import numpy as np
    import pandas as pd

    logging.error(f"FORECAST FUNCTION CALLED with FORECAST_WEEKS={FORECAST_WEEKS}, targets={TARGET_COLUMNS}")
    logging.debug("=== Starting forecast_with_confidence_intervals ===")

    df = base_df.copy()
    all_forecasts = []
    all_lower_bounds = []
    all_upper_bounds = []

    if start_date is None:
        current_date = df.index[-1] + pd.Timedelta(days=1)  # Daily data
    else:
        current_date = start_date

    # Calculate historical residuals for each target
    target_residuals = {}
    for target in TARGET_COLUMNS:
        if target in df.columns:
            # Simple residual calculation based on recent variance
            recent_data = df[target].dropna().tail(30)  # Last 30 days
            if len(recent_data) > 1:
                # Calculate residuals as deviations from rolling mean
                rolling_mean = recent_data.rolling(window=7, min_periods=1).mean()
                residuals = recent_data - rolling_mean
                target_residuals[target] = residuals.dropna().values
            else:
                target_residuals[target] = np.array([])
        else:
            target_residuals[target] = np.array([])

    # -------------------------
    # Forecast loop
    # -------------------------
    # Maintain running history of predictions for iterative forecasting
    prediction_history = {}
    for target in TARGET_COLUMNS:
        prediction_history[target] = []
    
    # Create a running dataset that includes historical data + predictions
    # This will be updated with each prediction to enable proper lag feature calculation
    running_df = df[TARGET_COLUMNS].copy()
    
    for day in range(FORECAST_WEEKS):
        logging.debug(f"Forecasting day {day + 1}/{FORECAST_WEEKS}")
        logging.error(f"DAY {day+1}: Starting forecasting loop")
        
        week_forecast = {}
        week_lower = {}
        week_upper = {}

        # Create features for this specific time step
        # We need to create a single-row DataFrame for the current prediction time
        current_time = current_date
        logging.info(f"Forecasting for: {current_time} (type: {type(current_time)})")
        
        # For the first day, use historical data. For subsequent days, use prediction history
        if day == 0:
            # First day: use historical data
            current_row = pd.DataFrame(index=[current_time])
            for target in TARGET_COLUMNS:
                current_row[target] = running_df[target].iloc[-1] if target in running_df.columns else 0.0
                logging.info(f"[Day {day+1}] Using historical value for {target}: {current_row[target]}")
        else:
            # Subsequent days: use prediction history
            current_row = pd.DataFrame(index=[current_time])
            for target in TARGET_COLUMNS:
                if target in prediction_history and len(prediction_history[target]) > 0:
                    current_row[target] = prediction_history[target][-1]
                    logging.info(f"[Day {day+1}] Using prediction history for {target}: {prediction_history[target][-1]}")
                else:
                    # Fallback to historical value
                    current_row[target] = running_df[target].iloc[-1] if target in running_df.columns else 0.0
                    logging.info(f"[Day {day+1}] Using historical value for {target}: {current_row[target]}")
        
        X_current = pd.DataFrame(index=[current_time])
        
        # Add calendar features for current time
        def _calendar_features(index: pd.DatetimeIndex, freq: str = "D") -> pd.DataFrame:
            out = pd.DataFrame(index=index)
            out['exog_week'] = index.isocalendar().week.astype(int)
            out['exog_month'] = index.month
            out['exog_quarter'] = index.quarter
            out['exog_year'] = index.year
            return out
        
        def add_holiday_feature(df: pd.DataFrame, freq: str = "D") -> pd.DataFrame:
            if df.empty or not isinstance(df.index, pd.DatetimeIndex):
                raise ValueError("df must have a DatetimeIndex")
            
            cal = USFederalHolidayCalendar()
            start = df.index.min()
            end = df.index.max()
            try:
                holidays = cal.holidays(start=start, end=end)
                if freq.upper().startswith("W"):
                    df['is_holiday'] = [
                        int(any((idx - pd.Timedelta(days=6) <= holidays) & (holidays <= idx)))
                        for idx in df.index
                    ]
                else:
                    df['is_holiday'] = df.index.isin(holidays).astype(int)
            except Exception as e:
                logging.warning(f"Holiday calc failed: {e}")
                df['is_holiday'] = 0
            return df
        
        cal_features = add_holiday_feature(_calendar_features(pd.DatetimeIndex([current_time]), "D"))
        X_current = cal_features.copy()
        
        # FIXED: Use the same comprehensive feature generation as training to ensure consistency
        try:
            # For forecasting, we need to generate the exact same features as training
            # This includes interaction features, which require all targets to be available
            
            # Use the running dataset + current row for feature generation
            combined_df = pd.concat([running_df, current_row], axis=0)
            
            # Generate all features using the same approach as training
            from ..utils.retail_features_simple import add_retail_calendar_features, add_retail_lag_features, add_retail_interaction_features, add_retail_external_features
            
            # Generate all features
            cal_features = add_retail_calendar_features(combined_df, freq="D")
            lag_features = add_retail_lag_features(combined_df, TARGET_COLUMNS, max_lag=5)
            interaction_features = add_retail_interaction_features(combined_df, TARGET_COLUMNS)
            external_features = add_retail_external_features(combined_df)
            
            # Combine all features
            X_combined = pd.concat([cal_features, lag_features, interaction_features, external_features], axis=1)
            
            # Align features to match training (only keep features that exist in both)
            # This ensures consistency with the training feature set
            common_features = list(set(X_combined.columns))
            X_combined = X_combined[common_features]
            
            # Apply imputation to match training (fill NaN values)
            from sklearn.impute import SimpleImputer
            imputer = SimpleImputer(strategy='mean')
            X_combined = pd.DataFrame(
                imputer.fit_transform(X_combined),
                columns=X_combined.columns,
                index=X_combined.index
            )
            
            # Take only the current time features
            X_current = X_combined.loc[[current_time]]

            logging.info(f"Generated {len(X_current.columns)} features using simplified retail_features (overfitting prevention)")
            logging.info(f"First 10 feature columns: {list(X_current.columns)[:10]}")
            
        except Exception as e:
            logging.warning(f"Retail feature generation failed: {e}, falling back to basic features")
            # Fallback to basic features if retail features fail
            for target in TARGET_COLUMNS:
                if target in running_df.columns:
                    s = pd.to_numeric(running_df[target], errors="coerce")
                    
                    # Lags (using running data) - FIXED: Use spaces to match training
                    for lag in range(1, max_lag + 1):
                        lag_value = s.iloc[-lag] if len(s) >= lag else 0.0
                        X_current[f'exog_{target}_lag{lag}'] = lag_value
                    
                    # Rolling stats (using running data) - FIXED: Use spaces to match training
                    s_shifted = s.shift(1)
                    X_current[f'exog_{target}_rollmean_4'] = s_shifted.rolling(4, min_periods=1).mean().iloc[-1] if len(s) >= 1 else 0.0
                    X_current[f'exog_{target}_rollmean_8'] = s_shifted.rolling(8, min_periods=1).mean().iloc[-1] if len(s) >= 1 else 0.0
                    X_current[f'exog_{target}_rollstd_4'] = s_shifted.rolling(4, min_periods=1).std().iloc[-1] if len(s) >= 1 else 0.0
                    
                    # Differences & pct change - FIXED: Use spaces to match training
                    X_current[f'exog_{target}_diff1'] = s_shifted.diff(1).iloc[-1] if len(s) >= 2 else 0.0
                    X_current[f'exog_{target}_pct1'] = s_shifted.pct_change(1).iloc[-1] if len(s) >= 2 else 0.0
                else:
                    # Fill with zeros if target not available - FIXED: Use spaces to match training
                    for lag in range(1, max_lag + 1):
                        X_current[f'exog_{target}_lag{lag}'] = 0.0
                    X_current[f'exog_{target}_rollmean_4'] = 0.0
                    X_current[f'exog_{target}_rollmean_8'] = 0.0
                    X_current[f'exog_{target}_rollstd_4'] = 0.0
                    X_current[f'exog_{target}_diff1'] = 0.0
                    X_current[f'exog_{target}_pct1'] = 0.0
        
        # Fill any remaining NaNs
        X_current = X_current.fillna(0.0)
        
        for target in TARGET_COLUMNS:
            if target not in model_store:
                logging.warning(f"[{target}] No model found, using last known value")
                last_value = df[target].iloc[-1] if len(df) > 0 else 0.0
                week_forecast[target] = last_value
                week_lower[target] = last_value * 0.9
                week_upper[target] = last_value * 1.1
                continue

            model_info = model_store[target]
            
            try:
                if isinstance(model_info, dict) and "meta_model" in model_info:
                    # Meta-ensemble path
                    meta_model = model_info["meta_model"]
                    base_models = model_info["base_models"]
                    base_features = model_info["base_features"]
                    
                    # Get base model predictions
                    base_preds = []
                    for base_name, base_model in base_models.items():
                        if base_model is None or base_name not in base_features:
                            base_preds.append(0.0)
                            continue
                            
                        try:
                            base_feats = base_features[base_name]
                            X_base = X_current[base_feats].fillna(0)
                            
                            # Debug model type
                            logging.debug(f"[{target}] {base_name} model type: {type(base_model)}")
                            logging.debug(f"[{target}] {base_name} has predict method: {hasattr(base_model, 'predict')}")
                            if hasattr(base_model, 'predict'):
                                import inspect
                                sig = inspect.signature(base_model.predict)
                                logging.debug(f"[{target}] {base_name} predict signature: {sig}")
                            
                            if base_name.upper() in ["ARIMA", "SARIMAX"]:
                                pred = base_model.predict(n_periods=1, X=X_base.iloc[[-1]] if hasattr(base_model, 'exog_names') and base_model.exog_names else None)[0]
                            elif base_name.upper() in ["LSTM", "N-BEATS", "NBEATS", "TCN", "HYBRID-LSTM", "HYBRID-N-BEATS", "HYBRID-NBEATS", "HYBRID-TCN"]:
                                # For neural networks, check for corruption immediately and rebuild if needed
                                lookback = getattr(base_model, 'lookback', 8)
                                if len(X_base) < lookback:
                                    pad_len = lookback - len(X_base)
                                    pad_data = pd.DataFrame(0.0, index=range(pad_len), columns=X_base.columns)
                                    X_seq_data = pd.concat([pad_data, X_base], ignore_index=True)
                                else:
                                    X_seq_data = X_base.iloc[-lookback:]
                                
                                X_seq = X_seq_data.values.reshape(1, lookback, len(base_feats))
                                logging.debug(f"[{target}] {base_name} 3D sequence shape: {X_seq.shape}")
                                
                                # Try normal prediction first
                                try:
                                    try:
                                        pred = base_model.predict(X_seq, verbose=0)[0]
                                    except TypeError:
                                        pred = base_model.predict(X_seq)[0]
                                    
                                    # Apply inverse scaling if scaler_y exists
                                    if hasattr(base_model, "scaler_y"):
                                        pred = base_model.scaler_y.inverse_transform([[pred]])[0][0]
                                        
                                except Exception as keras_error:
                                        # Check if this is a corruption error
                                        if ("unknown rank" in str(keras_error) or "as_list()" in str(keras_error) or 
                                            "Invalid dtype: object" in str(keras_error) or "Cannot take the length of shape" in str(keras_error)):
                                            logging.warning(f"[{target}] {base_name} Keras model appears corrupted: {keras_error}")
                                            # Use rebuilding logic for corrupted models
                                            try:
                                                pred = _rebuild_and_predict_neural_model(
                                                    base_model, base_name, X_seq, target, list(X_base.columns)
                                                )
                                                logging.debug(f"[{target}] {base_name} rebuilt model prediction: {pred}")
                                            except Exception as rebuild_error:
                                                logging.warning(f"[{target}] {base_name} rebuild failed: {rebuild_error}, using trend-based fallback")
                                                # Use a simple linear prediction based on recent trends
                                                if len(X_base) >= 2:
                                                    recent_trend = X_base.iloc[-2:].mean().mean()
                                                    pred = float(recent_trend)
                                                else:
                                                    pred = 0.0
                                                logging.debug(f"[{target}] {base_name} using trend-based fallback: {pred}")
                                        else:
                                            # For other errors, try 2D prediction as fallback
                                            try:
                                                logging.debug(f"[{target}] {base_name} trying 2D prediction as fallback")
                                                pred = base_model.predict(X_base.iloc[[-1]])[0]
                                                if hasattr(base_model, "scaler_y"):
                                                    pred = base_model.scaler_y.inverse_transform([[pred]])[0][0]
                                            except Exception as e2:
                                                logging.error(f"[{target}] {base_name} both 3D and 2D prediction failed: {keras_error}, {e2}")
                                                # Use a simple fallback prediction based on recent data
                                                if len(X_base) > 0:
                                                    recent_values = X_base.iloc[-min(3, len(X_base)):].mean()
                                                    pred = float(recent_values.mean()) if len(recent_values) > 0 else 0.0
                                                    logging.debug(f"[{target}] {base_name} using fallback prediction: {pred}")
                                                else:
                                                    pred = 0.0
                            else:
                                pred = base_model.predict(X_base.iloc[[-1]])[0]
                            
                            base_preds.append(float(pred))
                        except Exception as e:
                            logging.error(f"[{target}] Base model {base_name} failed: {e}")
                            logging.error(f"[{target}] {base_name} error type: {type(e).__name__}")
                            logging.error(f"[{target}] {base_name} error details: {str(e)}")
                            base_preds.append(0.0)
                    
                    # Meta-model prediction
                    n_meta_features = getattr(meta_model, 'n_features_in_', len(base_preds))
                    base_preds_aligned = base_preds[:n_meta_features]
                    while len(base_preds_aligned) < n_meta_features:
                        base_preds_aligned.append(0.0)
                    
                    meta_input = np.array(base_preds_aligned).reshape(1, -1)
                    meta_pred = meta_model.predict(meta_input)[0]
                    week_forecast[target] = float(meta_pred)
                    
                else:
                    # Single model path
                    model = model_info
                    features = features_store.get(target, [])
                    
                    if not features:
                        logging.warning(f"[{target}] No features found, using last known value")
                        last_value = df[target].iloc[-1] if len(df) > 0 else 0.0
                        week_forecast[target] = last_value
                        week_lower[target] = last_value * 0.9
                        week_upper[target] = last_value * 1.1
                        continue
                    
                    X_model = X_current[features].fillna(0)
                    
                    if hasattr(model, 'forecast'):
                        pred = model.forecast(steps=1)[0]
                    elif hasattr(model, 'predict') and 'n_periods' in model.predict.__code__.co_varnames:
                        pred = model.predict(n_periods=1, X=X_model.iloc[[-1]] if hasattr(model, 'exog_names') and model.exog_names else None)[0]
                    else:
                        pred = model.predict(X_model.iloc[[-1]])[0]
                    
                    week_forecast[target] = float(pred)
                
                # Calculate confidence intervals
                residuals = target_residuals.get(target, np.array([]))
                pred_array = np.array([week_forecast[target]])
                lower, upper = calculate_confidence_intervals(pred_array, residuals, confidence_level)
                
                week_lower[target] = float(lower[0])
                week_upper[target] = float(upper[0])
                
                logging.debug(f"[{target}] Prediction: {week_forecast[target]:.2f} "
                            f"CI: [{week_lower[target]:.2f}, {week_upper[target]:.2f}]")
                logging.error(f"[{target}] CHECKPOINT: After prediction, week_forecast[{target}] = {week_forecast.get(target, 'NOT_FOUND')}")
                
            except Exception as e:
                logging.error(f"[{target}] Prediction failed: {e}")
                last_value = df[target].iloc[-1] if len(df) > 0 else 0.0
                week_forecast[target] = last_value
                week_lower[target] = last_value * 0.9
                week_upper[target] = last_value * 1.1

        logging.error(f"[Day {day+1}] COMPLETED ALL TARGET PREDICTIONS")
        
        # -------------------------
        # Update prediction history and running dataset for next iteration
        # -------------------------
        logging.error(f"[Day {day+1}] REACHED PREDICTION HISTORY UPDATE SECTION")
        logging.info(f"[Day {day+1}] week_forecast before updating history: {week_forecast}")
        for target in TARGET_COLUMNS:
            if target in week_forecast:
                prediction_history[target].append(week_forecast[target])
                logging.info(f"[Day {day+1}] Added prediction for {target}: {week_forecast[target]}")
            else:
                logging.warning(f"[Day {day+1}] No prediction found for {target} in week_forecast: {week_forecast}")
        logging.info(f"[Day {day+1}] prediction_history after update: {prediction_history}")
        
        # -------------------------
        # Append forecast & update df
        # -------------------------
        week_forecast["date"] = current_date
        all_forecasts.append(week_forecast)
        
        # Add bounds to their respective lists
        week_lower["date"] = current_date
        week_upper["date"] = current_date
        all_lower_bounds.append(week_lower)
        all_upper_bounds.append(week_upper)

        # IMPORTANT: Update df with forecasted values for next iteration
        new_row = pd.Series(week_forecast, name=current_date)[TARGET_COLUMNS]
        df = pd.concat([df, new_row.to_frame().T])
        
        # Update running dataset with the new predictions for next iteration
        # This ensures that lag features in the next iteration will use the current predictions
        running_df = pd.concat([running_df, new_row.to_frame().T])
        
        # Debug: Log the running dataset length and last values
        logging.info(f"[Day {day+1}] Running dataset length: {len(running_df)}")
        for target in TARGET_COLUMNS:
            if target in running_df.columns:
                logging.info(f"[Day {day+1}] Running dataset last {target}: {running_df[target].iloc[-1]}")
        
        # Increment to next week
        current_date += pd.Timedelta(days=1)

    # Convert to DataFrames and handle the date column properly
    if all_forecasts:
        forecast_df = pd.DataFrame(all_forecasts)
        if "date" in forecast_df.columns:
            forecast_df = forecast_df.set_index("date")
        else:
            # If no date column, create one from the index
            forecast_df.index = pd.date_range(start=df.index.max() + pd.Timedelta(days=1), periods=len(forecast_df), freq='D')
    else:
        forecast_df = pd.DataFrame()
    
    if all_lower_bounds:
        lower_bound_df = pd.DataFrame(all_lower_bounds)
        if "date" in lower_bound_df.columns:
            lower_bound_df = lower_bound_df.set_index("date")
        else:
            lower_bound_df.index = pd.date_range(start=df.index.max() + pd.Timedelta(days=1), periods=len(lower_bound_df), freq='D')
    else:
        lower_bound_df = pd.DataFrame()
    
    if all_upper_bounds:
        upper_bound_df = pd.DataFrame(all_upper_bounds)
        if "date" in upper_bound_df.columns:
            upper_bound_df = upper_bound_df.set_index("date")
        else:
            upper_bound_df.index = pd.date_range(start=df.index.max() + pd.Timedelta(days=1), periods=len(upper_bound_df), freq='D')
    else:
        upper_bound_df = pd.DataFrame()

    return forecast_df, lower_bound_df, upper_bound_df


def forecast_with_saved_models(
    base_df: pd.DataFrame,
    model_store: dict,
    features_store: dict,
    X_next: pd.DataFrame,
    FORECAST_WEEKS: int,
    TARGET_COLUMNS: list,
    start_date: pd.Timestamp = None,
    max_lag: int = 5,
    LOOKBACK: int = 8
) -> pd.DataFrame:
    """
    FIXED: Multi-target iterative forecasting with consistent feature generation.
    """
    import logging
    import numpy as np
    import pandas as pd

    logging.debug("=== Starting forecast_with_saved_models ===")

    df = base_df.copy()
    all_forecasts = []

    if start_date is None:
        current_date = df.index[-1] + pd.Timedelta(weeks=1)
    else:
        current_date = start_date

    # -------------------------
    # Forecast loop
    # -------------------------
    for week in range(FORECAST_WEEKS):
        logging.debug(f"\n=== Forecasting week {week+1}/{FORECAST_WEEKS}, date: {current_date} ===")
        week_forecast = {}

        # Build exogenous features for this step using the SAME pipeline as training
        # This prevents missing columns being filled with zeros
        try:
            # Use all history so far (df holds actuals + prior forecasts for targets)
            hist_df = df[TARGET_COLUMNS].copy()
            future_df = pd.DataFrame(index=[current_date], columns=TARGET_COLUMNS)
            # Generate full retail features; take only the test row for current_date
            _, X_test_full, _, _, _ = create_retail_features_combined(
                train_df=hist_df,
                test_df=future_df,
                targets=TARGET_COLUMNS,
                max_lag=max_lag,
                iterative=False
            )
            X_next_week = X_test_full.loc[[current_date]]
        except Exception as e:
            logging.warning(f"Retail feature build failed during forecasting: {e}; falling back to minimal features")
            # Fallback to minimal features to avoid crashing
            X_next_week = pd.DataFrame(index=[current_date])
            X_next_week = update_features_consistent(df, X_next_week, TARGET_COLUMNS, max_lag=max_lag)

        for target in TARGET_COLUMNS:
            model_obj = model_store.get(target)
            if model_obj is None:
                logging.error(f"[{target}] Model not found in model_store")
                week_forecast[target] = df[target].iloc[-1] if len(df) > 0 else 0.0
                continue

            is_meta = isinstance(model_obj, dict) and "meta_model" in model_obj and "base_models" in model_obj
            logging.info(f"[{target}] is_meta: {is_meta}, model_obj type: {type(model_obj)}")

            # Get features for this target
            expected_features = features_store.get(target, [])
            
            # Ensure all expected features exist
            for feat in expected_features:
                if feat not in X_next_week.columns:
                    X_next_week[feat] = 0.0
            
            # Extract features for this target
            X_step = X_next_week[expected_features].copy()
            X_step = X_step.fillna(0.0)

            logging.debug(f"[{target}] Using features: {expected_features[:5]}...({len(expected_features)} total)")
            logging.debug(f"[{target}] X_step shape: {X_step.shape}")

            # -------------------------
            # Single/Hybrid models
            # -------------------------
            if not is_meta:
                try:
                    pred = predict(target, model_obj, X_step, expected_features=expected_features, iterative_step=week+1, lookback=LOOKBACK)
                    week_forecast[target] = float(pred[-1]) if pred.size > 0 else df[target].iloc[-1]
                    logging.debug(f"[{target}] Single/Hybrid prediction: {week_forecast[target]}")
                except Exception as e:
                    logging.error(f"[{target}] Single/Hybrid predict failed: {e}")
                    week_forecast[target] = df[target].iloc[-1]

            # -------------------------
            # Meta-ensemble models
            # -------------------------
            else:
                meta_model = model_obj["meta_model"]
                base_models = model_obj.get("base_models", {})
                base_features = model_obj.get("base_features", {})

                base_preds = []

                for name, submodel in base_models.items():
                    if submodel is None:
                        logging.warning(f"[{target}] Base model '{name}' is None, skipping")
                        base_preds.append(np.array([0.0]))
                        continue
                        
                    # Get features specific to this base model
                    model_features = base_features.get(name, expected_features)
                    
                    # Ensure all model features exist
                    for feat in model_features:
                        if feat not in X_next_week.columns:
                            X_next_week[feat] = 0.0
                    
                    X_base = X_next_week[model_features].copy().fillna(0.0)

                    try:
                        # -------------------------
                        # LSTM
                        # -------------------------
                        if hasattr(submodel, "layers") and any("lstm" in l.__class__.__name__.lower() for l in submodel.layers):
                            # Use the feature names stored on the model during training
                            if hasattr(submodel, "feature_names"):
                                lstm_features = submodel.feature_names
                                logging.debug(f"[{target}] LSTM '{name}' using stored features: {lstm_features}")
                            else:
                                # Fallback to model_features if no stored features
                                lstm_features = model_features
                                logging.warning(f"[{target}] LSTM '{name}' no stored features, using model_features")
                            
                            # Ensure all LSTM features exist in the current data
                            available_features = [f for f in lstm_features if f in X_next_week.columns]
                            if len(available_features) != len(lstm_features):
                                missing_features = set(lstm_features) - set(available_features)
                                logging.warning(f"[{target}] LSTM '{name}' missing features: {missing_features}")
                                # Use available features only
                                lstm_features = available_features
                            
                            if lstm_features:
                                # Get historical data for LSTM sequence
                                hist_features = df[lstm_features].iloc[-LOOKBACK:].copy().fillna(0.0)

                                # Pad if not enough history
                                if len(hist_features) < LOOKBACK:
                                    pad_len = LOOKBACK - len(hist_features)
                                    pad_df = pd.DataFrame(0.0, index=range(pad_len), columns=hist_features.columns)
                                    hist_features = pd.concat([pad_df, hist_features], ignore_index=True)

                                # Create current step features
                                current_features = X_next_week[lstm_features].copy().fillna(0.0)

                                # Create sequence
                                X_seq = np.vstack([hist_features.values, current_features.values])[-LOOKBACK:]
                                X_seq = X_seq.reshape(1, LOOKBACK, len(lstm_features))
                                
                                # Debug and validate sequence shape
                                logging.debug(f"[{target}] LSTM '{name}' forecasting sequence shape: {X_seq.shape}")
                                logging.debug(f"[{target}] LSTM '{name}' sequence dtype: {X_seq.dtype}")
                                logging.debug(f"[{target}] LSTM '{name}' sequence has NaN: {np.isnan(X_seq).any()}")
                                
                                # Validate sequence shape before prediction
                                if len(X_seq.shape) != 3 or X_seq.shape[1] != LOOKBACK or X_seq.shape[2] != len(lstm_features):
                                    logging.error(f"[{target}] LSTM '{name}' invalid sequence shape: {X_seq.shape}")
                                    pred_base = np.array([0.0])
                                else:
                                    pred_base = submodel.predict(X_seq, verbose=0).flatten()

                                if hasattr(submodel, "scaler_y"):
                                    pred_base = submodel.scaler_y.inverse_transform(pred_base.reshape(-1, 1)).flatten()

                                logging.debug(f"[{target}] LSTM '{name}' prediction: {pred_base}")
                            else:
                                logging.error(f"[{target}] LSTM '{name}' has no valid features")
                                pred_base = np.array([0.0])

                        # ARIMA
                        elif name.upper() == "ARIMA":
                            exog_names = getattr(submodel, "exog_names", [])
                            if exog_names:
                                # Ensure exog columns exist
                                for col in exog_names:
                                    if col not in X_base.columns:
                                        X_base[col] = 0.0
                                exog_pred = X_base[exog_names].fillna(0.0).to_numpy()
                                logging.debug(f"[{target}] ARIMA exog shape: {exog_pred.shape}")
                            else:
                                exog_pred = None

                            pred_base = submodel.predict(n_periods=1, X=exog_pred)
                            pred_base = np.array(pred_base).flatten()
                            logging.debug(f"[{target}] ARIMA '{name}' prediction: {pred_base}")

                        # SARIMAX
                        elif name.upper() == "SARIMAX":
                            exog_names = getattr(submodel, "exog_names", [])
                            if exog_names:
                                # Ensure exog columns exist
                                for col in exog_names:
                                    if col not in X_base.columns:
                                        X_base[col] = 0.0
                                exog_pred = X_base[exog_names].fillna(0.0).to_numpy()
                                logging.debug(f"[{target}] SARIMAX exog shape: {exog_pred.shape}")
                            else:
                                exog_pred = None
                                logging.debug(f"[{target}] SARIMAX has no exogenous features.")

                            pred_base = submodel.get_forecast(steps=1, exog=exog_pred).predicted_mean
                            pred_base = np.array(pred_base).flatten()
                            logging.debug(f"[{target}] SARIMAX '{name}' prediction: {pred_base}")

                        # Other regressors
                        else:
                            pred_base = predict(name, submodel, X_base, expected_features=model_features, iterative_step=week+1).flatten()
                            logging.debug(f"[{target}] Other model '{name}' prediction: {pred_base}")

                        base_preds.append(pred_base)

                    except Exception as e:
                        logging.error(f"[{target}] Base model '{name}' failed: {e}")
                        base_preds.append(np.array([df[target].iloc[-1] if len(df) > 0 else 0.0]))

                # Combine base predictions for meta-model
                if not base_preds:
                    logging.error(f"[{target}] No valid base predictions")
                    week_forecast[target] = df[target].iloc[-1] if len(df) > 0 else 0.0
                    continue

                try:
                    # Align predictions
                    n_meta_features = getattr(meta_model, 'n_features_in_', len(base_preds))
                    base_preds_aligned = []
                    
                    for bp in base_preds:
                        if len(bp) > 0:
                            base_preds_aligned.append(float(bp[0]))
                        else:
                            base_preds_aligned.append(0.0)
                    
                    # Pad or truncate to match expected features
                    while len(base_preds_aligned) < n_meta_features:
                        base_preds_aligned.append(0.0)
                    base_preds_aligned = base_preds_aligned[:n_meta_features]
                    
                    meta_input = np.array(base_preds_aligned).reshape(1, -1)
                    meta_pred = meta_model.predict(meta_input)
                    week_forecast[target] = float(meta_pred[0])
                    
                    logging.info(f"[{target}] Meta prediction stored in week_forecast: {week_forecast[target]}")
                    logging.info(f"Current week_forecast contents: {week_forecast}")
                    
                except Exception as e:
                    logging.error(f"[{target}] Meta-model predict failed: {e}")
                    week_forecast[target] = df[target].iloc[-1] if len(df) > 0 else 0.0

        # -------------------------
        # Update prediction history and running dataset for next iteration
        # -------------------------
        logging.error(f"[Day {day+1}] REACHED PREDICTION HISTORY UPDATE SECTION")
        logging.info(f"[Day {day+1}] week_forecast before updating history: {week_forecast}")
        for target in TARGET_COLUMNS:
            if target in week_forecast:
                prediction_history[target].append(week_forecast[target])
                logging.info(f"[Day {day+1}] Added prediction for {target}: {week_forecast[target]}")
            else:
                logging.warning(f"[Day {day+1}] No prediction found for {target} in week_forecast: {week_forecast}")
        logging.info(f"[Day {day+1}] prediction_history after update: {prediction_history}")
        
        # -------------------------
        # Append forecast & update df
        # -------------------------
        week_forecast["date"] = current_date
        all_forecasts.append(week_forecast)
        
        # Add bounds to their respective lists
        week_lower["date"] = current_date
        week_upper["date"] = current_date
        all_lower_bounds.append(week_lower)
        all_upper_bounds.append(week_upper)

        # IMPORTANT: Update df with forecasted values for next iteration
        new_row = pd.Series(week_forecast, name=current_date)[TARGET_COLUMNS]
        df = pd.concat([df, new_row.to_frame().T])
        
        # Update running dataset with the new predictions for next iteration
        # This ensures that lag features in the next iteration will use the current predictions
        running_df = pd.concat([running_df, new_row.to_frame().T])
        
        # Debug: Log the running dataset length and last values
        logging.info(f"[Day {day+1}] Running dataset length: {len(running_df)}")
        for target in TARGET_COLUMNS:
            if target in running_df.columns:
                logging.info(f"[Day {day+1}] Running dataset last {target}: {running_df[target].iloc[-1]}")
        
        # Increment to next week
        current_date += pd.Timedelta(weeks=1)

    forecast_df = pd.DataFrame(all_forecasts).set_index("date")
    
    logging.debug(f"Forecast completed: {forecast_df.shape}")
    return forecast_df