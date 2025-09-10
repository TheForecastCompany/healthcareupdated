# File: project/models/hybrid_model.py
from __future__ import annotations
import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.impute import SimpleImputer
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from statsmodels.tsa.statespace.sarimax import SARIMAX
from pmdarima import auto_arima
import logging

from ..config import FREQ, LOOKBACK, LSTM_BATCH, LSTM_EPOCHS
from ..utils.metrics import evaluate_model
from ._sarimax_cache import sarimax_params_cache

logging.basicConfig(level=logging.DEBUG, format="%(asctime)s - %(levelname)s - %(message)s")


def _seasonal_period_from_freq(freq: str) -> int:
    f = (freq or "").upper()
    if f.startswith("W"):
        return 52
    if f.startswith("M"):
        return 12
    if f.startswith("D"):
        return 7
    return 1


def _safe_exog_for_sarimax(df: pd.DataFrame, features: list[str]) -> pd.DataFrame | None:
    if not features:
        logging.warning("No features provided for SARIMAX exogenous variables")
        return None
    exog_cols = [
        c
        for c in features
        if c.startswith("exog_") or "holiday" in c.lower() or "trend" in c.lower()
    ]
    if not exog_cols:
        logging.warning("No valid exogenous columns found (exog_*, holiday, trend)")
        return None
    ex = df.reindex(columns=exog_cols)
    if ex.empty:
        logging.error("Exogenous DataFrame is empty after reindexing")
        return None
    imputer = SimpleImputer(strategy="mean")
    ex = pd.DataFrame(imputer.fit_transform(ex), columns=ex.columns, index=ex.index)
    return ex


def _build_lstm_residual_model(X_train: np.ndarray, y_train: np.ndarray) -> Sequential:
    # Validate input shape
    if len(X_train.shape) < 3 or X_train.shape[1] is None or X_train.shape[2] is None:
        raise ValueError(f"Invalid input shape for LSTM residual model: {X_train.shape}")
    
    model = Sequential(
        [
            LSTM(64, activation="tanh", input_shape=(X_train.shape[1], X_train.shape[2])),
            Dense(32, activation="relu"),
            Dense(1),
        ]
    )
    model.compile(optimizer="adam", loss="mse")
    model.fit(X_train, y_train, epochs=LSTM_EPOCHS, batch_size=LSTM_BATCH, verbose=0)
    logging.debug(f"LSTM model trained with input shape: {X_train.shape}")
    
    return model


def _to_sequences(X: np.ndarray, y: np.ndarray, lookback: int = LOOKBACK):
    if lookback < 1 or len(X) < lookback:
        return np.array([]), np.array([])
    Xs, ys = [], []
    for i in range(lookback, len(X)):
        Xs.append(X[i - lookback : i, :])
        ys.append(y[i, 0])
    return np.array(Xs), np.array(ys)


def safe_series(arr, idx, fill=0.0) -> pd.Series:
    arr = np.array(arr, dtype=float).flatten()
    if len(arr) < len(idx):
        arr = np.pad(arr, (0, len(idx) - len(arr)), constant_values=np.nan)
    elif len(arr) > len(idx):
        arr = arr[:len(idx)]
    s = pd.Series(arr, index=idx)
    if s.isna().all() or not np.isfinite(s).any():
        s[:] = fill
    else:
        median_val = np.nanmedian(s.replace([np.inf, -np.inf], np.nan))
        s = s.replace([np.inf, -np.inf], np.nan).fillna(median_val if np.isfinite(median_val) else fill)
    return s


def run_hybrid_model(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    features: list[str],
    target: str,
    residual_model: str = "hgb"
):
    """
    Hybrid = SARIMAX + residual ML (XGB/LGBM/HGB/LSTM).
    Returns: (ml_model, hybrid_preds, metadata)
    """
    try:
        logging.info(f"[{target}] Starting hybrid model run ({residual_model.upper()})")
        train_df, test_df = train_df.sort_index(), test_df.sort_index()
        logging.debug(f"[{target}] train_df.shape={train_df.shape}, test_df.shape={test_df.shape}")

        # --- Seasonal period ---
        m = _seasonal_period_from_freq(FREQ)
        logging.debug(f"[{target}] Seasonal period (m)={m}")

        # --- Exogenous variables ---
        exog_train = _safe_exog_for_sarimax(train_df, features)
        exog_test = _safe_exog_for_sarimax(test_df, features)
        if exog_train is not None and exog_test is not None:
            exog_test = exog_test.reindex(columns=exog_train.columns, fill_value=0.0)
        logging.debug(f"[{target}] exog_train.shape={None if exog_train is None else exog_train.shape}, exog_test.shape={None if exog_test is None else exog_test.shape}")

        # --- Target & residuals ---
        y_train = train_df[target]
        y_train_na = y_train.dropna()
        logging.debug(f"[{target}] y_train_na length={len(y_train_na)}, NaNs={y_train.isna().sum()}")
        if exog_train is not None:
            exog_train = exog_train.loc[y_train_na.index]

        # --- SARIMAX order ---
        if len(y_train_na) < 3:
            order, seasonal_order = (1,0,0), (0,0,0,0)
            logging.warning(f"[{target}] Not enough data for auto_arima, using fallback order={order}, seasonal_order={seasonal_order}")
        elif target in sarimax_params_cache:
            order, seasonal_order = sarimax_params_cache[target]
            logging.debug(f"[{target}] Using cached SARIMAX params: order={order}, seasonal_order={seasonal_order}")
        else:
            logging.debug(f"[{target}] Running auto_arima for SARIMAX")
            ts_auto = auto_arima(
                y_train_na,
                X=exog_train if exog_train is not None else None,
                seasonal=m>1 and len(y_train_na) >= 2*m,
                m=m if m>1 else 1,
                max_p=2, max_q=2, max_d=1,
                max_P=1, max_Q=1, max_D=1,
                suppress_warnings=True,
                stepwise=True,
                error_action="ignore",
            )
            order = ts_auto.order
            seasonal_order = ts_auto.seasonal_order if getattr(ts_auto, "seasonal", False) else (0,0,0,0)
            sarimax_params_cache[target] = (order, seasonal_order)
            logging.debug(f"[{target}] Auto_arima determined SARIMAX params: order={order}, seasonal_order={seasonal_order}")

        # --- Fit SARIMAX ---
        sarimax = SARIMAX(
            endog=y_train_na,
            exog=exog_train if exog_train is not None else None,
            order=order,
            seasonal_order=seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False
        ).fit(disp=False)
        logging.debug(f"[{target}] SARIMAX fitted, in-sample fitted values length={len(sarimax.fittedvalues)}")

        sarimax_fitted = pd.Series(
            sarimax.fittedvalues.reindex(train_df.index).ffill().bfill(),
            index=train_df.index
        )
        residuals = (train_df[target] - sarimax_fitted).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        residual_clip_threshold = 10 * np.std(residuals)
        residuals_clipped = residuals.clip(lower=-residual_clip_threshold, upper=residual_clip_threshold)
        logging.debug(f"[{target}] Residuals clipped at ±{residual_clip_threshold:.2f}")

        # --- Clean features ---
        imputer = SimpleImputer(strategy="mean")
        X_train_clean = pd.DataFrame(imputer.fit_transform(train_df[features]), columns=features, index=train_df.index)
        X_test_clean = pd.DataFrame(imputer.transform(test_df[features]), columns=features, index=test_df.index)
        logging.debug(f"[{target}] X_train_clean.shape={X_train_clean.shape}, X_test_clean.shape={X_test_clean.shape}")

        # --- Fit residual model ---
        ml_model = None
        res_pred = np.zeros(len(test_df))
        model_key = residual_model.lower()

        if model_key in ["xgb", "lgbm", "hgb"]:
            logging.info(f"[{target}] Fitting residual model: {residual_model.upper()}")

            # --- Define parameter grids ---
            if model_key == "xgb":
                ml_model = XGBRegressor(
                    random_state=42, n_jobs=-1, verbosity=0
                )
                param_grid = {
                    "n_estimators": [200, 500, 1000],
                    "max_depth": [3, 5, 7],
                    "learning_rate": [0.01, 0.05, 0.1],
                    "subsample": [0.7, 0.9, 1.0],
                    "colsample_bytree": [0.7, 0.9, 1.0],
                    "reg_lambda": [0, 1, 5],
                    "reg_alpha": [0, 0.1, 1],
                }

            elif model_key == "lgbm":
                ml_model = LGBMRegressor(
                    random_state=42, n_jobs=-1
                )
                param_grid = {
                    "n_estimators": [200, 500, 1000],
                    "learning_rate": [0.01, 0.05, 0.1],
                    "num_leaves": [31, 63, 127],
                    "max_depth": [-1, 5, 10],
                    "min_child_samples": [20, 50, 100],
                    "subsample": [0.7, 0.9, 1.0],
                    "colsample_bytree": [0.7, 0.9, 1.0],
                    "reg_alpha": [0, 0.5, 1.0],
                    "reg_lambda": [0, 1, 5],
                }

            else:  # hgb
                ml_model = HistGradientBoostingRegressor(
                    early_stopping=True, random_state=42
                )
                param_grid = {
                    "max_iter": [200, 500, 1000],
                    "learning_rate": [0.01, 0.05, 0.1],
                    "max_depth": [3, 5, None],
                    "min_samples_leaf": [10, 30, 100],
                    "l2_regularization": [0, 1, 10],
                    "max_bins": [127, 255],
                }

            ml_model.fit(X_train_clean.loc[residuals_clipped.index], residuals_clipped)
            res_pred = ml_model.predict(X_test_clean.reindex(columns=X_train_clean.columns, fill_value=0.0))
            logging.debug(f"[{target}] Residual model predictions length={len(res_pred)}")

        elif model_key=="nbeats":
            logging.info(f"[{target}] Fitting N-BEATS residual model")
            from .nbeats_model import NBeatsModel
            scaler_X, scaler_y = StandardScaler(), StandardScaler()
            X_scaled = scaler_X.fit_transform(X_train_clean)
            y_scaled = scaler_y.fit_transform(residuals_clipped.values.reshape(-1,1))
            adj_lookback = min(LOOKBACK, len(X_scaled), len(test_df))
            X_seq, y_seq = _to_sequences(X_scaled, y_scaled, lookback=adj_lookback)
            logging.debug(f"[{target}] N-BEATS sequences: X_seq={X_seq.shape}, y_seq={y_seq.shape}, X_seq type={type(X_seq)}, y_seq type={type(y_seq)}")
            
            # Additional validation for N-BEATS
            if X_seq.size > 0 and (len(X_seq.shape) < 3 or X_seq.shape[1] is None or X_seq.shape[2] is None):
                logging.error(f"Invalid sequence shape for N-BEATS: {X_seq.shape}")
                ml_model = None
            elif X_seq.size>0:
                ml_model = NBeatsModel(
                    lookback=adj_lookback,
                    forecast_horizon=1,
                    num_blocks=3,
                    units=256,
                    thetas_dim=4,
                    num_hidden_layers=3,
                    dropout_rate=0.1
                )
                ml_model.fit(X_seq, y_seq)
                logging.debug(f"[{target}] N-BEATS trained")
            else:
                logging.warning(f"[{target}] No sequences generated for N-BEATS, using fallback")
                ml_model = None

            if ml_model is not None:
                X_test_scaled = scaler_X.transform(X_test_clean)
                combined_X = np.vstack([X_scaled[-adj_lookback:], X_test_scaled])
                combined_y = np.vstack([y_scaled[-adj_lookback:], np.zeros((len(X_test_scaled),1))])
                X_test_seq, _ = _to_sequences(combined_X, combined_y, lookback=adj_lookback)
                if X_test_seq.size>0:
                    preds_scaled = ml_model.predict(X_test_seq)
                    if len(preds_scaled)<len(test_df):
                        preds_scaled = np.pad(preds_scaled,(0,len(test_df)-len(preds_scaled)),constant_values=preds_scaled[-1] if len(preds_scaled)>0 else 0.0)
                    res_pred = scaler_y.inverse_transform(preds_scaled.reshape(-1,1)).flatten()
                logging.debug(f"[{target}] N-BEATS residual predictions length={len(res_pred)}")

        elif model_key=="tcn":
            logging.info(f"[{target}] Fitting TCN residual model")
            from .tcn_model import TCNModel
            scaler_X, scaler_y = StandardScaler(), StandardScaler()
            X_scaled = scaler_X.fit_transform(X_train_clean)
            y_scaled = scaler_y.fit_transform(residuals_clipped.values.reshape(-1,1))
            adj_lookback = min(LOOKBACK, len(X_scaled), len(test_df))
            X_seq, y_seq = _to_sequences(X_scaled, y_scaled, lookback=adj_lookback)
            logging.debug(f"[{target}] TCN sequences: X_seq={X_seq.shape}, y_seq={y_seq.shape}, X_seq type={type(X_seq)}, y_seq type={type(y_seq)}")
            
            # Additional validation for TCN
            if X_seq.size > 0 and (len(X_seq.shape) < 3 or X_seq.shape[1] is None or X_seq.shape[2] is None):
                logging.error(f"Invalid sequence shape for TCN: {X_seq.shape}")
                ml_model = None
            elif X_seq.size>0:
                ml_model = TCNModel(
                    lookback=adj_lookback,
                    forecast_horizon=1,
                    num_filters=64,
                    kernel_size=3,
                    num_blocks=3,
                    dropout_rate=0.2
                )
                ml_model.fit(X_seq, y_seq)
                logging.debug(f"[{target}] TCN trained")
            else:
                logging.warning(f"[{target}] No sequences generated for TCN, using fallback")
                ml_model = None

            if ml_model is not None:
                X_test_scaled = scaler_X.transform(X_test_clean)
                combined_X = np.vstack([X_scaled[-adj_lookback:], X_test_scaled])
                combined_y = np.vstack([y_scaled[-adj_lookback:], np.zeros((len(X_test_scaled),1))])
                X_test_seq, _ = _to_sequences(combined_X, combined_y, lookback=adj_lookback)
                if X_test_seq.size>0:
                    preds_scaled = ml_model.predict(X_test_seq)
                    if len(preds_scaled)<len(test_df):
                        preds_scaled = np.pad(preds_scaled,(0,len(test_df)-len(preds_scaled)),constant_values=preds_scaled[-1] if len(preds_scaled)>0 else 0.0)
                    res_pred = scaler_y.inverse_transform(preds_scaled.reshape(-1,1)).flatten()
                logging.debug(f"[{target}] TCN residual predictions length={len(res_pred)}")

        elif model_key=="lstm":
            logging.info(f"[{target}] Fitting LSTM residual model")
            from tensorflow.keras.layers import Input
            scaler_X, scaler_y = MinMaxScaler(), MinMaxScaler()
            X_scaled = scaler_X.fit_transform(X_train_clean)
            y_scaled = scaler_y.fit_transform(residuals_clipped.values.reshape(-1,1))
            adj_lookback = min(LOOKBACK, len(X_scaled), len(test_df))
            X_seq, y_seq = _to_sequences(X_scaled, y_scaled, lookback=adj_lookback)
            logging.debug(f"[{target}] ===== HYBRID LSTM SEQUENCE DEBUG =====")
            logging.debug(f"[{target}] X_scaled shape: {X_scaled.shape}, dtype: {X_scaled.dtype}")
            logging.debug(f"[{target}] y_scaled shape: {y_scaled.shape}, dtype: {y_scaled.dtype}")
            logging.debug(f"[{target}] adj_lookback: {adj_lookback}")
            logging.debug(f"[{target}] LSTM sequences: X_seq={X_seq.shape}, y_seq={y_seq.shape}")
            logging.debug(f"[{target}] X_seq type: {type(X_seq)}, y_seq type: {type(y_seq)}")
            if X_seq.size > 0:
                logging.debug(f"[{target}] X_seq has NaN: {np.isnan(X_seq).any()}")
                logging.debug(f"[{target}] y_seq has NaN: {np.isnan(y_seq).any()}")
            logging.debug(f"[{target}] ======================================")
            if X_seq.size>0:
                # Validate input shape
                if len(X_seq.shape) < 3 or X_seq.shape[1] is None or X_seq.shape[2] is None:
                    logging.error(f"Invalid input shape for hybrid LSTM: {X_seq.shape}")
                    ml_model = None
                else:
                    ml_model = Sequential([
                        LSTM(64, activation="tanh", input_shape=(X_seq.shape[1], X_seq.shape[2])),
                        Dense(32, activation="relu"),
                        Dense(1)
                    ])
                    ml_model.compile(optimizer="adam", loss="mse")
                    ml_model.fit(X_seq, y_seq, epochs=LSTM_EPOCHS, batch_size=LSTM_BATCH, verbose=0)
                    logging.debug(f"[{target}] LSTM trained")
            else:
                logging.warning(f"[{target}] No sequences generated for LSTM, using fallback")
                ml_model = None

            if ml_model is not None:
                X_test_scaled = scaler_X.transform(X_test_clean)
                combined_X = np.vstack([X_scaled[-adj_lookback:], X_test_scaled])
                combined_y = np.vstack([y_scaled[-adj_lookback:], np.zeros((len(X_test_scaled),1))])
                X_test_seq, _ = _to_sequences(combined_X, combined_y, lookback=adj_lookback)
                if X_test_seq.size>0:
                    preds_scaled = ml_model.predict(X_test_seq, verbose=0).flatten()
                    if len(preds_scaled)<len(test_df):
                        preds_scaled = np.pad(preds_scaled,(0,len(test_df)-len(preds_scaled)),constant_values=preds_scaled[-1] if len(preds_scaled)>0 else 0.0)
                    res_pred = scaler_y.inverse_transform(preds_scaled.reshape(-1,1)).flatten()
                logging.debug(f"[{target}] LSTM residual predictions length={len(res_pred)}")

        # --- Safe series for predictions ---
        res_pred = safe_series(res_pred, test_df.index)
        sarimax_pred = safe_series(
            sarimax.get_forecast(steps=len(test_df), exog=exog_test if exog_test is not None else None).predicted_mean,
            test_df.index
        )
        hybrid_preds = safe_series(sarimax_pred.values + res_pred.values, test_df.index)
        logging.debug(f"[{target}] Hybrid predictions length={len(hybrid_preds)}")

        # --- Metrics computation ---
        y_true_clean = safe_series(test_df[target], hybrid_preds.index, fill=0.0)
        y_arr, p_arr = np.nan_to_num(y_true_clean.values, nan=0.0,posinf=0.0,neginf=0.0), np.nan_to_num(hybrid_preds.values, nan=0.0,posinf=0.0,neginf=0.0)
        
        # Ensure both arrays have the same length
        min_len = min(len(y_arr), len(p_arr))
        y_arr = y_arr[:min_len]
        p_arr = p_arr[:min_len]
        
        metrics = evaluate_model(y_arr, p_arr) or {}
        try:
            metrics.update({
                "mae": float(np.mean(np.abs(y_arr-p_arr))),
                "rmse": float(np.sqrt(np.mean((y_arr-p_arr)**2))),
                "corr": float(np.corrcoef(y_arr,p_arr)[0,1]) if np.std(y_arr)>1e-8 and np.std(p_arr)>1e-8 else 0.0,
                "r2": float(1.0 - np.sum((y_arr-p_arr)**2)/np.sum((y_arr-np.mean(y_arr))**2)) if np.sum((y_arr-np.mean(y_arr))**2)>1e-12 else 0.0,
                "mape": float(np.mean(np.abs((y_arr[y_arr!=0]-p_arr[y_arr!=0])/y_arr[y_arr!=0]))*100) if np.any(y_arr!=0) else 0.0
            })
        except Exception as e:
            logging.error(f"[{target}] Metrics computation failed: {e}", exc_info=True)
            metrics = {k:0.0 for k in ["r2","mae","rmse","corr","mape"]}
        logging.debug(f"[{target}] Metrics: {metrics}")

        # --- Metadata ---
        metadata = {
            "sarimax": sarimax,
            "residual_model": ml_model,
            "residual_mae": float(np.nanmean(np.abs(residuals))) if np.isfinite(np.nanmean(np.abs(residuals))) else 0.0,
            "metrics": metrics,
            "base_preds": {
                "sarimax": sarimax_pred,
                "residual": res_pred,
                "hybrid": hybrid_preds
            }
        }

        logging.info(f"[{target}] Hybrid model run completed successfully.")
        return ml_model, hybrid_preds, metadata

    except Exception as e:
        logging.error(f"[{target}] Hybrid model failed: {e}", exc_info=True)
        fallback_preds = pd.Series(np.zeros(len(test_df)), index=test_df.index)
        return None, fallback_preds, {
            "metrics": {k:0.0 for k in ["r2","mae","rmse","corr","mape"]},
            "base_preds": {"hybrid": fallback_preds}
        }









