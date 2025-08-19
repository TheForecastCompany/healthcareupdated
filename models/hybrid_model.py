from __future__ import annotations
import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import MinMaxScaler
from sklearn.impute import SimpleImputer
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from statsmodels.tsa.statespace.sarimax import SARIMAX
from pmdarima import auto_arima
import logging

from ..config import FREQ, LOOKBACK, LSTM_BATCH, LSTM_EPOCHS
from ..utils.metrics import evaluate_model
from ._sarimax_cache import sarimax_params_cache

# Set up logging
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')

def _seasonal_period_from_freq(freq: str) -> int:
    f = (freq or "").upper()
    if f.startswith("W"): return 52
    if f.startswith("M"): return 12
    if f.startswith("D"): return 7
    return 1


def _safe_exog_for_sarimax(df: pd.DataFrame, features: list[str]) -> pd.DataFrame | None:
    if not features:
        logging.warning("No features provided for SARIMAX exogenous variables")
        return None
    exog_cols = [c for c in features if c.startswith("exog_") or "holiday" in c.lower() or "trend" in c.lower()]
    if not exog_cols:
        logging.warning("No valid exogenous columns found (exog_*, holiday, trend)")
        return None
    ex = df.reindex(columns=exog_cols)
    if ex.empty:
        logging.error("Exogenous DataFrame is empty after reindexing")
        return None
    imputer = SimpleImputer(strategy='mean')
    ex = pd.DataFrame(imputer.fit_transform(ex), columns=ex.columns, index=ex.index)
    return ex


def _build_lstm_residual_model(X_train: np.ndarray, y_train: np.ndarray) -> Sequential:
    if X_train.ndim != 3 or X_train.shape[1] < 1 or X_train.shape[2] < 1:
        logging.error(f"Invalid LSTM input shape: {X_train.shape}")
        raise ValueError("X_train must be 3D with shape (samples, timesteps, features)")
    model = Sequential([
        LSTM(64, activation='tanh', input_shape=(X_train.shape[1], X_train.shape[2])),
        Dense(32, activation='relu'),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')
    try:
        model.fit(X_train, y_train, epochs=LSTM_EPOCHS, batch_size=LSTM_BATCH, verbose=0)
        logging.debug(f"LSTM model trained with input shape: {X_train.shape}")
    except Exception as e:
        logging.error(f"LSTM training failed: {e}")
        raise
    return model


def _to_sequences(X: np.ndarray, y: np.ndarray, lookback: int = LOOKBACK):
    if lookback < 1 or len(X) < lookback:
        logging.error(f"Invalid lookback ({lookback}) for data length {len(X)}")
        return np.array([]), np.array([])
    Xs, ys = [], []
    for i in range(lookback, len(X)):
        Xs.append(X[i - lookback:i, :])
        ys.append(y[i, 0])
    Xs = np.array(Xs)
    ys = np.array(ys)
    if Xs.size == 0:
        logging.warning("No sequences generated; returning empty arrays")
        return np.array([]), np.array([])
    logging.debug(f"Generated sequences: Xs shape={Xs.shape}, ys shape={ys.shape}")
    return Xs, ys


def run_hybrid_model(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    features: list[str],
    target: str,
    residual_model: str = "hgb"  # Changed to "hgb" (HistGradientBoosting) as default
):
    if not isinstance(train_df, pd.DataFrame) or not isinstance(test_df, pd.DataFrame):
        logging.error(f"Invalid input types: train_df={type(train_df)}, test_df={type(test_df)}")
        raise ValueError("train_df and test_df must be pandas DataFrames")

    m = _seasonal_period_from_freq(FREQ)
    logging.debug(f"Seasonal period for {FREQ}: {m}")

    # Ensure indices are aligned
    train_df = train_df.copy().reindex(index=train_df.index.sort_values())
    test_df = test_df.copy().reindex(index=test_df.index.sort_values())

    # SARIMAX exogenous
    exog_train = _safe_exog_for_sarimax(train_df, features)
    exog_test = _safe_exog_for_sarimax(test_df, features)
    if exog_train is not None and exog_test is not None:
        missing_cols = set(exog_train.columns) - set(exog_test.columns)
        if missing_cols:
            logging.error(f"Exogenous columns mismatch: {missing_cols} missing in test_df")
            raise ValueError(f"Exogenous columns mismatch: {missing_cols}")

    y_train = train_df[target]
    y_train_na = y_train.dropna()
    if exog_train is not None:
        exog_train = exog_train.loc[y_train_na.index]
    if len(y_train_na) < 3:
        logging.warning(f"Insufficient training data for {target}: {len(y_train_na)} samples")
        order, seasonal_order = (1, 0, 0), (0, 0, 0, 0)
    elif target in sarimax_params_cache:
        order, seasonal_order = sarimax_params_cache[target]
    else:
        try:
            ts_auto = auto_arima(
                y_train_na,
                X=exog_train if exog_train is not None else None,
                seasonal=m > 1 and len(y_train_na) >= 2 * m,
                m=m if m > 1 else 1,
                max_p=2, max_q=2, max_d=1,
                max_P=1, max_Q=1, max_D=1,
                suppress_warnings=True,
                stepwise=True,
                error_action="ignore",
            )
            order = ts_auto.order
            seasonal_order = ts_auto.seasonal_order if getattr(ts_auto, "seasonal", False) else (0, 0, 0, 0)
            sarimax_params_cache[target] = (order, seasonal_order)
            logging.debug(f"SARIMAX parameters for {target}: order={order}, seasonal_order={seasonal_order}")
        except Exception as e:
            logging.error(f"Auto-ARIMA failed for {target}: {e}")
            order, seasonal_order = (1, 0, 0), (0, 0, 0, 0)

    # Fit SARIMAX
    try:
        sarimax = SARIMAX(
            endog=y_train_na,
            exog=exog_train if exog_train is not None else None,
            order=order,
            seasonal_order=seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False
        ).fit(disp=False)
        logging.debug(f"SARIMAX model fitted for {target}")
    except Exception as e:
        logging.error(f"SARIMAX fitting failed for {target}: {e}")
        sarimax = None
        sarimax_fitted = pd.Series(np.full(len(train_df), float(y_train.mean())), index=train_df.index)
        sarimax_pred = pd.Series(np.full(len(test_df), float(y_train.mean())), index=test_df.index)
        res_pred = pd.Series(np.full(len(test_df), 0.0), index=test_df.index)
        hybrid_preds = sarimax_pred + res_pred
        metrics = evaluate_model(test_df[target], hybrid_preds)
        return {"ml_model": None, "sarimax": None, "residual_mae": 0.0, "residual_scale": 1.0}, hybrid_preds, test_df[target], metrics

    # In-sample SARIMAX prediction
    sarimax_fitted = pd.Series(
        sarimax.fittedvalues.reindex(train_df.index).fillna(method="ffill").fillna(method="bfill"),
        index=train_df.index
    )
    residuals = (train_df[target] - sarimax_fitted).fillna(0.0)
    imputer = SimpleImputer(strategy='mean')
    X_train_clean = pd.DataFrame(imputer.fit_transform(train_df[features]), columns=features, index=train_df.index)
    X_test_clean = pd.DataFrame(imputer.transform(test_df[features]), columns=features, index=test_df.index)

    # === Fit residual model ===
    try:
        if residual_model.lower() == "xgb":
            ml_model = XGBRegressor(
                n_estimators=400,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.9,
                colsample_bytree=0.9,
                random_state=42,
                n_jobs=-1
            )
            ml_model.fit(X_train_clean, residuals)
            res_pred = pd.Series(ml_model.predict(X_test_clean), index=test_df.index)
            logging.debug(f"XGBoost residual model trained for {target}")

        elif residual_model.lower() == "lgbm":
            ml_model = LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=63, random_state=42)
            ml_model.fit(X_train_clean, residuals)
            if hasattr(ml_model, "feature_names_in_"):
                X_test_clean = X_test_clean.reindex(columns=ml_model.feature_names_in_, fill_value=0.0)
            res_pred = pd.Series(ml_model.predict(X_test_clean), index=test_df.index)
            logging.debug(f"LightGBM residual model trained for {target}")

        elif residual_model.lower() == "hgb":
            ml_model = HistGradientBoostingRegressor(random_state=42)
            ml_model.fit(X_train_clean, residuals)
            res_pred = pd.Series(ml_model.predict(X_test_clean), index=test_df.index)
            logging.debug(f"HistGradientBoosting residual model trained for {target}")

        elif residual_model.lower() == "lstm":
            # --- scale features & residuals ---
            scaler_X = MinMaxScaler()
            scaler_y = MinMaxScaler()
            X_scaled = scaler_X.fit_transform(X_train_clean)
            y_scaled = scaler_y.fit_transform(residuals.values.reshape(-1, 1))

            # --- adjust lookback ---
            adj_lookback = min(LOOKBACK, len(X_scaled), len(test_df))
            if adj_lookback < 1:
                logging.error(f"Invalid lookback for LSTM: {adj_lookback}")
                raise ValueError("Not enough data for LSTM residual model")

            # Train sequences
            X_seq, y_seq = _to_sequences(X_scaled, y_scaled, lookback=adj_lookback)
            if X_seq.size == 0:
                logging.error(f"No valid sequences for LSTM training for {target}")
                res_pred = pd.Series(np.full(len(test_df), float(residuals.mean())), index=test_df.index)
            else:
                ml_model = _build_lstm_residual_model(X_seq, y_seq)

                # Test sequences
                X_test_scaled = scaler_X.transform(X_test_clean)
                combined_X = np.vstack([X_scaled[-adj_lookback:], X_test_scaled])
                combined_y = np.vstack([y_scaled[-adj_lookback:], np.zeros((len(X_test_scaled), 1))])
                X_test_seq, _ = _to_sequences(combined_X, combined_y, lookback=adj_lookback)

                if X_test_seq.size == 0:
                    logging.error(f"No valid test sequences for LSTM prediction for {target}")
                    res_pred = pd.Series(np.full(len(test_df), float(residuals.mean())), index=test_df.index)
                else:
                    preds_scaled = ml_model.predict(X_test_seq, verbose=0).flatten()
                    if len(preds_scaled) < len(test_df):
                        last_val = preds_scaled[-1] if len(preds_scaled) > 0 else float(residuals.mean())
                        preds_scaled = np.pad(preds_scaled, (0, len(test_df) - len(preds_scaled)), constant_values=last_val)
                    res_pred = pd.Series(
                        scaler_y.inverse_transform(preds_scaled.reshape(-1, 1)).flatten(),
                        index=test_df.index
                    )
                    logging.debug(f"LSTM predictions shape for {target}: {res_pred.shape}")

        else:
            logging.error(f"Invalid residual_model: {residual_model}")
            raise ValueError("residual_model must be 'xgb', 'lgbm', 'hgb', or 'lstm'")

    except Exception as e:
        logging.error(f"Residual model training/prediction failed for {target}: {e}")
        ml_model = None
        res_pred = pd.Series(np.full(len(test_df), float(residuals.mean())), index=test_df.index)

    # Clip residuals
    clip_bound = 5.0 * max(residuals.abs().mean(), 1.0)
    res_pred = res_pred.clip(lower=-clip_bound, upper=clip_bound)

    # Hybrid forecast
    try:
        sarimax_forecast = sarimax.get_forecast(
            steps=len(test_df),
            exog=exog_test if exog_test is not None else None
        )
        sarimax_pred = pd.Series(sarimax_forecast.predicted_mean, index=test_df.index)
        logging.debug(f"SARIMAX forecast shape for {target}: {sarimax_pred.shape}")
    except Exception as e:
        logging.error(f"SARIMAX forecasting failed for {target}: {e}")
        sarimax_pred = pd.Series(np.full(len(test_df), float(y_train.mean())), index=test_df.index)

    hybrid_preds = sarimax_pred + res_pred
    metrics = evaluate_model(test_df[target], hybrid_preds)
    return {
        "ml_model": ml_model,
        "sarimax": sarimax,
        "residual_mae": residuals.abs().mean(),
        "residual_scale": 1.0
    }, hybrid_preds, test_df[target], metrics