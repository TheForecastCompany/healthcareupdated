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
    model = Sequential([
        LSTM(64, activation='tanh', input_shape=(X_train.shape[1], X_train.shape[2])),
        Dense(32, activation='relu'),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')
    model.fit(X_train, y_train, epochs=LSTM_EPOCHS, batch_size=LSTM_BATCH, verbose=0)
    logging.debug(f"LSTM model trained with input shape: {X_train.shape}")
    return model


def _to_sequences(X: np.ndarray, y: np.ndarray, lookback: int = LOOKBACK):
    if lookback < 1 or len(X) < lookback:
        return np.array([]), np.array([])
    Xs, ys = [], []
    for i in range(lookback, len(X)):
        Xs.append(X[i - lookback:i, :])
        ys.append(y[i, 0])
    return np.array(Xs), np.array(ys)


def run_hybrid_model(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    features: list[str],
    target: str,
    residual_model: str = "hgb"
):
    try:
        train_df = train_df.copy().sort_index()
        test_df = test_df.copy().sort_index()
        m = _seasonal_period_from_freq(FREQ)

        # --- SARIMAX exogenous ---
        exog_train = _safe_exog_for_sarimax(train_df, features)
        exog_test = _safe_exog_for_sarimax(test_df, features)
        if exog_train is not None and exog_test is not None:
            exog_test = exog_test.reindex(columns=exog_train.columns, fill_value=0.0)

        # --- Target & residuals ---
        y_train = train_df[target].copy()
        y_train_na = y_train.dropna()
        if exog_train is not None:
            exog_train = exog_train.loc[y_train_na.index]

        # SARIMAX order
        if len(y_train_na) < 3:
            order, seasonal_order = (1, 0, 0), (0, 0, 0, 0)
        elif target in sarimax_params_cache:
            order, seasonal_order = sarimax_params_cache[target]
        else:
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

        # --- Fit SARIMAX ---
        sarimax = SARIMAX(
            endog=y_train_na,
            exog=exog_train if exog_train is not None else None,
            order=order,
            seasonal_order=seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False
        ).fit(disp=False)

        # --- Residuals ---
        sarimax_fitted = pd.Series(
            sarimax.fittedvalues.reindex(train_df.index).fillna(method="ffill").fillna(method="bfill"),
            index=train_df.index
        )
        residuals = (train_df[target] - sarimax_fitted).fillna(0.0)

        # --- Impute features ---
        imputer = SimpleImputer(strategy='mean')
        X_train_clean = pd.DataFrame(imputer.fit_transform(train_df[features]), columns=features, index=train_df.index)
        X_test_clean = pd.DataFrame(imputer.transform(test_df[features]), columns=features, index=test_df.index)

        logging.debug(f"X_train_clean shape: {X_train_clean.shape}, X_test_clean shape: {X_test_clean.shape}")

        # --- Fit residual model ---
        ml_model = None
        res_pred = pd.Series(np.zeros(len(test_df)), index=test_df.index)
        try:
            if residual_model.lower() == "xgb":
                ml_model = XGBRegressor(n_estimators=400, max_depth=6, learning_rate=0.05,
                                        subsample=0.9, colsample_bytree=0.9, random_state=42, n_jobs=-1)
                ml_model.fit(X_train_clean, residuals)
                res_pred = pd.Series(ml_model.predict(X_test_clean), index=test_df.index)
            elif residual_model.lower() == "lgbm":
                ml_model = LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=63, random_state=42)
                ml_model.fit(X_train_clean, residuals)
                X_test_clean = X_test_clean.reindex(columns=ml_model.feature_name_, fill_value=0.0)
                res_pred = pd.Series(ml_model.predict(X_test_clean), index=test_df.index)
            elif residual_model.lower() == "hgb":
                ml_model = HistGradientBoostingRegressor(random_state=42)
                ml_model.fit(X_train_clean, residuals)
                res_pred = pd.Series(ml_model.predict(X_test_clean), index=test_df.index)
            elif residual_model.lower() == "lstm":
                scaler_X = MinMaxScaler()
                scaler_y = MinMaxScaler()
                X_scaled = scaler_X.fit_transform(X_train_clean)
                y_scaled = scaler_y.fit_transform(residuals.values.reshape(-1, 1))
                adj_lookback = min(LOOKBACK, len(X_scaled), len(test_df))
                X_seq, y_seq = _to_sequences(X_scaled, y_scaled, lookback=adj_lookback)
                if X_seq.size > 0:
                    ml_model = _build_lstm_residual_model(X_seq, y_seq)
                    X_test_scaled = scaler_X.transform(X_test_clean)
                    combined_X = np.vstack([X_scaled[-adj_lookback:], X_test_scaled])
                    combined_y = np.vstack([y_scaled[-adj_lookback:], np.zeros((len(X_test_scaled), 1))])
                    X_test_seq, _ = _to_sequences(combined_X, combined_y, lookback=adj_lookback)
                    if X_test_seq.size > 0:
                        preds_scaled = ml_model.predict(X_test_seq, verbose=0).flatten()
                        preds_scaled = np.pad(preds_scaled, (0, len(test_df) - len(preds_scaled)), 'edge')
                        res_pred = pd.Series(scaler_y.inverse_transform(preds_scaled.reshape(-1, 1)).flatten(), index=test_df.index)
        except Exception as e:
            logging.error(f"Residual model training failed: {e}")
            res_pred = pd.Series(np.full(len(test_df), residuals.mean()), index=test_df.index)

        logging.info(f"Residual model ({residual_model}) trained successfully, predictions ready.")

        # --- SARIMAX forecast ---
        sarimax_pred = pd.Series(
            sarimax.get_forecast(steps=len(test_df), exog=exog_test if exog_test is not None else None).predicted_mean,
            index=test_df.index
        )

        # --- Hybrid prediction ---
        hybrid_preds = sarimax_pred + res_pred

        # --- Metadata & metrics ---
        metadata = {
            "sarimax": sarimax,
            "residual_model": ml_model,
            "residual_mae": residuals.abs().mean(),
            "residual_scale": 1.0,
            "metrics": evaluate_model(test_df[target], hybrid_preds)
        }

        logging.info(f"Hybrid model for target '{target}' ran successfully.")

        return ml_model, hybrid_preds, metadata

    except Exception as e:
        logging.error(f"Hybrid model failed for target '{target}': {e}")
        return None, pd.Series(np.zeros(len(test_df)), index=test_df.index), {}
