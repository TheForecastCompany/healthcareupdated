from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.impute import SimpleImputer
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Input
import logging

from ..config import LOOKBACK, LSTM_BATCH, LSTM_EPOCHS

# Set up logging
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')

def run_lstm(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    features: list[str],
    target: str,
    train_X_lstm: np.ndarray | None = None,
    test_X_lstm: np.ndarray | None = None
):
    """Multivariate LSTM using feature columns to predict target one step ahead with robust safeguards."""
    
    # Validate inputs
    if not isinstance(train_df, pd.DataFrame) or not isinstance(test_df, pd.DataFrame):
        logging.error(f"Invalid input types: train_df={type(train_df)}, test_df={type(test_df)}")
        raise ValueError("train_df and test_df must be pandas DataFrames")
    if not features:
        logging.error("No features provided for LSTM")
        raise ValueError("LSTM requires feature columns")
    if target not in train_df.columns or target not in test_df.columns:
        logging.error(f"Target {target} not found in train_df or test_df")
        raise ValueError(f"Target {target} not found in train_df or test_df")
    missing_features = [f for f in features if f not in train_df.columns or f not in test_df.columns]
    if missing_features:
        logging.error(f"Features missing in train_df or test_df: {missing_features}")
        raise ValueError(f"Features {missing_features} not found in train_df or test_df")

    # Ensure indices are sorted
    train_df = train_df.copy().reindex(index=train_df.index.sort_values())
    test_df = test_df.copy().reindex(index=test_df.index.sort_values())

    # Clean and impute features and target
    imputer = SimpleImputer(strategy='mean')
    X_train_raw = pd.DataFrame(imputer.fit_transform(train_df[features]), columns=features, index=train_df.index)
    y_train_raw = pd.Series(imputer.fit_transform(train_df[[target]]).flatten(), index=train_df.index, name=target)
    X_test_raw = pd.DataFrame(imputer.transform(test_df[features]), columns=features, index=test_df.index)
    y_test_raw = pd.Series(imputer.transform(test_df[[target]]).flatten(), index=test_df.index, name=target)
    logging.debug(f"X_train_raw shape: {X_train_raw.shape}, y_train_raw shape: {y_train_raw.shape}")
    logging.debug(f"X_test_raw shape: {X_test_raw.shape}, y_test_raw shape: {y_test_raw.shape}")

    # Skip if training data is too small
    if len(X_train_raw) < 5 or y_train_raw.isna().all():
        logging.warning(f"Training set too small or all NaN for {target} ({len(X_train_raw)} rows)")
        mean_value = float(y_train_raw.mean()) if np.isfinite(y_train_raw.mean()) else 0.0
        return None, np.full(len(test_df), mean_value), np.full(len(test_df), mean_value)

    # Use pre-reshaped inputs if provided (e.g., from time_series_cv_predict or run_hybrid_model)
    if train_X_lstm is not None and test_X_lstm is not None:
        Xs_train, ys_train = train_X_lstm, y_train_raw.values
        Xs_test, ys_test = test_X_lstm, y_test_raw.values
        logging.debug(f"Using pre-reshaped inputs: Xs_train shape={Xs_train.shape}, Xs_test shape={Xs_test.shape}")
    else:
        # Scale features and target
        try:
            scaler_X = MinMaxScaler()
            scaler_y = MinMaxScaler()
            X_train = scaler_X.fit_transform(X_train_raw)
            y_train = scaler_y.fit_transform(y_train_raw.values.reshape(-1, 1))
            X_test = scaler_X.transform(X_test_raw)
            y_test = scaler_y.transform(y_test_raw.values.reshape(-1, 1))
            logging.debug(f"Scaled X_train shape: {X_train.shape}, y_train shape: {y_train.shape}")
        except Exception as e:
            logging.error(f"Scaling failed for {target}: {e}")
            mean_value = float(y_train_raw.mean()) if np.isfinite(y_train_raw.mean()) else 0.0
            return None, np.full(len(test_df), mean_value), np.full(len(test_df), mean_value)

        # Dynamically adjust LOOKBACK
        max_lookback = min(len(X_train), len(X_test))
        if max_lookback < 1:
            logging.error("Not enough data for LSTM")
            mean_value = float(y_train_raw.mean()) if np.isfinite(y_train_raw.mean()) else 0.0
            return None, np.full(len(test_df), mean_value), np.full(len(test_df), mean_value)
        adjusted_lookback = min(LOOKBACK, max_lookback)
        logging.debug(f"Using adjusted LOOKBACK = {adjusted_lookback}")

        # Sequence generation
        def to_sequences(X, y, lookback=adjusted_lookback):
            if lookback < 1 or len(X) < lookback:
                logging.error(f"Invalid lookback ({lookback}) for data length {len(X)}")
                return np.array([]), np.array([])
            Xs, ys = [], []
            for i in range(lookback, len(X)):
                Xs.append(X[i - lookback:i, :])
                ys.append(y[i, 0])
            Xs_arr = np.array(Xs)
            ys_arr = np.array(ys)
            if Xs_arr.size == 0 or ys_arr.size == 0:
                logging.warning("Generated sequences are empty")
                return np.array([]), np.array([])
            logging.debug(f"Generated sequences: Xs shape={Xs_arr.shape}, ys shape={ys_arr.shape}")
            return Xs_arr, ys_arr

        try:
            Xs_train, ys_train = to_sequences(X_train, y_train)
            combined_X = np.vstack([X_train[-adjusted_lookback:], X_test])
            combined_y = np.vstack([y_train[-adjusted_lookback:], y_test])
            Xs_test, ys_test = to_sequences(combined_X, combined_y)
        except Exception as e:
            logging.error(f"Sequence generation failed for {target}: {e}")
            mean_value = float(y_train_raw.mean()) if np.isfinite(y_train_raw.mean()) else 0.0
            return None, np.full(len(test_df), mean_value), np.full(len(test_df), mean_value)

    # Validate input shapes
    if Xs_train.size == 0 or Xs_test.size == 0:
        logging.error(f"Empty sequences for {target}: Xs_train shape={Xs_train.shape}, Xs_test shape={Xs_test.shape}")
        mean_value = float(y_train_raw.mean()) if np.isfinite(y_train_raw.mean()) else 0.0
        return None, np.full(len(test_df), mean_value), np.full(len(test_df), mean_value)

    # LSTM model
    try:
        model = Sequential([
            Input(shape=(Xs_train.shape[1], Xs_train.shape[2])),
            LSTM(128, activation='tanh'),
            Dense(64, activation='relu'),
            Dense(1)
        ])
        model.compile(optimizer='adam', loss='mse')
        logging.debug(f"LSTM model input shape: ({Xs_train.shape[1]}, {Xs_train.shape[2]})")
    except Exception as e:
        logging.error(f"LSTM model creation failed for {target}: {e}")
        mean_value = float(y_train_raw.mean()) if np.isfinite(y_train_raw.mean()) else 0.0
        return None, np.full(len(test_df), mean_value), np.full(len(test_df), mean_value)

    # Train if possible
    try:
        if Xs_train.shape[0] > 0:
            model.fit(Xs_train, ys_train, epochs=LSTM_EPOCHS, batch_size=LSTM_BATCH, verbose=0)
            logging.debug(f"LSTM model trained for {target}")
        else:
            logging.warning(f"Xs_train is empty for {target}, skipping training")
            mean_value = float(y_train_raw.mean()) if np.isfinite(y_train_raw.mean()) else 0.0
            return None, np.full(len(test_df), mean_value), np.full(len(test_df), mean_value)
    except Exception as e:
        logging.error(f"LSTM training failed for {target}: {e}")
        mean_value = float(y_train_raw.mean()) if np.isfinite(y_train_raw.mean()) else 0.0
        return None, np.full(len(test_df), mean_value), np.full(len(test_df), mean_value)

    # Predictions if possible
    try:
        if Xs_test.shape[0] > 0:
            preds_scaled = model.predict(Xs_test, verbose=0).flatten()
            if len(preds_scaled) < len(test_df):
                last_val = preds_scaled[-1] if len(preds_scaled) > 0 else float(y_train_raw.mean())
                preds_scaled = np.pad(preds_scaled, (0, len(test_df) - len(preds_scaled)), constant_values=last_val)
            if train_X_lstm is None:  # Only inverse transform if not pre-scaled
                preds = scaler_y.inverse_transform(preds_scaled.reshape(-1, 1)).flatten()
                y_test_inv = scaler_y.inverse_transform(ys_test.reshape(-1, 1)).flatten()
            else:
                preds = preds_scaled
                y_test_inv = ys_test
            logging.debug(f"LSTM predictions shape for {target}: {preds.shape}")
        else:
            logging.warning(f"Xs_test is empty for {target}, returning mean")
            mean_value = float(y_train_raw.mean()) if np.isfinite(y_train_raw.mean()) else 0.0
            preds = np.full(len(test_df), mean_value)
            y_test_inv = np.full(len(test_df), mean_value)
    except Exception as e:
        logging.error(f"LSTM prediction failed for {target}: {e}")
        mean_value = float(y_train_raw.mean()) if np.isfinite(y_train_raw.mean()) else 0.0
        preds = np.full(len(test_df), mean_value)
        y_test_inv = np.full(len(test_df), mean_value)

    preds = np.nan_to_num(preds, nan=float(y_train_raw.mean()))
    y_test_inv = np.nan_to_num(y_test_inv, nan=float(y_train_raw.mean()))
    return model, preds, y_test_inv



