from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.impute import SimpleImputer
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Input
import logging
import os

# Force CPU usage to avoid MPS GPU issues
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_DISABLE_MKL'] = '1'

# Explicitly disable GPU in TensorFlow
import tensorflow as tf
tf.config.set_visible_devices([], 'GPU')

from ..config import LOOKBACK, LSTM_BATCH, LSTM_EPOCHS

logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')


def run_lstm(
    train_X: pd.DataFrame,
    test_X: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    features: list[str],
    target: str,
    base_preds: dict | None = None
):
    """
    Robust LSTM with error handling and safe fallback predictions.
    Returns: (trained_model, predictions, metadata)
    """
    # Create DataFrames with target column for compatibility
    train_df = train_X.copy()
    train_df[target] = y_train
    test_df = test_X.copy()
    test_df[target] = y_test
    
    metadata = {"used_features": features, "note": "success", "base_preds": {}}

    # ----------------- VALIDATION -----------------
    if target not in train_df.columns or target not in test_df.columns:
        logging.error(f"Target '{target}' missing from train or test data")
        mean_val = float(train_df[target].mean()) if target in train_df.columns else 0.0
        metadata["note"] = "target_missing"
        metadata["base_preds"]["lstm"] = pd.Series(np.full(len(test_df), mean_val), index=test_df.index)
        return None, np.full(len(test_df), mean_val), metadata

    if train_df[target].nunique() <= 1 or train_df[target].isna().all():
        logging.warning(f"Target '{target}' is constant or all NaN. Using mean forecast.")
        mean_val = float(train_df[target].mean()) if train_df[target].nunique() > 0 else 0.0
        metadata["note"] = "constant_or_empty_target"
        metadata["base_preds"]["lstm"] = pd.Series(np.full(len(test_df), mean_val), index=test_df.index)
        return None, np.full(len(test_df), mean_val), metadata

    available_features = [f for f in features if f in train_df.columns and f in test_df.columns]
    if not available_features:
        logging.error(f"No usable features found for {target}. Falling back to mean forecast.")
        mean_val = float(train_df[target].mean())
        metadata["note"] = "no_features"
        metadata["base_preds"]["lstm"] = pd.Series(np.full(len(test_df), mean_val), index=test_df.index)
        return None, np.full(len(test_df), mean_val), metadata

    train_df = train_df.copy().sort_index()
    test_df = test_df.copy().sort_index()

    # ----------------- IMPUTATION -----------------
    imputer = SimpleImputer(strategy="mean")
    X_train_raw = pd.DataFrame(imputer.fit_transform(train_df[available_features]),
                               columns=available_features, index=train_df.index)
    X_test_raw = pd.DataFrame(imputer.transform(test_df[available_features]),
                              columns=available_features, index=test_df.index)

    y_train_raw = train_df[target].replace([np.inf, -np.inf], np.nan).fillna(train_df[target].mean())
    y_test_raw = test_df[target].replace([np.inf, -np.inf], np.nan).fillna(train_df[target].mean())

    if len(X_train_raw) < 5 or y_train_raw.isna().all():
        logging.warning(f"Training set too small or invalid for {target}. Using mean forecast.")
        mean_val = float(y_train_raw.mean())
        metadata["note"] = "insufficient_training_data"
        metadata["base_preds"]["lstm"] = pd.Series(np.full(len(test_df), mean_val), index=test_df.index)
        return None, np.full(len(test_df), mean_val), metadata

    # ----------------- SCALING -----------------
    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()
    X_train_scaled = scaler_X.fit_transform(X_train_raw)
    y_train_scaled = scaler_y.fit_transform(y_train_raw.values.reshape(-1, 1))
    X_test_scaled = scaler_X.transform(X_test_raw)

    # ----------------- SEQUENCE CREATION -----------------
    lookback = min(LOOKBACK, len(X_train_scaled))

    def to_sequences(X, y, lb=lookback):
        Xs, ys = [], []
        for i in range(lb, len(X)):
            Xs.append(X[i - lb:i, :])
            ys.append(y[i, 0])
        return np.array(Xs), np.array(ys)

    Xs_train, ys_train = to_sequences(X_train_scaled, y_train_scaled)
    
    # Ensure proper data types to prevent corruption
    Xs_train = Xs_train.astype(np.float32)
    ys_train = ys_train.astype(np.float32)
    
    # Debug logging for sequence shapes
    logging.debug(f"[{target}] Xs_train shape: {Xs_train.shape}, ys_train shape: {ys_train.shape}")
    logging.debug(f"[{target}] Xs_train dtype: {Xs_train.dtype}, ys_train dtype: {ys_train.dtype}")

    # Add small noise if constant series
    if np.std(ys_train) < 1e-8:
        logging.warning(f"{target}: adding small noise to constant target series to prevent NaNs")
        ys_train += np.random.normal(0, 1e-6, size=ys_train.shape)

    combined_X = np.concatenate([X_train_scaled[-lookback:], X_test_scaled], axis=0)
    combined_y = np.concatenate([y_train_scaled[-lookback:], np.zeros((len(X_test_scaled), 1))], axis=0)
    Xs_test, _ = to_sequences(combined_X, combined_y)

    if Xs_train.size == 0 or Xs_test.size == 0:
        logging.error(f"Empty sequences for {target}. Using mean forecast.")
        mean_val = float(y_train_raw.mean())
        metadata["note"] = "empty_sequences"
        metadata["base_preds"]["lstm"] = pd.Series(np.full(len(test_df), mean_val), index=test_df.index)
        return None, np.full(len(test_df), mean_val), metadata
    
    # Additional validation for sequence shapes
    if len(Xs_train.shape) != 3 or Xs_train.shape[1] <= 0 or Xs_train.shape[2] <= 0:
        logging.error(f"Invalid sequence shape for {target}: {Xs_train.shape}. Using mean forecast.")
        mean_val = float(y_train_raw.mean())
        metadata["note"] = "invalid_sequence_shape"
        metadata["base_preds"]["lstm"] = pd.Series(np.full(len(test_df), mean_val), index=test_df.index)
        return None, np.full(len(test_df), mean_val), metadata

    # ----------------- BUILD AND TRAIN LSTM -----------------
    try:
        # Validate input shape and ensure it's properly defined
        if len(Xs_train.shape) < 3:
            raise ValueError(f"Invalid input shape for LSTM: {Xs_train.shape}")
        
        # Ensure all dimensions are defined
        if Xs_train.shape[1] is None or Xs_train.shape[2] is None:
            logging.error(f"Undefined dimensions in LSTM input: {Xs_train.shape}")
            raise ValueError(f"Undefined dimensions in LSTM input: {Xs_train.shape}")
        
        # Additional validation for valid dimensions
        if Xs_train.shape[1] <= 0 or Xs_train.shape[2] <= 0:
            logging.error(f"Invalid dimensions in LSTM input: {Xs_train.shape}")
            raise ValueError(f"Invalid dimensions in LSTM input: {Xs_train.shape}")
        
        logging.debug(f"[{target}] LSTM input shape validated: {Xs_train.shape}")
        
        units = min(192, max(48, Xs_train.shape[0] // 3))
        model = Sequential([
            LSTM(units, activation='tanh', input_shape=(Xs_train.shape[1], Xs_train.shape[2]), return_sequences=True),
            LSTM(units // 2, activation='tanh', return_sequences=False),
            Dense(units // 2, activation='relu'),
            Dense(units // 4, activation='relu'),
            Dense(1)
        ])
        model.compile(optimizer='adam', loss='mse')
        model.fit(Xs_train, ys_train, epochs=LSTM_EPOCHS, batch_size=LSTM_BATCH, verbose=0)
        
        # Store feature information on the model for prediction
        model.feature_names = available_features
        model.scaler_y = scaler_y
    except Exception as e:
        logging.error(f"LSTM training failed for {target}: {e}")
        mean_val = float(y_train_raw.mean())
        metadata["note"] = "training_failed"
        metadata["base_preds"]["lstm"] = pd.Series(np.full(len(test_df), mean_val), index=test_df.index)
        return None, np.full(len(test_df), mean_val), metadata

    # ----------------- PREDICTION -----------------
    try:
        preds_scaled = model.predict(Xs_test, verbose=0).flatten()
        last_val = preds_scaled[-1] if len(preds_scaled) > 0 else float(y_train_raw.mean())
        if len(preds_scaled) < len(test_df):
            preds_scaled = np.pad(preds_scaled, (0, len(test_df) - len(preds_scaled)), constant_values=last_val)
        preds = scaler_y.inverse_transform(preds_scaled[:len(test_df)].reshape(-1, 1)).flatten()
    except Exception as e:
        logging.error(f"LSTM prediction failed for {target}: {e}")
        preds = np.full(len(test_df), float(y_train_raw.mean()))
        metadata["note"] = "prediction_failed"

    preds = np.nan_to_num(preds, nan=float(y_train_raw.mean()))
    metadata["base_preds"]["lstm"] = pd.Series(preds, index=test_df.index)
    
    # CRITICAL FIX: Store scalers and features in the model for forecasting
    if model is not None:
        model.scaler_X = scaler_X
        model.scaler_y = scaler_y
        model.used_features = features
        model.metadata = metadata
        logging.debug(f"[{target}] Stored scalers and features in LSTM model for forecasting")
    
    logging.info(f"[{target}] LSTM model trained and predictions ready.")
    logging.debug(
    f"[{target}] best_preds length={len(metadata['base_preds']['lstm'])}, "
    f"values={metadata['base_preds']['lstm'].head(10).tolist()}, "
    f"note={metadata['note']}, "
    f"used_features={metadata['used_features']}"
    )


    return model, preds, metadata


class LSTMWrapper:
    """Wrapper class for LSTM model with custom predict method."""
    
    def __init__(self, model, scaler_X=None, scaler_y=None):
        self.model = model
        self.scaler_X = scaler_X
        self.scaler_y = scaler_y
    
    def predict(self, X):
        """Make predictions with the LSTM model."""
        if self.model is None:
            raise ValueError("Model must be fitted before making predictions")
        
        # Convert to numpy array if needed
        if hasattr(X, 'values'):
            X = X.values
        
        # Ensure X is 3D for LSTM
        if len(X.shape) == 2:
            X = X.reshape(1, X.shape[0], X.shape[1])
        elif len(X.shape) == 1:
            X = X.reshape(1, 1, X.shape[0])
        
        # Scale the input if scaler exists
        if self.scaler_X is not None:
            X_reshaped = X.reshape(-1, X.shape[-1])
            X_scaled = self.scaler_X.transform(X_reshaped)
            X_scaled = X_scaled.reshape(X.shape)
        else:
            X_scaled = X
        
        # Make predictions
        try:
            preds_scaled = self.model.predict(X_scaled, verbose=0)
        except Exception as e:
            # Fallback to 2D prediction
            X_2d = X_scaled.reshape(X_scaled.shape[0], -1)
            preds_scaled = self.model.predict(X_2d, verbose=0)
        
        # Inverse scale if scaler exists
        if self.scaler_y is not None:
            preds = self.scaler_y.inverse_transform(preds_scaled)
        else:
            preds = preds_scaled
        
        return preds.flatten()
