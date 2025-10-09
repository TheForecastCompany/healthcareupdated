from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.impute import SimpleImputer
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Dense, Conv1D, Dropout, BatchNormalization,
    Activation, Add, GlobalAveragePooling1D
)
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


class TemporalBlock(tf.keras.layers.Layer):
    """Temporal Convolutional Network block with residual connections."""
    
    def __init__(self, filters, kernel_size, dilation_rate, dropout_rate=0.3, **kwargs):
        super(TemporalBlock, self).__init__(**kwargs)
        self.filters = filters
        self.kernel_size = kernel_size
        self.dilation_rate = dilation_rate
        self.dropout_rate = dropout_rate
        
        # First convolution
        self.conv1 = Conv1D(
            filters=filters,
            kernel_size=kernel_size,
            dilation_rate=dilation_rate,
            padding='causal',
            activation='linear'
        )
        self.bn1 = BatchNormalization()
        self.activation1 = Activation('relu')
        self.dropout1 = Dropout(dropout_rate)
        
        # Second convolution
        self.conv2 = Conv1D(
            filters=filters,
            kernel_size=kernel_size,
            dilation_rate=dilation_rate,
            padding='causal',
            activation='linear'
        )
        self.bn2 = BatchNormalization()
        self.activation2 = Activation('relu')
        self.dropout2 = Dropout(dropout_rate)
        
        # Residual connection
        self.residual_conv = Conv1D(filters=filters, kernel_size=1, padding='same')
        self.residual_bn = BatchNormalization()
        
    def call(self, inputs, training=None):
        # First convolution block
        x = self.conv1(inputs)
        x = self.bn1(x, training=training)
        x = self.activation1(x)
        x = self.dropout1(x, training=training)
        
        # Second convolution block
        x = self.conv2(x)
        x = self.bn2(x, training=training)
        x = self.activation2(x)
        x = self.dropout2(x, training=training)
        
        # Residual connection
        residual = self.residual_conv(inputs)
        residual = self.residual_bn(residual, training=training)
        
        # Add residual and apply final activation
        output = Add()([x, residual])
        return tf.nn.relu(output)


class TCNModel:
    """Temporal Convolutional Network for time series forecasting."""
    
    def __init__(self, 
                 lookback=LOOKBACK,
                 forecast_horizon=1,
                 num_filters=64,
                 kernel_size=2,
                 num_blocks=3,
                 dropout_rate=0.4):
        self.lookback = lookback
        self.forecast_horizon = forecast_horizon
        self.num_filters = num_filters
        self.kernel_size = kernel_size
        self.num_blocks = num_blocks
        self.dropout_rate = dropout_rate
        self.model = None
        self.scaler_X = None
        self.scaler_y = None
        
    def _build_model(self, input_shape):
        """Build TCN model architecture."""
        logging.debug(f"===== TCN MODEL BUILD DEBUG =====")
        logging.debug(f"input_shape: {input_shape}")
        logging.debug(f"input_shape type: {type(input_shape)}")
        logging.debug(f"len(input_shape): {len(input_shape)}")
        if len(input_shape) >= 1:
            logging.debug(f"input_shape[0]: {input_shape[0]}")
        if len(input_shape) >= 2:
            logging.debug(f"input_shape[1]: {input_shape[1]}")
        if len(input_shape) >= 3:
            logging.debug(f"input_shape[2]: {input_shape[2]}")
        
        # Ensure input shape is valid
        if len(input_shape) < 3:
            logging.error(f"Invalid input shape for TCN: {input_shape}")
            raise ValueError(f"Invalid input shape for TCN: {input_shape}")
        
        # Check for undefined dimensions
        if input_shape[1] is None or input_shape[2] is None:
            logging.error(f"Undefined dimensions in TCN input: {input_shape}")
            logging.error(f"input_shape[1] is None: {input_shape[1] is None}")
            logging.error(f"input_shape[2] is None: {input_shape[2] is None}")
            raise ValueError(f"Undefined dimensions in TCN input: {input_shape}")
        
        # Check for valid dimensions
        if input_shape[1] <= 0 or input_shape[2] <= 0:
            logging.error(f"Invalid dimensions in TCN input: {input_shape}")
            raise ValueError(f"Invalid dimensions in TCN input: {input_shape}")
        
        logging.debug(f"TCN input shape validated: {input_shape}")
        logging.debug(f"Creating Input layer with shape: ({input_shape[1]}, {input_shape[2]})")
        inputs = Input(shape=(input_shape[1], input_shape[2]), name='inputs')
        logging.debug(f"TCN Input layer created successfully")
        logging.debug(f"=====================================")
        
        # TCN blocks with increasing dilation rates
        x = inputs
        for i in range(self.num_blocks):
            dilation_rate = 2 ** i
            x = TemporalBlock(
                filters=self.num_filters,
                kernel_size=self.kernel_size,
                dilation_rate=dilation_rate,
                dropout_rate=self.dropout_rate
            )(x)
        
        # Global average pooling
        x = GlobalAveragePooling1D()(x)
        
        # Dense layers for final prediction (reduced complexity)
        x = Dense(64, activation='relu')(x)
        x = Dropout(self.dropout_rate)(x)
        x = Dense(32, activation='relu')(x)
        x = Dropout(self.dropout_rate)(x)
        
        # Output layer
        outputs = Dense(self.forecast_horizon, activation='linear', name='outputs')(x)
        
        model = Model(inputs=inputs, outputs=outputs)
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.001, beta_1=0.9, beta_2=0.999),
            loss='mse',
            metrics=['mae']
        )
        
        return model
    
    def fit(self, X, y):
        """Fit the TCN model."""
        # Convert to numpy arrays if needed
        if hasattr(X, 'values'):
            X = X.values.astype(np.float32)
        if hasattr(y, 'values'):
            y = y.values.astype(np.float32)
        
        # Scale the data
        self.scaler_X = StandardScaler()
        self.scaler_y = StandardScaler()
        
        # Reshape for scaling
        X_reshaped = X.reshape(-1, X.shape[-1])
        X_scaled = self.scaler_X.fit_transform(X_reshaped)
        X_scaled = X_scaled.reshape(X.shape)
        
        y_scaled = self.scaler_y.fit_transform(y.reshape(-1, 1))
        
        # Build and train model
        try:
            self.model = self._build_model(X_scaled.shape)
        except Exception as e:
            logging.error(f"Failed to build TCN model: {e}")
            raise ValueError(f"Invalid input shape for TCN: {X_scaled.shape}")
        
        # Add early stopping and learning rate scheduling (more conservative)
        early_stopping = tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=15,
            restore_best_weights=True,
            min_delta=0.0005
        )
        
        lr_scheduler = tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.7,
            patience=6,
            min_lr=0.0001
        )
        
        # Train the model
        history = self.model.fit(
            X_scaled, y_scaled,
            epochs=LSTM_EPOCHS,
            batch_size=LSTM_BATCH,
            validation_split=0.2,
            callbacks=[early_stopping, lr_scheduler],
            verbose=0
        )
        
        return history
    
    def predict(self, X):
        """Make predictions with the TCN model."""
        if self.model is None:
            raise ValueError("Model must be fitted before making predictions")
        
        # Convert to numpy array if needed
        if hasattr(X, 'values'):
            X = X.values
        
        # Scale the input
        X_reshaped = X.reshape(-1, X.shape[-1])
        X_scaled = self.scaler_X.transform(X_reshaped)
        X_scaled = X_scaled.reshape(X.shape)
        
        # Make predictions
        preds_scaled = self.model.predict(X_scaled, verbose=0)
        
        # Inverse transform
        preds = self.scaler_y.inverse_transform(preds_scaled)
        
        return preds.flatten()


def run_tcn(
    train_X: pd.DataFrame,
    test_X: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    features: list[str],
    target: str,
    base_preds: dict | None = None
):
    """
    TCN model with error handling and safe fallback predictions.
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
        metadata["base_preds"]["tcn"] = pd.Series(np.full(len(test_df), mean_val), index=test_df.index)
        return None, np.full(len(test_df), mean_val), metadata

    if train_df[target].nunique() <= 1 or train_df[target].isna().all():
        logging.warning(f"Target '{target}' is constant or all NaN. Using mean forecast.")
        mean_val = float(train_df[target].mean()) if train_df[target].nunique() > 0 else 0.0
        metadata["note"] = "constant_or_empty_target"
        metadata["base_preds"]["tcn"] = pd.Series(np.full(len(test_df), mean_val), index=test_df.index)
        return None, np.full(len(test_df), mean_val), metadata

    available_features = [f for f in features if f in train_df.columns and f in test_df.columns]
    if not available_features:
        logging.error(f"No usable features found for {target}. Falling back to mean forecast.")
        mean_val = float(train_df[target].mean())
        metadata["note"] = "no_features"
        metadata["base_preds"]["tcn"] = pd.Series(np.full(len(test_df), mean_val), index=test_df.index)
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
        metadata["base_preds"]["tcn"] = pd.Series(np.full(len(test_df), mean_val), index=test_df.index)
        return None, np.full(len(test_df), mean_val), metadata

    # ----------------- SEQUENCE CREATION (use raw; model handles scaling internally) -----------------
    # Reduce effective context to curb overfitting (more conservative)
    lookback = min(8, len(X_train_raw))

    def to_sequences(X, y, lb=lookback):
        Xs, ys = [], []
        for i in range(lb, len(X)):
            Xs.append(X[i - lb:i, :])
            ys.append(y[i, 0])
        return np.array(Xs), np.array(ys)

    Xs_train, ys_train = to_sequences(
        X_train_raw.values.astype(float),
        y_train_raw.values.reshape(-1, 1).astype(float)
    )

    # Add small noise if constant series
    if np.std(ys_train) < 1e-8:
        logging.warning(f"{target}: adding small noise to constant target series to prevent NaNs")
        ys_train += np.random.normal(0, 1e-6, size=ys_train.shape)

    combined_X = np.concatenate([
        X_train_raw.values.astype(float)[-lookback:],
        X_test_raw.values.astype(float)
    ], axis=0)
    # Dummy y to satisfy sequence builder
    combined_y = np.zeros((len(combined_X), 1), dtype=float)
    Xs_test, _ = to_sequences(combined_X, combined_y)

    if Xs_train.size == 0 or Xs_test.size == 0:
        logging.error(f"Empty sequences for {target}. Using mean forecast.")
        mean_val = float(y_train_raw.mean())
        metadata["note"] = "empty_sequences"
        metadata["base_preds"]["tcn"] = pd.Series(np.full(len(test_df), mean_val), index=test_df.index)
        return None, np.full(len(test_df), mean_val), metadata

    # ----------------- BUILD AND TRAIN TCN -----------------
    try:
        # Reduce capacity and increase dropout to mitigate overfitting (more conservative)
        model = TCNModel(
            lookback=lookback,
            forecast_horizon=1,
            num_filters=16,
            kernel_size=2,
            num_blocks=2,
            dropout_rate=0.5
        )
        
        model.fit(Xs_train, ys_train)
        
        # Store feature information on the model for prediction
        model.feature_names = available_features
        logging.debug(f"[{target}] TCN model trained with scalers already stored")
    except Exception as e:
        logging.error(f"TCN training failed for {target}: {e}")
        mean_val = float(y_train_raw.mean())
        metadata["note"] = "training_failed"
        metadata["base_preds"]["tcn"] = pd.Series(np.full(len(test_df), mean_val), index=test_df.index)
        return None, np.full(len(test_df), mean_val), metadata

    # ----------------- PREDICTION -----------------
    try:
        # NOTE: model.predict() already returns inverse-transformed predictions
        preds_raw = model.predict(Xs_test)
        last_val = preds_raw[-1] if len(preds_raw) > 0 else float(y_train_raw.mean())
        if len(preds_raw) < len(test_df):
            preds_raw = np.pad(preds_raw, (0, len(test_df) - len(preds_raw)), constant_values=last_val)
        preds = np.array(preds_raw[:len(test_df)], dtype=float)

        # Lightweight diagnostics
        logging.debug(
            f"[{target}] TCN raw preds stats: n={len(preds)}, min={np.min(preds):.3f}, max={np.max(preds):.3f}, "
            f"mean={np.mean(preds):.3f}, std={np.std(preds):.3f}"
        )

    except Exception as e:
        logging.error(f"TCN prediction failed for {target}: {e}")
        preds = np.full(len(test_df), float(y_train_raw.mean()))
        metadata["note"] = "prediction_failed"

    preds = np.nan_to_num(preds, nan=float(y_train_raw.mean()))
    metadata["base_preds"]["tcn"] = pd.Series(preds, index=test_df.index)
    
    # CRITICAL FIX: Store features in the model for forecasting
    if model is not None:
        model.used_features = features
        model.metadata = metadata
        logging.debug(f"[{target}] Stored features in TCN model for forecasting")
    
    logging.info(f"[{target}] TCN model trained and predictions ready.")
    logging.debug(
        f"[{target}] best_preds length={len(metadata['base_preds']['tcn'])}, "
        f"values={metadata['base_preds']['tcn'].head(10).tolist()}, "
        f"note={metadata['note']}, "
        f"used_features={metadata['used_features']}"
    )

    return model, preds, metadata
