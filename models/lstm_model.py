from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.impute import SimpleImputer
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Input
import logging

from ..config import LOOKBACK, LSTM_BATCH, LSTM_EPOCHS

logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')


def run_lstm(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    features: list[str],
    target: str
):
    """
    Robust LSTM with error handling and safe fallback predictions.
    Returns: (trained_model, predictions, metadata)
    """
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

    # ----------------- BUILD AND TRAIN LSTM -----------------
    try:
        units = min(128, max(16, Xs_train.shape[0] // 2))
        model = Sequential([
            Input(shape=(Xs_train.shape[1], Xs_train.shape[2])),
            LSTM(units, activation='tanh'),
            Dense(units // 2, activation='relu'),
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
    logging.info(f"[{target}] LSTM model trained and predictions ready.")
    logging.debug(
    f"[{target}] best_preds length={len(metadata['base_preds']['lstm'])}, "
    f"values={metadata['base_preds']['lstm'].head(10).tolist()}, "
    f"note={metadata['note']}, "
    f"used_features={metadata['used_features']}"
    )


    return model, preds, metadata
