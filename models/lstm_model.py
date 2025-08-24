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
    target: str,
    train_X_lstm: np.ndarray | None = None,
    test_X_lstm: np.ndarray | None = None
):
    """
    Multivariate LSTM using feature columns to predict target one step ahead.
    Returns: (trained_model, predictions, metadata)
    """
    metadata = {"used_features": features, "note": "success"}

    try:
        # ----------------- VALIDATION -----------------
        missing_features = [col for col in features + [target] if col not in train_df.columns or col not in test_df.columns]
        if missing_features:
            logging.warning(f"Critical features missing for {target}: {missing_features}")

        available_features = [f for f in features if f in train_df.columns and f in test_df.columns]
        if not available_features:
            logging.error(f"No usable features found for {target}. Falling back to mean forecast.")
            mean_val = float(train_df[target].mean()) if np.isfinite(train_df[target].mean()) else 0.0
            metadata["note"] = "no_features"
            return None, np.full(len(test_df), mean_val), metadata

        train_df = train_df.copy().sort_index()
        test_df = test_df.copy().sort_index()

        # ----------------- IMPUTATION -----------------
        try:
            imputer = SimpleImputer(strategy="mean")
            X_train_raw = pd.DataFrame(imputer.fit_transform(train_df[available_features]), columns=available_features, index=train_df.index)
            y_train_raw = pd.Series(imputer.fit_transform(train_df[[target]]).flatten(), index=train_df.index, name=target)
            X_test_raw = pd.DataFrame(imputer.transform(test_df[available_features]), columns=available_features, index=test_df.index)
            y_test_raw = pd.Series(imputer.transform(test_df[[target]]).flatten(), index=test_df.index, name=target)
        except Exception as e:
            logging.error(f"Imputation failed for {target}: {e}")
            mean_val = float(train_df[target].mean())
            metadata["note"] = "imputation_failed"
            return None, np.full(len(test_df), mean_val), metadata

        # ----------------- CHECK SMALL DATA -----------------
        if len(X_train_raw) < 5 or y_train_raw.isna().all():
            logging.warning(f"Training set too small or all NaN for {target}")
            mean_val = float(y_train_raw.mean())
            metadata["note"] = "insufficient_training_data"
            return None, np.full(len(test_df), mean_val), metadata

        # ----------------- PREPROCESSING -----------------
        if train_X_lstm is not None and test_X_lstm is not None:
            Xs_train, Xs_test = train_X_lstm, test_X_lstm
            ys_train = y_train_raw.values
        else:
            try:
                scaler_X = MinMaxScaler()
                scaler_y = MinMaxScaler()
                X_train = scaler_X.fit_transform(X_train_raw)
                y_train = scaler_y.fit_transform(y_train_raw.values.reshape(-1, 1))
                X_test = scaler_X.transform(X_test_raw)
                y_test = scaler_y.transform(y_test_raw.values.reshape(-1, 1))

                lookback = min(LOOKBACK, len(X_train))

                def to_sequences(X, y, lb=lookback):
                    Xs, ys = [], []
                    for i in range(lb, len(X)):
                        Xs.append(X[i - lb:i, :])
                        ys.append(y[i, 0])
                    return np.array(Xs), np.array(ys)

                Xs_train, ys_train = to_sequences(X_train, y_train)
                combined_X = np.vstack([X_train[-lookback:], X_test])
                combined_y = np.vstack([y_train[-lookback:], y_test])
                Xs_test, _ = to_sequences(combined_X, combined_y)
            except Exception as e:
                logging.error(f"LSTM preprocessing failed for {target}: {e}")
                mean_val = float(y_train_raw.mean())
                metadata["note"] = "preprocessing_failed"
                return None, np.full(len(test_df), mean_val), metadata

        # ----------------- CHECK EMPTY SEQUENCES -----------------
        if Xs_train.size == 0 or Xs_test.size == 0:
            logging.error(f"Empty sequences for {target}")
            mean_val = float(y_train_raw.mean())
            metadata["note"] = "empty_sequences"
            return None, np.full(len(test_df), mean_val), metadata

        # ----------------- BUILD AND TRAIN LSTM -----------------
        try:
            model = Sequential([
                Input(shape=(Xs_train.shape[1], Xs_train.shape[2])),
                LSTM(128, activation='tanh'),
                Dense(64, activation='relu'),
                Dense(1)
            ])
            model.compile(optimizer='adam', loss='mse')
            model.fit(Xs_train, ys_train, epochs=LSTM_EPOCHS, batch_size=LSTM_BATCH, verbose=0)
        except Exception as e:
            logging.error(f"LSTM training failed for {target}: {e}")
            mean_val = float(y_train_raw.mean())
            metadata["note"] = "training_failed"
            return None, np.full(len(test_df), mean_val), metadata

        # ----------------- PREDICTION -----------------
        try:
            preds_scaled = model.predict(Xs_test, verbose=0).flatten()
            if len(preds_scaled) < len(test_df):
                last_val = preds_scaled[-1] if len(preds_scaled) > 0 else float(y_train_raw.mean())
                preds_scaled = np.pad(preds_scaled, (0, len(test_df) - len(preds_scaled)), constant_values=last_val)
            if train_X_lstm is None:
                preds = scaler_y.inverse_transform(preds_scaled.reshape(-1, 1)).flatten()
            else:
                preds = preds_scaled
        except Exception as e:
            logging.error(f"LSTM prediction failed for {target}: {e}")
            preds = np.full(len(test_df), float(y_train_raw.mean()))
            metadata["note"] = "prediction_failed"

        preds = np.nan_to_num(preds, nan=float(y_train_raw.mean()))
        logging.info(f"[{target}] LSTM model trained and predictions ready.")
        return model, preds, metadata

    except Exception as e:
        logging.error(f"LSTM pipeline crashed for {target}: {e}")
        preds = np.full(len(test_df), 0.0)
        metadata["note"] = "pipeline_failed"
        return None, preds, metadata





