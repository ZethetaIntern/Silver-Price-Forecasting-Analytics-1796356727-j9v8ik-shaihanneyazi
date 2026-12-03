from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
INPUT_CSV = DATA_DIR / "silver_features_ready.csv"
PREDS_CSV = DATA_DIR / "model_predictions_test.csv"
METRICS_CSV = DATA_DIR / "model_metrics_summary.csv"

TARGET_COL = "next_day_close"
EXCLUDE_COLS = {
    "trade_date",
    "year_month",
    "next_day_close",
    "next_day_return_pct",
}


def directional_accuracy(actual: np.ndarray, pred: np.ndarray, prev_close: np.ndarray) -> float:
  actual_dir = np.sign(actual - prev_close)
  pred_dir = np.sign(pred - prev_close)
  return float(np.mean(actual_dir == pred_dir) * 100.0)


def evaluate_model(name: str, y_true: np.ndarray, y_pred: np.ndarray, prev_close: np.ndarray) -> dict:
  rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
  mae = float(mean_absolute_error(y_true, y_pred))
  dir_acc = directional_accuracy(y_true, y_pred, prev_close)
  return {
      "Model": name,
      "RMSE": round(rmse, 4),
      "MAE": round(mae, 4),
      "Directional_Accuracy_Pct": round(dir_acc, 2),
  }


def fit_arima(train_y: pd.Series, test_len: int) -> np.ndarray | None:
  try:
    from statsmodels.tsa.arima.model import ARIMA
    model = ARIMA(train_y.astype(float).reset_index(drop=True), order=(5, 1, 0))
    fitted = model.fit()
    forecast = fitted.forecast(steps=test_len)
    return np.asarray(forecast, dtype=float)
  except Exception as e:
    print(f"[ARIMA skipped]: {e}")
    return None


def fit_prophet(train_df: pd.DataFrame, test_df: pd.DataFrame) -> np.ndarray | None:
  try:
    from prophet import Prophet
    p_train = pd.DataFrame({
        "ds": pd.to_datetime(train_df["trade_date"]),
        "y": train_df[TARGET_COL].astype(float),
    })
    p_future = pd.DataFrame({
        "ds": pd.to_datetime(test_df["trade_date"]),
    })
    m = Prophet(daily_seasonality=False, yearly_seasonality=True, weekly_seasonality=True)
    m.fit(p_train)
    pred = m.predict(p_future)
    return pred["yhat"].to_numpy(dtype=float)
  except Exception as e:
    print(f"[Prophet skipped]: {e}")
    return None


def fit_xgboost(X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame) -> np.ndarray | None:
  try:
    from xgboost import XGBRegressor
    model = XGBRegressor(
        n_estimators=300,
        learning_rate=0.03,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model.predict(X_test).astype(float)
  except Exception as e:
    print(f"[XGBoost skipped]: {e}")
    return None


def fit_lstm(X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame, y_test: pd.Series, lookback: int = 20) -> np.ndarray | None:
  try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    from tensorflow.keras.callbacks import EarlyStopping

    tf.random.set_seed(42)
    np.random.seed(42)

    scaler_x = StandardScaler()
    X_tr_s = scaler_x.fit_transform(X_train)
    X_te_s = scaler_x.transform(X_test)

    y_mean = float(y_train.mean())
    y_std = float(y_train.std()) if float(y_train.std()) > 0 else 1.0
    y_tr_s = (y_train.to_numpy(dtype=float) - y_mean) / y_std

    X_seq, y_seq = [], []
    for i in range(lookback, len(X_tr_s)):
      X_seq.append(X_tr_s[i - lookback:i])
      y_seq.append(y_tr_s[i])
    X_seq = np.array(X_seq)
    y_seq = np.array(y_seq)

    # Prepend last `lookback` training rows to test features so every test row gets a prediction
    X_combined = np.vstack([X_tr_s[-lookback:], X_te_s])
    X_test_seq = np.array([X_combined[i - lookback:i] for i in range(lookback, len(X_combined))])

    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=(lookback, X_seq.shape[2])),
        Dropout(0.2),
        LSTM(32, return_sequences=False),
        Dropout(0.2),
        Dense(1),
    ])
    model.compile(optimizer="adam", loss="mse")
    es = EarlyStopping(monitor="loss", patience=5, restore_best_weights=True)
    model.fit(X_seq, y_seq, epochs=25, batch_size=64, verbose=0, callbacks=[es])

    preds_scaled = model.predict(X_test_seq, verbose=0).reshape(-1)
    preds = (preds_scaled * y_std) + y_mean
    return preds.astype(float)
  except Exception as e:
    print(f"[LSTM skipped]: {e}")
    return None


def main():
  df = pd.read_csv(INPUT_CSV)
  df["trade_date"] = pd.to_datetime(df["trade_date"])
  df = df.sort_values("trade_date").reset_index(drop=True)

  feature_cols = [
      c for c in df.columns
      if c not in EXCLUDE_COLS and pd.api.types.is_numeric_dtype(df[c])
  ]

  split_idx = int(len(df) * 0.8)
  train_df = df.iloc[:split_idx].copy()
  test_df = df.iloc[split_idx:].copy()

  X_train = train_df[feature_cols].fillna(0.0)
  y_train = train_df[TARGET_COL].astype(float)
  X_test = test_df[feature_cols].fillna(0.0)
  y_test = test_df[TARGET_COL].to_numpy(dtype=float)

  prev_close_col = "Close" if "Close" in test_df.columns else feature_cols[0]
  prev_close_test = test_df[prev_close_col].to_numpy(dtype=float)

  model_preds = {}

  arima_pred = fit_arima(train_df[TARGET_COL], len(test_df))
  if arima_pred is not None:
    model_preds["ARIMA"] = arima_pred

  prophet_pred = fit_prophet(train_df, test_df)
  if prophet_pred is not None:
    model_preds["Prophet"] = prophet_pred

  xgb_pred = fit_xgboost(X_train, y_train, X_test)
  if xgb_pred is not None:
    model_preds["XGBoost"] = xgb_pred

  lstm_pred = fit_lstm(X_train, y_train, X_test, pd.Series(y_test))
  if lstm_pred is not None:
    model_preds["LSTM"] = lstm_pred

  if len(model_preds) >= 2:
    ensemble_pred = np.mean(list(model_preds.values()), axis=0)
    model_preds["Ensemble"] = ensemble_pred

  results = []
  out_preds = pd.DataFrame({
      "trade_date": test_df["trade_date"].dt.strftime("%Y-%m-%d"),
      "actual_next_day_close": y_test,
      "current_close": prev_close_test,
  })

  for m_name, preds in model_preds.items():
    out_preds[f"pred_{m_name.lower()}"] = preds
    results.append(evaluate_model(m_name, y_test, preds, prev_close_test))

  metrics_df = pd.DataFrame(results).sort_values("RMSE")
  metrics_df.to_csv(METRICS_CSV, index=False)
  out_preds.to_csv(PREDS_CSV, index=False)

  print("\n=== MODEL EVALUATION ON TEST SET ===")
  print(metrics_df.to_string(index=False))
  print("\nSaved metrics to:", METRICS_CSV)
  print("Saved test predictions to:", PREDS_CSV)


if __name__ == "__main__":
  main()