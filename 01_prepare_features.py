from pathlib import Path
from urllib.parse import quote_plus
import numpy as np
import pandas as pd
from sqlalchemy import create_engine

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
INPUT_CSV = DATA_DIR / "silver_master.csv"
OUTPUT_CSV = DATA_DIR / "silver_features_ready.csv"

PG_CONFIG = {
    "host": "localhost",
    "port": 5433,
    "dbname": "silver_forecast_db",
    "user": "postgres",
    "password": "shaihan04",  # apna password daalein
}

FORBIDDEN_OR_TARGET_COLS = {
    "trade_date",
    "year_month",
    "next_day_close",
    "next_day_return_pct",
}


def load_master_data() -> pd.DataFrame:
  if INPUT_CSV.exists():
    print("Loading from CSV:", INPUT_CSV)
    return pd.read_csv(INPUT_CSV)

  print("CSV not found. Loading directly from PostgreSQL silver_master...")
  pwd = quote_plus(PG_CONFIG["password"])
  url = (
      f"postgresql+psycopg2://{PG_CONFIG['user']}:{pwd}"
      f"@{PG_CONFIG['host']}:{PG_CONFIG['port']}/{PG_CONFIG['dbname']}"
  )
  engine = create_engine(url)
  df = pd.read_sql_query(
      "SELECT * FROM public.silver_master ORDER BY trade_date ASC", engine
  )

  # Export a copy to data/silver_master.csv for future steps
  DATA_DIR.mkdir(parents=True, exist_ok=True)
  df.to_csv(INPUT_CSV, index=False)
  print("Exported backup CSV to:", INPUT_CSV)
  return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
  df = df.copy()
  df["trade_date"] = pd.to_datetime(df["trade_date"])
  df = df.sort_values("trade_date").reset_index(drop=True)

  numeric_candidates = [
      "Open",
      "High",
      "Low",
      "Close",
      "Adj_Close",
      "Volume",
      "VWAP",
      "Returns_Pct",
      "Log_Returns",
      "Dollar_Change",
      "Intraday_Range",
      "Intraday_Range_Pct",
      "ma_7",
      "ma_30",
      "volatility_20d",
      "prev_close",
      "close_lag_5",
      "next_day_close",
      "next_day_return_pct",
      "avg_futures_price",
      "near_futures_price",
      "avg_basis",
      "avg_basis_pct",
      "total_futures_oi",
      "total_futures_vol",
      "avg_implied_carry_rate",
      "Gold_Price_USD",
      "Silver_Gold_Ratio",
      "Fed_Funds_Rate",
      "US_10Y_Yield",
      "Real_Interest_Rate",
      "US_CPI_Index",
      "US_CPI_YoY_Pct",
      "DXY_Index",
      "Crude_Oil_WTI",
      "VIX_Index",
      "US_M2_Supply_Trillions",
      "India_Repo_Rate",
      "USD_INR",
      "Silver_Price_INR_Per_Kg",
      "Global_PMI",
      "US_Unemployment_Rate",
      "ETF_Silver_Holdings_MOz",
      "Supply_Demand_Balance_MOz",
      "News_Sentiment_Score",
      "Implied_Volatility_30D",
      "ETF_SLV_Flow_Millions",
      "Retail_Bullion_Premium_Pct",
  ]
  for col in numeric_candidates:
    if col in df.columns:
      df[col] = pd.to_numeric(df[col], errors="coerce")

  # Past return & price lag features
  if "Returns_Pct" in df.columns:
    for lag in [1, 2, 3, 5, 10]:
      df[f"ret_lag_{lag}"] = df["Returns_Pct"].shift(lag)
    df["ret_roll_mean_5"] = df["Returns_Pct"].rolling(5).mean()
    df["ret_roll_std_5"] = df["Returns_Pct"].rolling(5).std()

  if "Close" in df.columns:
    df["close_lag_1"] = df["Close"].shift(1)
    df["close_lag_2"] = df["Close"].shift(2)
    df["close_pct_change_5"] = df["Close"].pct_change(5) * 100.0

  # Moving average & range ratios
  if "Close" in df.columns and "ma_7" in df.columns:
    df["close_to_ma7"] = np.where(
        df["ma_7"] != 0, df["Close"] / df["ma_7"], np.nan
    )
  if "Close" in df.columns and "ma_30" in df.columns:
    df["close_to_ma30"] = np.where(
        df["ma_30"] != 0, df["Close"] / df["ma_30"], np.nan
    )
  if "High" in df.columns and "Low" in df.columns and "Close" in df.columns:
    df["hl_spread_pct"] = np.where(
        df["Close"] != 0,
        ((df["High"] - df["Low"]) / df["Close"]) * 100.0,
        np.nan,
    )

  # Futures & macro spreads
  if "near_futures_price" in df.columns and "Close" in df.columns:
    df["spot_vs_near_fut"] = df["near_futures_price"] - df["Close"]
  if "USD_INR" in df.columns and "Silver_Price_INR_Per_Kg" in df.columns:
    df["inr_silver_per_usd_inr"] = np.where(
        df["USD_INR"] != 0, df["Silver_Price_INR_Per_Kg"] / df["USD_INR"], np.nan
    )

  # Target columns
  if "next_day_close" not in df.columns and "Close" in df.columns:
    df["next_day_close"] = df["Close"].shift(-1)
  if "next_day_return_pct" not in df.columns and "Returns_Pct" in df.columns:
    df["next_day_return_pct"] = df["Returns_Pct"].shift(-1)

  required_non_null = [
      c
      for c in [
          "Close",
          "next_day_close",
          "next_day_return_pct",
          "ma_30",
          "ret_lag_10",
      ]
      if c in df.columns
  ]
  df_clean = df.dropna(subset=required_non_null).reset_index(drop=True)

  feature_cols = [
      c for c in df_clean.columns if c not in FORBIDDEN_OR_TARGET_COLS
  ]
  df_clean[feature_cols] = df_clean[feature_cols].ffill().bfill()

  return df_clean


def main():
  raw_df = load_master_data()
  feat_df = build_features(raw_df)

  split_idx = int(len(feat_df) * 0.8)
  train_df = feat_df.iloc[:split_idx].copy()
  test_df = feat_df.iloc[split_idx:].copy()

  feat_df.to_csv(OUTPUT_CSV, index=False)

  feature_cols = [
      c for c in feat_df.columns if c not in FORBIDDEN_OR_TARGET_COLS
  ]
  print("Saved processed dataset:", OUTPUT_CSV)
  print("Total clean rows:", len(feat_df), "| Total columns:", feat_df.shape[1])
  print("Feature count (X):", len(feature_cols))
  print(
      "Train rows:",
      len(train_df),
      f"({train_df['trade_date'].min().date()} to"
      f" {train_df['trade_date'].max().date()})",
  )
  print(
      "Test rows: ",
      len(test_df),
      f"({test_df['trade_date'].min().date()} to"
      f" {test_df['trade_date'].max().date()})",
  )


if __name__ == "__main__":
  main()