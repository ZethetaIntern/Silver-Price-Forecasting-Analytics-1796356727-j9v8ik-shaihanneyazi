from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

files = [
    "silver_daily_ohlcv_2000_2025.csv",
    "silver_futures_contracts.csv",
    "silver_macroeconomic_monthly.csv",
    "silver_sentiment_weekly.csv",
    "silver_supply_demand_annual.csv",
]

for file_name in files:
  path = DATA_DIR / file_name
  print("=" * 60)
  print(f"FILE: {file_name} | Exists: {path.exists()}")
  if path.exists():
    df = pd.read_csv(path)
    print("Shape:", df.shape)
    print("Columns:", list(df.columns))
    print("Nulls:\n", df.isnull().sum()[df.isnull().sum() > 0])
    print(df.head(2))