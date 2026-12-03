from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
PREDS_CSV = DATA_DIR / "model_predictions_test.csv"
ARENA_SUMMARY_CSV = DATA_DIR / "trading_arena_results.csv"
EQUITY_CURVE_CSV = DATA_DIR / "trading_equity_curve.csv"

INITIAL_CAPITAL = 100000.0


def max_drawdown_pct(equity: np.ndarray) -> float:
  peak = np.maximum.accumulate(equity)
  dd = (equity - peak) / np.where(peak == 0, 1.0, peak) * 100.0
  return float(np.min(dd))


def simulate_strategy(
    df: pd.DataFrame, pred_col: str, initial_capital: float = INITIAL_CAPITAL
):
  curr_close = df["current_close"].to_numpy(dtype=float)
  actual_next = df["actual_next_day_close"].to_numpy(dtype=float)
  pred_next = df[pred_col].to_numpy(dtype=float)

  # Actual next-day market return from current_close to actual_next_day_close
  market_ret = np.where(
      curr_close != 0, (actual_next - curr_close) / curr_close, 0.0
  )

  # Long when model predicts price will rise above current_close; otherwise stay in cash (0 return)
  signal = np.where(pred_next > curr_close, 1.0, 0.0)
  strat_ret = signal * market_ret

  strat_equity = initial_capital * np.cumprod(1.0 + strat_ret)
  bnh_equity = initial_capital * np.cumprod(1.0 + market_ret)

  active_trades = signal > 0
  wins = (strat_ret[active_trades] > 0) if np.any(active_trades) else np.array([])
  win_rate = float(np.mean(wins) * 100.0) if len(wins) > 0 else 0.0

  total_ret_pct = float(
      (strat_equity[-1] - initial_capital) / initial_capital * 100.0
  )
  bnh_ret_pct = float(
      (bnh_equity[-1] - initial_capital) / initial_capital * 100.0
  )
  mdd_pct = max_drawdown_pct(strat_equity)

  summary = {
      "Model": pred_col.replace("pred_", "").upper(),
      "Initial_Capital": initial_capital,
      "Final_Capital": round(float(strat_equity[-1]), 2),
      "Strategy_Return_Pct": round(total_ret_pct, 2),
      "Buy_Hold_Return_Pct": round(bnh_ret_pct, 2),
      "Alpha_Vs_BuyHold_Pct": round(total_ret_pct - bnh_ret_pct, 2),
      "Win_Rate_Pct": round(win_rate, 2),
      "Max_Drawdown_Pct": round(mdd_pct, 2),
  }
  return summary, strat_equity, bnh_equity


def main():
  df = pd.read_csv(PREDS_CSV)
  pred_cols = [c for c in df.columns if c.startswith("pred_")]

  summaries = []
  curve_df = pd.DataFrame({
      "trade_date": df["trade_date"],
      "current_close": df["current_close"],
      "actual_next_day_close": df["actual_next_day_close"],
  })

  for col in pred_cols:
    s, eq, bnh_eq = simulate_strategy(df, col)
    summaries.append(s)
    model_key = col.replace("pred_", "")
    curve_df[f"equity_{model_key}"] = eq

  curve_df["equity_buy_hold"] = bnh_eq

  summary_df = pd.DataFrame(summaries).sort_values(
      "Strategy_Return_Pct", ascending=False
  )
  summary_df.to_csv(ARENA_SUMMARY_CSV, index=False)
  curve_df.to_csv(EQUITY_CURVE_CSV, index=False)

  print("\n=== TRADING ARENA BACKTEST RESULTS ===")
  print(summary_df.to_string(index=False))
  print("\nSaved arena summary to:", ARENA_SUMMARY_CSV)
  print("Saved equity curve to:", EQUITY_CURVE_CSV)


if __name__ == "__main__":
  main()