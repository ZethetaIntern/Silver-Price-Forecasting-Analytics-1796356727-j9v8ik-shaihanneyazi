# Silver Commodity Price Forecasting & Trading Strategy Agent

An end-to-end data analytics, machine learning forecasting, and strategy backtesting project built using **PostgreSQL**, **Python**, and **Power BI**.

## 1. Project Overview & Data Pipeline
- **Data Integration (`PostgreSQL`):** Integrated 5 multi-frequency datasets (Daily OHLCV, Futures, Monthly Macroeconomic indicators, Weekly Sentiment, and Annual Supply & Demand) into a unified `silver_master` dataset (`6,772` clean trading days, `91` engineered features).
- **Feature Engineering (`01_prepare_features.py`):** Created technical indicators (`ma_7`, `ma_30`, rolling volatility, momentum, lagged returns) and commodity/macro ratios (`Silver_Gold_Ratio`, `Supply_Demand_Balance_MOz`).
- **Forecasting & Model Evaluation (`02_train_models.py`):** Trained and benchmarked **XGBoost**, **ARIMA**, **LSTM**, **Prophet**, and an **Ensemble** model on the out-of-sample test period (`2020-10-21` to `2025-12-30`).
- **Trading Arena Backtest (`03_trading_arena.py`):** Simulated a `$100,000` initial capital trading strategy across all forecasting models and benchmarked performance against a **Buy & Hold** strategy.
- **Interactive Dashboard (`Silver_Forecasting_Dashboard.pbix`):** Built a 3-page Power BI report (**Executive Overview**, **Model Comparison**, and **Trading Arena**) featuring a synchronized `DateTable` slicer, formatted KPI cards, and conditional formatting.

## 2. Model Performance & Backtest Summary
| Model | RMSE | Directional Accuracy (%) | Final Capital ($) | Strategy Return (%) | Alpha vs. Buy & Hold (%) | Win Rate (%) | Max Drawdown (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost** | **0.54** | **52.40%** | **$218,990.55** | **118.99%** | **+65.15%** | 54.75% | -18.80% |
| **ARIMA** | 5.26 | 49.59% | $169,311.36 | 69.31% | +15.47% | 53.75% | -23.02% |
| **Ensemble** | 4.32 | 47.90% | $137,396.39 | 37.40% | -16.45% | 53.10% | -14.34% |
| **LSTM** | 4.71 | 48.27% | $119,009.62 | 19.01% | -34.84% | **58.82%** | -11.59% |
| **Prophet** | 7.77 | 47.68% | $105,045.49 | 5.05% | -48.80% | 55.00% | **-10.16%** |
| *Buy & Hold* | — | — | *$153,850.00* | *53.85%* | *0.00%* | — | — |

## 3. Power BI Dashboard Previews

### Page 1: Executive Overview
![Executive Overview](images/executive_overview.png.png)

### Page 2: Model Comparison
![Model Comparison](images/model_comparison.png.png)

### Page 3: Trading Arena Backtest
![Trading Arena](images/trading_arena.png.png)
