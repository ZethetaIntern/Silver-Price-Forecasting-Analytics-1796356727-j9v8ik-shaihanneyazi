# Silver Price Forecasting & Market Analytics (2000–2025)

An end-to-end Data Analytics and Financial Forecasting project built using **SQL, Python, and Power BI**. This project analyzes 25+ years of historical Silver price data, benchmarks multiple machine learning & time-series forecasting models, and evaluates algorithmic trading strategies against a standard Buy & Hold benchmark.

---

## Tech Stack & Workflow
* **SQL:** Data extraction, filtering, and historical aggregation of commodity price records.
* **Python (Pandas, Scikit-Learn, XGBoost, Prophet, Statsmodels, TensorFlow):** Data preprocessing, feature engineering (7-Day & 30-Day Moving Averages), model training, and strategy backtesting.
* **Power BI & DAX:** Interactive 3-page executive dashboard featuring dynamic date slicers, KPI cards, model error comparisons, and portfolio equity curves.

---

## Key Project Highlights & Insights
* **Historical Overview (2000–2025):** Analyzed silver price movements with an average price of **$17.54/oz** and an all-time high of **$48.54/oz**[cite: 1].
* **Model Benchmarking:** Evaluated 5 forecasting models (**XGBoost, ARIMA, LSTM, Ensemble, and Prophet**)[cite: 2, 3]. **XGBoost** achieved the lowest error rates (**RMSE: 0.54, MAE: 0.43**) and highest directional accuracy (**52.40%**)[cite: 2].
* **Strategy Backtesting (Trading Arena):** Simulated an initial capital of **$100,000** across the test period, comparing model-driven trading signals against a passive Buy & Hold approach while tracking Win Rate and Max Drawdown[cite: 3].

---

## Dashboard Preview

### 1. Executive Overview
![Executive Overview](images/overview.png.png)

### 2. Model Comparison
![Model Comparison](images/model_comparison.png.png)

### 3. Trading Arena — Strategy Backtest & Risk Analysis
![Trading Arena](images/trading_arena.png.png)

---

## Repository Structure
* `silver_forecasting.pbix` — Interactive Power BI dashboard file
* `forecasting_model.ipynb` — Python scripts for data preprocessing, ML models, and backtesting
* `data_queries.sql` — SQL scripts used for querying and transforming historical price data
* `images/` — High-resolution screenshots of all dashboard pages.
