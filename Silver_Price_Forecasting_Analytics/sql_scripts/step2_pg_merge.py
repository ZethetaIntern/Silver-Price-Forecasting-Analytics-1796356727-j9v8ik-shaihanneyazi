import os
import pandas as pd
import psycopg2

DATA_DIR = "data"
OUT_CSV = os.path.join(DATA_DIR, "silver_master.csv")

PG_CONFIG = {
    "host": "localhost",
    "port": 5432,
    "dbname": "silver_forecast_db",
    "user": "postgres",
    "password": "admin1234",  # <-- Apna pgAdmin/PostgreSQL password likhein
}

# 1. Connect to PostgreSQL
conn = psycopg2.connect(**PG_CONFIG)
cur = conn.cursor()

# 2. Create raw tables in PostgreSQL
create_tables_sql = """
DROP TABLE IF EXISTS daily_ohlcv CASCADE;
CREATE TABLE daily_ohlcv (
    "Date" DATE,
    "Open" DOUBLE PRECISION,
    "High" DOUBLE PRECISION,
    "Low" DOUBLE PRECISION,
    "Close" DOUBLE PRECISION,
    "Adj_Close" DOUBLE PRECISION,
    "Volume" DOUBLE PRECISION,
    "VWAP" DOUBLE PRECISION,
    "Returns_Pct" DOUBLE PRECISION,
    "Log_Returns" DOUBLE PRECISION,
    "Dollar_Change" DOUBLE PRECISION,
    "Intraday_Range" DOUBLE PRECISION,
    "Intraday_Range_Pct" DOUBLE PRECISION
);

DROP TABLE IF EXISTS futures_contracts CASCADE;
CREATE TABLE futures_contracts (
    "Trade_Date" DATE,
    "Contract_Month" VARCHAR(20),
    "Months_To_Expiry" INTEGER,
    "Spot_Price" DOUBLE PRECISION,
    "Futures_Price" DOUBLE PRECISION,
    "Basis" DOUBLE PRECISION,
    "Basis_Pct" DOUBLE PRECISION,
    "Open_Interest" DOUBLE PRECISION,
    "Volume" DOUBLE PRECISION,
    "Settlement_Price" DOUBLE PRECISION,
    "Implied_Carry_Rate_Annual" DOUBLE PRECISION
);

DROP TABLE IF EXISTS macro_monthly CASCADE;
CREATE TABLE macro_monthly (
    "Date" DATE,
    "Silver_Price_USD" DOUBLE PRECISION,
    "Gold_Price_USD" DOUBLE PRECISION,
    "Silver_Gold_Ratio" DOUBLE PRECISION,
    "Fed_Funds_Rate" DOUBLE PRECISION,
    "US_10Y_Yield" DOUBLE PRECISION,
    "Real_Interest_Rate" DOUBLE PRECISION,
    "US_CPI_Index" DOUBLE PRECISION,
    "US_CPI_YoY_Pct" DOUBLE PRECISION,
    "DXY_Index" DOUBLE PRECISION,
    "Crude_Oil_WTI" DOUBLE PRECISION,
    "VIX_Index" DOUBLE PRECISION,
    "US_M2_Supply_Trillions" DOUBLE PRECISION,
    "India_Repo_Rate" DOUBLE PRECISION,
    "USD_INR" DOUBLE PRECISION,
    "Silver_Price_INR_Per_Kg" DOUBLE PRECISION,
    "Global_PMI" DOUBLE PRECISION,
    "US_Unemployment_Rate" DOUBLE PRECISION,
    "ETF_Silver_Holdings_MOz" DOUBLE PRECISION
);

DROP TABLE IF EXISTS supply_demand_annual CASCADE;
CREATE TABLE supply_demand_annual (
    "Year" INTEGER,
    "Mine_Production_MOz" DOUBLE PRECISION,
    "Scrap_Supply_MOz" DOUBLE PRECISION,
    "Net_Hedging_Supply_MOz" DOUBLE PRECISION,
    "Total_Supply_MOz" DOUBLE PRECISION,
    "Industrial_Demand_MOz" DOUBLE PRECISION,
    "Jewelry_Demand_MOz" DOUBLE PRECISION,
    "Investment_Demand_MOz" DOUBLE PRECISION,
    "Photography_Demand_MOz" DOUBLE PRECISION,
    "Silverware_Demand_MOz" DOUBLE PRECISION,
    "Total_Demand_MOz" DOUBLE PRECISION,
    "Supply_Demand_Balance_MOz" DOUBLE PRECISION,
    "Avg_Price_USD_Oz" DOUBLE PRECISION,
    "Top_Producer_Mexico_MOz" DOUBLE PRECISION,
    "Top_Producer_Peru_MOz" DOUBLE PRECISION,
    "Top_Producer_China_MOz" DOUBLE PRECISION,
    "Solar_Panel_Demand_MOz" DOUBLE PRECISION,
    "EV_Demand_MOz" DOUBLE PRECISION,
    "COMEX_Warehouse_Stocks_MOz" DOUBLE PRECISION,
    "LBMA_Vault_Holdings_MOz" DOUBLE PRECISION
);

DROP TABLE IF EXISTS sentiment_weekly CASCADE;
CREATE TABLE sentiment_weekly (
    "Week_Ending" DATE,
    "Silver_Price_Close" DOUBLE PRECISION,
    "CFTC_Commercial_Long" DOUBLE PRECISION,
    "CFTC_Commercial_Short" DOUBLE PRECISION,
    "CFTC_Commercial_Net" DOUBLE PRECISION,
    "CFTC_NonCommercial_Long" DOUBLE PRECISION,
    "CFTC_NonCommercial_Short" DOUBLE PRECISION,
    "CFTC_NonCommercial_Net" DOUBLE PRECISION,
    "CFTC_Total_Open_Interest" DOUBLE PRECISION,
    "News_Sentiment_Score" DOUBLE PRECISION,
    "Social_Media_Mentions" DOUBLE PRECISION,
    "Google_Trends_Index" DOUBLE PRECISION,
    "Put_Call_Ratio" DOUBLE PRECISION,
    "Implied_Volatility_30D" DOUBLE PRECISION,
    "ETF_SLV_Flow_Millions" DOUBLE PRECISION,
    "Retail_Bullion_Premium_Pct" DOUBLE PRECISION
);
"""
cur.execute(create_tables_sql)
conn.commit()

# 3. Bulk load CSVs via COPY FROM STDIN (fast & permission-free)
csv_table_map = {
    "daily_ohlcv": "silver_daily_ohlcv_2000_2025.csv",
    "futures_contracts": "silver_futures_contracts.csv",
    "macro_monthly": "silver_macroeconomic_monthly.csv",
    "supply_demand_annual": "silver_supply_demand_annual.csv",
    "sentiment_weekly": "silver_sentiment_weekly.csv",
}

for table_name, file_name in csv_table_map.items():
  file_path = os.path.join(DATA_DIR, file_name)
  with open(file_path, "r", encoding="utf-8") as f:
    cur.copy_expert(
        f"COPY {table_name} FROM STDIN WITH (FORMAT csv, HEADER true, DELIMITER ',')",
        f,
    )
conn.commit()

# 4. Run SQL merge & window features in PostgreSQL
merge_sql = """
DROP TABLE IF EXISTS silver_master;

CREATE TABLE silver_master AS
WITH futures_daily AS (
    SELECT
        "Trade_Date" AS trade_date,
        AVG("Futures_Price") AS avg_futures_price,
        AVG("Basis") AS avg_basis,
        AVG("Basis_Pct") AS avg_basis_pct,
        SUM("Open_Interest") AS total_futures_oi,
        SUM("Volume") AS total_futures_vol,
        AVG("Implied_Carry_Rate_Annual") AS avg_implied_carry_rate,
        MIN(CASE WHEN "Months_To_Expiry" >= 1 THEN "Futures_Price" END) AS near_futures_price
    FROM futures_contracts
    GROUP BY "Trade_Date"
),
daily_base AS (
    SELECT
        d."Date" AS trade_date,
        EXTRACT(YEAR FROM d."Date")::INT AS year,
        TO_CHAR(d."Date", 'YYYY-MM') AS year_month,
        d."Open",
        d."High",
        d."Low",
        d."Close",
        d."Adj_Close",
        d."Volume",
        d."VWAP",
        d."Returns_Pct",
        d."Log_Returns",
        d."Dollar_Change",
        d."Intraday_Range",
        d."Intraday_Range_Pct",
        AVG(d."Close") OVER (
            ORDER BY d."Date" ROWS BETWEEN 6 PRECEDING AND CURRENT ROW
        ) AS ma_7,
        AVG(d."Close") OVER (
            ORDER BY d."Date" ROWS BETWEEN 29 PRECEDING AND CURRENT ROW
        ) AS ma_30,
        STDDEV(d."Returns_Pct") OVER (
            ORDER BY d."Date" ROWS BETWEEN 19 PRECEDING AND CURRENT ROW
        ) AS volatility_20d,
        LAG(d."Close", 1) OVER (ORDER BY d."Date") AS prev_close,
        LAG(d."Close", 5) OVER (ORDER BY d."Date") AS close_lag_5,
        LEAD(d."Close", 1) OVER (ORDER BY d."Date") AS next_day_close,
        LEAD(d."Returns_Pct", 1) OVER (ORDER BY d."Date") AS next_day_return_pct
    FROM daily_ohlcv d
),
joined_data AS (
    SELECT
        b.*,
        f.avg_futures_price,
        f.near_futures_price,
        f.avg_basis,
        f.avg_basis_pct,
        f.total_futures_oi,
        f.total_futures_vol,
        f.avg_implied_carry_rate,
        m."Gold_Price_USD",
        m."Silver_Gold_Ratio",
        m."Fed_Funds_Rate",
        m."US_10Y_Yield",
        m."Real_Interest_Rate",
        m."US_CPI_Index",
        m."US_CPI_YoY_Pct",
        m."DXY_Index",
        m."Crude_Oil_WTI",
        m."VIX_Index",
        m."US_M2_Supply_Trillions",
        m."India_Repo_Rate",
        m."USD_INR",
        m."Silver_Price_INR_Per_Kg",
        m."Global_PMI",
        m."US_Unemployment_Rate",
        m."ETF_Silver_Holdings_MOz",
        s."Mine_Production_MOz",
        s."Scrap_Supply_MOz",
        s."Net_Hedging_Supply_MOz",
        s."Total_Supply_MOz",
        s."Industrial_Demand_MOz",
        s."Jewelry_Demand_MOz",
        s."Investment_Demand_MOz",
        s."Photography_Demand_MOz",
        s."Silverware_Demand_MOz",
        s."Total_Demand_MOz",
        s."Supply_Demand_Balance_MOz",
        s."Top_Producer_Mexico_MOz",
        s."Top_Producer_Peru_MOz",
        s."Top_Producer_China_MOz",
        s."Solar_Panel_Demand_MOz",
        s."EV_Demand_MOz",
        s."COMEX_Warehouse_Stocks_MOz",
        s."LBMA_Vault_Holdings_MOz",
        w."CFTC_Commercial_Long",
        w."CFTC_Commercial_Short",
        w."CFTC_Commercial_Net",
        w."CFTC_NonCommercial_Long",
        w."CFTC_NonCommercial_Short",
        w."CFTC_NonCommercial_Net",
        w."CFTC_Total_Open_Interest",
        w."News_Sentiment_Score",
        w."Social_Media_Mentions",
        w."Google_Trends_Index",
        w."Put_Call_Ratio",
        w."Implied_Volatility_30D",
        w."ETF_SLV_Flow_Millions",
        w."Retail_Bullion_Premium_Pct"
    FROM daily_base b
    LEFT JOIN futures_daily f
        ON b.trade_date = f.trade_date
    LEFT JOIN macro_monthly m
        ON b.year_month = TO_CHAR(m."Date", 'YYYY-MM')
    LEFT JOIN supply_demand_annual s
        ON b.year = s."Year"
    LEFT JOIN sentiment_weekly w
        ON b.trade_date = w."Week_Ending"
)
SELECT
    *,
    (ma_7 - ma_30) AS ma_spread_7_30,
    ("Total_Supply_MOz" - "Total_Demand_MOz") AS supply_demand_gap
FROM joined_data
ORDER BY trade_date ASC;
"""
cur.execute(merge_sql)
conn.commit()

# 5. Read back into pandas, forward-fill, and export CSV for Step 3
master_df = pd.read_sql_query(
    "SELECT * FROM silver_master ORDER BY trade_date ASC", conn
)
cur.close()
conn.close()

master_df["trade_date"] = pd.to_datetime(master_df["trade_date"])

ffill_cols = [
    "avg_futures_price",
    "near_futures_price",
    "avg_basis",
    "avg_basis_pct",
    "total_futures_oi",
    "total_futures_vol",
    "avg_implied_carry_rate",
    "CFTC_Commercial_Long",
    "CFTC_Commercial_Short",
    "CFTC_Commercial_Net",
    "CFTC_NonCommercial_Long",
    "CFTC_NonCommercial_Short",
    "CFTC_NonCommercial_Net",
    "CFTC_Total_Open_Interest",
    "News_Sentiment_Score",
    "Social_Media_Mentions",
    "Google_Trends_Index",
    "Put_Call_Ratio",
    "Implied_Volatility_30D",
    "ETF_SLV_Flow_Millions",
    "Retail_Bullion_Premium_Pct",
]
existing_ffill = [c for c in ffill_cols if c in master_df.columns]
master_df[existing_ffill] = master_df[existing_ffill].ffill()

master_df.to_csv(OUT_CSV, index=False)

print("PostgreSQL silver_master created & exported to:", OUT_CSV)
print("Shape:", master_df.shape)
print(
    "Date Range:",
    master_df["trade_date"].min().date(),
    "to",
    master_df["trade_date"].max().date(),
)