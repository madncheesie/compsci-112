import sqlite3
import pandas as pd
import numpy as np

# Connect to the classroom database (read-only)
DB_URI = "file:////192.168.1.95/CS-CLASSROOM/intraday_5m.sqlite?mode=ro&immutable=1"

conn = sqlite3.connect(DB_URI, uri=True)

# Load the three stocks from 2024 and 2025
query = """
SELECT symbol, ts_utc, open, high, low, close, volume
FROM bars_5m
WHERE symbol IN ('AAPL', 'MSFT', 'NVDA')
  AND ts_utc >= '2024-01-01'
  AND ts_utc < '2025-07-01'
ORDER BY symbol, ts_utc;
"""

df = pd.read_sql_query(query, conn)
conn.close()

# Convert timestamps
df["ts_utc"] = pd.to_datetime(df["ts_utc"], utc=True)

# Calculate features separately for each stock
df = df.sort_values(["symbol", "ts_utc"])

df["recent_return"] = (
    df.groupby("symbol")["close"].pct_change() * 100
)

df["high_low_range"] = df["high"] - df["low"]

# Calculate the closing price three bars (15 minutes) ahead
df["future_close"] = df.groupby("symbol")["close"].shift(-3)

# Calculate the prediction target as a percentage return
df["future_return"] = (
    (df["future_close"] - df["close"]) / df["close"]
) * 100

# Keep only rows with all required values
df = df.dropna(
    subset=[
        "recent_return",
        "high_low_range",
        "future_return"
    ]
)

# Separate training and testing data
train = df[
    (df["ts_utc"] >= "2024-01-01") &
    (df["ts_utc"] < "2025-01-01")
].copy()

test = df[
    (df["ts_utc"] >= "2025-01-01") &
    (df["ts_utc"] < "2025-07-01")
].copy()

print("Training rows:", len(train))
print("Testing rows:", len(test))

print("\nTraining data by stock:")
print(train.groupby("symbol").size())

print("\nTesting data by stock:")
print(test.groupby("symbol").size())