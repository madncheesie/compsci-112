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
df["future_ts"] = df.groupby("symbol")["ts_utc"].shift(-3)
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
# Import machine learning tools
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Select model features
features = [
    "close",
    "recent_return",
    "high_low_range",
    "volume"
]

target = "future_return"

X_train = train[features]
y_train = train[target]

X_test = test[features]
y_test = test[target]

# Create and train the model
model = LinearRegression()
model.fit(X_train, y_train)

# Generate predictions
predictions = model.predict(X_test)

# Evaluate model performance
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("\n=== Linear Regression Results ===")
print("Mean Absolute Error:", mae)
print("Root Mean Squared Error:", rmse)
print("R-squared:", r2)

# Display model coefficients
print("\nModel coefficients:")
for feature, coefficient in zip(features, model.coef_):
    print(feature, ":", coefficient)

# Compare actual and predicted returns
print("\nActual vs Predicted:")
for actual, predicted in zip(y_test.head(10), predictions[:10]):
    print("Actual:", actual, "| Predicted:", predicted)