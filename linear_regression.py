
import sqlite3
import pandas as pd
import numpy as np

from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ==========================================
# 1. CONNECT TO DATABASE
# ==========================================

DB_URI = "file:////192.168.1.95/CS-CLASSROOM/intraday_5m.sqlite?mode=ro&immutable=1"

conn = sqlite3.connect(DB_URI, uri=True)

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

df["ts_utc"] = pd.to_datetime(df["ts_utc"], utc=True)
df = df.sort_values(["symbol", "ts_utc"]).copy()

# ==========================================
# 2. CALCULATE FEATURES
# ==========================================

# Most recent 5-minute return
df["recent_return"] = (
    df.groupby("symbol")["close"].pct_change() * 100
)

# Returns over longer time periods
df["return_3bar"] = (
    df.groupby("symbol")["close"].pct_change(3) * 100
)

df["return_6bar"] = (
    df.groupby("symbol")["close"].pct_change(6) * 100
)

df["return_12bar"] = (
    df.groupby("symbol")["close"].pct_change(12) * 100
)

# Price range within each bar
df["high_low_range"] = df["high"] - df["low"]

# Recent volatility
df["volatility_12bar"] = (
    df.groupby("symbol")["recent_return"]
    .transform(lambda x: x.rolling(12).std())
)

# Compare current volume with previous 12-bar average
df["average_volume"] = (
    df.groupby("symbol")["volume"]
    .transform(lambda x: x.shift(1).rolling(12).mean())
)

df["volume_ratio"] = df["volume"] / df["average_volume"]

# ==========================================
# 3. CALCULATE 15-MINUTE FUTURE RETURN
# ==========================================

df["future_close"] = (
    df.groupby("symbol")["close"].shift(-3)
)

df["future_ts"] = (
    df.groupby("symbol")["ts_utc"].shift(-3)
)

df["future_return"] = (
    (df["future_close"] - df["close"]) / df["close"]
) * 100

# ==========================================
# 4. DATA QUALITY CHECKS
# ==========================================

print("\n========== DATA QUALITY CHECKS ==========")

print("\n1. Missing values:")
print(df[[
    "open", "high", "low", "close", "volume",
    "recent_return", "future_return"
]].isna().sum())

print("\n2. Duplicate timestamps:")
duplicates = df.duplicated(
    subset=["symbol", "ts_utc"]
).sum()

print("Total duplicate rows:", duplicates)

print(df.groupby("symbol").apply(
    lambda stock: stock.duplicated(
        subset=["ts_utc"]
    ).sum()
))

print("\n3. Prediction time intervals:")

df["future_interval"] = df["future_ts"] - df["ts_utc"]

print(df["future_interval"].value_counts().head(10))

exact_15 = (
    df["future_interval"] == pd.Timedelta(minutes=15)
).sum()

total_intervals = df["future_interval"].notna().sum()

print("Exactly 15 minutes ahead:", exact_15)
print("Total available intervals:", total_intervals)

if total_intervals > 0:
    print(
        "Percentage exactly 15 minutes:",
        round(exact_15 / total_intervals * 100, 2),
        "%"
    )

print("\n4. Invalid prices:")

price_columns = ["open", "high", "low", "close"]

print("Zero or negative prices:")
print((df[price_columns] <= 0).sum())

print("High lower than low:", (df["high"] < df["low"]).sum())

print(
    "High lower than open or close:",
    (df["high"] < df[["open", "close"]].max(axis=1)).sum()
)

print(
    "Low higher than open or close:",
    (df["low"] > df[["open", "close"]].min(axis=1)).sum()
)

print("\n5. Volume checks:")
print("Negative volume:", (df["volume"] < 0).sum())
print("Zero volume:", (df["volume"] == 0).sum())

print("\n6. Rows by stock:")
print(df.groupby("symbol").size())

print("\n========== END DATA QUALITY CHECKS ==========\n")

# ==========================================
# 5. CLEAN DATA
# ==========================================

df = df.dropna(
    subset=[
        "recent_return",
        "return_3bar",
        "return_6bar",
        "return_12bar",
        "high_low_range",
        "volatility_12bar",
        "volume_ratio",
        "future_return",
        "future_ts"
    ]
).copy()

# Keep only observations with an exact 15-minute target
df = df[
    df["future_ts"] - df["ts_utc"]
    == pd.Timedelta(minutes=15)
].copy()

# ==========================================
# 6. SPLIT TRAINING, VALIDATION, AND TESTING
# ==========================================

# Training: January through October 2024
fit_train = df[
    (df["ts_utc"] >= "2024-01-01") &
    (df["ts_utc"] < "2024-11-01") &
    (df["future_ts"] < "2024-11-01")
].copy()

# Validation: November through December 2024
validation = df[
    (df["ts_utc"] >= "2024-11-01") &
    (df["ts_utc"] < "2025-01-01") &
    (df["future_ts"] < "2025-01-01")
].copy()

# Final training data: all of 2024
train = df[
    (df["ts_utc"] >= "2024-01-01") &
    (df["ts_utc"] < "2025-01-01") &
    (df["future_ts"] < "2025-01-01")
].copy()

# Final testing: January through June 2025
test = df[
    (df["ts_utc"] >= "2025-01-01") &
    (df["ts_utc"] < "2025-07-01") &
    (df["future_ts"] < "2025-07-01")
].copy()

print("\n========== DATA SPLITS ==========")

print("Model training rows:", len(fit_train))
print("Validation rows:", len(validation))
print("Final training rows:", len(train))
print("Final testing rows:", len(test))

print("\nFinal training data by stock:")
print(train.groupby("symbol").size())

print("\nTesting data by stock:")
print(test.groupby("symbol").size())

# ==========================================
# 7. SELECT FEATURES
# ==========================================

features = [
    "close",
    "recent_return",
    "high_low_range",
    "volume",
    "return_3bar",
    "return_6bar",
    "return_12bar",
    "volatility_12bar",
    "volume_ratio"
]

target = "future_return"

# Test different combinations of features
feature_sets = {
    "All 9 features": features,

    "Original 4 features": [
        "close",
        "recent_return",
        "high_low_range",
        "volume"
    ],

    "Returns and volatility": [
        "recent_return",
        "return_3bar",
        "return_6bar",
        "return_12bar",
        "volatility_12bar"
    ],

    "Momentum and volume": [
        "return_3bar",
        "return_6bar",
        "return_12bar",
        "volume_ratio"
    ]
}

# ==========================================
# 8. COMPARE FEATURE COMBINATIONS
# ==========================================

print("\n========== FEATURE COMPARISON ==========")

results = []

for name, selected_features in feature_sets.items():

    X_fit = fit_train[selected_features]
    y_fit = fit_train[target]

    X_val = validation[selected_features]
    y_val = validation[target]

    # Train Linear Regression
    model = LinearRegression()
    model.fit(X_fit, y_fit)

    # Make validation predictions
    predictions = model.predict(X_val)

    # Calculate metrics
    mae = mean_absolute_error(y_val, predictions)

    rmse = np.sqrt(
        mean_squared_error(y_val, predictions)
    )

    r2 = r2_score(y_val, predictions)

    results.append({
        "name": name,
        "features": selected_features,
        "mae": mae,
        "rmse": rmse,
        "r2": r2
    })

    print("\nModel:", name)
    print("Features:", selected_features)
    print("Validation MAE:", mae)
    print("Validation RMSE:", rmse)
    print("Validation R-squared:", r2)

# ==========================================
# 9. SELECT BEST FEATURE COMBINATION
# ==========================================

best_result = min(results, key=lambda result: result["mae"])

best_name = best_result["name"]
best_features = best_result["features"]

print("\n========== BEST FEATURE COMBINATION ==========")

print("Best model:", best_name)
print("Selected features:", best_features)
print("Validation MAE:", best_result["mae"])

# ==========================================
# 10. TRAIN FINAL LINEAR REGRESSION MODEL
# ==========================================

X_train = train[best_features]
y_train = train[target]

X_test = test[best_features]
y_test = test[target]

final_model = LinearRegression()
final_model.fit(X_train, y_train)

# Generate final predictions
test_predictions = final_model.predict(X_test)

# ==========================================
# 11. FINAL MODEL EVALUATION
# ==========================================

mae = mean_absolute_error(y_test, test_predictions)

rmse = np.sqrt(
    mean_squared_error(y_test, test_predictions)
)

r2 = r2_score(y_test, test_predictions)

print("\n========== FINAL LINEAR REGRESSION RESULTS ==========")

print("Selected features:", best_name)
print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))

print("Mean Absolute Error:", mae)
print("Root Mean Squared Error:", rmse)
print("R-squared:", r2)

# ==========================================
# 12. DISPLAY MODEL COEFFICIENTS
# ==========================================

print("\nModel coefficients:")

for feature, coefficient in zip(
    best_features,
    final_model.coef_
):
    print(feature, ":", coefficient)

# ==========================================
# 13. ACTUAL VS PREDICTED RETURNS
# ==========================================

print("\nActual vs Predicted:")

for actual, predicted in zip(
    y_test.head(10),
    test_predictions[:10]
):
    print(
        "Actual:", actual,
        "| Predicted:", predicted
    )

# ==========================================
# 14. INDIVIDUAL STOCK PERFORMANCE
# ==========================================

print("\n========== INDIVIDUAL STOCK PERFORMANCE ==========")

for symbol in ["AAPL", "MSFT", "NVDA"]:

    stock_test = test[test["symbol"] == symbol]

    stock_predictions = final_model.predict(
        stock_test[best_features]
    )

    stock_mae = mean_absolute_error(
        stock_test[target],
        stock_predictions
    )

    stock_r2 = r2_score(
        stock_test[target],
        stock_predictions
    )

    # Baseline: predict zero return every time
    zero_predictions = np.zeros(len(stock_test))

    zero_mae = mean_absolute_error(
        stock_test[target],
        zero_predictions
    )

    print(f"\n{symbol}")
    print("Model MAE:", stock_mae)
    print("Zero-return MAE:", zero_mae)
    print("R-squared:", stock_r2)

print("\n========== END OF PROGRAM ==========")
