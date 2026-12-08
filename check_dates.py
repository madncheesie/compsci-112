
"""
IB Computer Science SL2 — Stock database exploration and linear regression.

Connect to the classroom NAS in PowerShell before running this script.
The classroom database is read-only.
"""

import sqlite3
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ==========================================
# 1. DATABASE SETTINGS
# ==========================================

DB_PATH = Path(
    r"\\192.168.1.95\CS-CLASSROOM\intraday_5m.sqlite"
)

DB_URI = (
    "file:////192.168.1.95/CS-CLASSROOM/"
    "intraday_5m.sqlite?mode=ro&immutable=1"
)

STOCK_TO_EXPLORE = "AAPL"
START_DATE = "2025-01-01"
END_DATE = "2025-02-01"
PREVIEW_ROWS = 15


# ==========================================
# 2. DISPLAY DATABASE INFORMATION
# ==========================================

def show_rows(title, columns, rows):
    print(f"\n=== {title} ===")
    print(" | ".join(columns))

    for row in rows:
        print(" | ".join(str(value) for value in row))


def query(conn, title, sql, params=()):
    cursor = conn.execute(sql, params)

    columns = [item[0] for item in cursor.description]
    rows = cursor.fetchall()

    show_rows(title, columns, rows)

    return rows


# ==========================================
# 3. TRAIN LINEAR REGRESSION MODEL
# ==========================================

def train_regression_model(conn):

    print("\n=== LINEAR REGRESSION MODEL ===")

    sql = """
        SELECT symbol, ts_utc, open, high, low, close, volume
        FROM bars_5m
        WHERE symbol IN ('AAPL', 'MSFT', 'NVDA')
          AND ts_utc >= '2024-01-01'
          AND ts_utc < '2025-07-01'
        ORDER BY symbol, ts_utc
    """

    df = pd.read_sql_query(sql, conn)

    # ==========================================
    # 4. PREPARE DATA
    # ==========================================

    df["ts_utc"] = pd.to_datetime(df["ts_utc"], utc=True)

    df = df.sort_values(
        ["symbol", "ts_utc"]
    ).copy()

    # Remove invalid prices and volumes
    df = df[
        (df["close"] > 0) &
        (df["high"] > 0) &
        (df["low"] > 0) &
        (df["volume"] > 0) &
        (df["high"] >= df["low"])
    ].copy()

    # Identify each trading day
    df["session_date"] = df["ts_utc"].dt.date

    # Group calculations by stock and trading day
    session_groups = ["symbol", "session_date"]

    # ==========================================
    # 5. CALCULATE FEATURES
    # ==========================================

    # Recent 5-minute percentage return
    df["recent_return"] = (
        df.groupby(session_groups)["close"]
        .pct_change() * 100
    )

    # Returns over longer periods
    df["return_3bar"] = (
        df.groupby(session_groups)["close"]
        .pct_change(3) * 100
    )

    df["return_6bar"] = (
        df.groupby(session_groups)["close"]
        .pct_change(6) * 100
    )

    df["return_12bar"] = (
        df.groupby(session_groups)["close"]
        .pct_change(12) * 100
    )

    # Check that the return calculations use
    # consecutive five-minute intervals

    previous_time = (
        df.groupby(session_groups)["ts_utc"].shift(1)
    )

    time_3bar = (
        df.groupby(session_groups)["ts_utc"].shift(3)
    )

    time_6bar = (
        df.groupby(session_groups)["ts_utc"].shift(6)
    )

    time_12bar = (
        df.groupby(session_groups)["ts_utc"].shift(12)
    )

    df.loc[
        df["ts_utc"] - previous_time != pd.Timedelta(minutes=5),
        "recent_return"
    ] = np.nan

    df.loc[
        df["ts_utc"] - time_3bar != pd.Timedelta(minutes=15),
        "return_3bar"
    ] = np.nan

    df.loc[
        df["ts_utc"] - time_6bar != pd.Timedelta(minutes=30),
        "return_6bar"
    ] = np.nan

    df.loc[
        df["ts_utc"] - time_12bar != pd.Timedelta(minutes=60),
        "return_12bar"
    ] = np.nan

    # Percentage high-low range
    df["high_low_range"] = (
        (df["high"] - df["low"]) / df["close"]
    ) * 100

    # Rolling volatility over 12 bars
    df["volatility_12bar"] = (
        df.groupby(session_groups)["recent_return"]
        .transform(lambda x: x.rolling(12).std())
    )

    # Average volume from previous 12 bars
    df["average_volume"] = (
        df.groupby(session_groups)["volume"]
        .transform(
            lambda x: x.shift(1).rolling(12).mean()
        )
    )

    # Relative trading volume
    df["volume_ratio"] = (
        df["volume"] / df["average_volume"]
    )

    # ==========================================
    # 6. CALCULATE FUTURE RETURN
    # ==========================================

    # Closing price 15 minutes into the future
    df["future_close"] = (
        df.groupby("symbol")["close"].shift(-3)
    )

    df["future_ts"] = (
        df.groupby("symbol")["ts_utc"].shift(-3)
    )

    # Calculate future percentage return
    df["future_return"] = (
        (df["future_close"] - df["close"])
        / df["close"]
    ) * 100

    # Only accept predictions exactly 15 minutes ahead
    valid_future = (
        df["future_ts"] - df["ts_utc"]
        == pd.Timedelta(minutes=15)
    )

    df.loc[~valid_future, "future_return"] = np.nan

    # ==========================================
    # 7. CLEAN DATA
    # ==========================================

    features = [
        "recent_return",
        "return_3bar",
        "return_6bar",
        "return_12bar",
        "high_low_range",
        "volatility_12bar",
        "volume_ratio"
    ]

    target = "future_return"

    df = df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    df = df.dropna(
        subset=features + [target, "future_ts"]
    ).copy()

    print("\nCleaned data rows:", len(df))

    # ==========================================
    # 8. TRAINING AND TESTING SPLIT
    # ==========================================

    # Training: January through December 2024
    train = df[
        (df["ts_utc"] >= "2024-01-01") &
        (df["ts_utc"] < "2025-01-01") &
        (df["future_ts"] < "2025-01-01")
    ].copy()

    # Testing: January through June 2025
    test = df[
        (df["ts_utc"] >= "2025-01-01") &
        (df["ts_utc"] < "2025-07-01") &
        (df["future_ts"] < "2025-07-01")
    ].copy()

    print("\n========== DATA SPLITS ==========")

    print("Training rows:", len(train))
    print("Testing rows:", len(test))

    print("\nTraining records by stock:")
    print(train.groupby("symbol").size())

    print("\nTesting records by stock:")
    print(test.groupby("symbol").size())

    if train.empty or test.empty:
        raise ValueError("Training or testing data is empty.")

    # ==========================================
    # 9. TRAIN MODEL
    # ==========================================

    X_train = train[features]
    y_train = train[target]

    X_test = test[features]
    y_test = test[target]

    model = LinearRegression()

    model.fit(X_train, y_train)

    # Generate predictions
    predictions = model.predict(X_test)

    # ==========================================
    # 10. EVALUATE MODEL
    # ==========================================

    mae = mean_absolute_error(
        y_test, predictions
    )

    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    r2 = r2_score(
        y_test, predictions
    )

    # Calculate directional accuracy
    direction_accuracy = np.mean(
        np.sign(y_test) == np.sign(predictions)
    ) * 100

    # Baseline: predict zero return every time
    zero_predictions = np.zeros(len(y_test))

    zero_mae = mean_absolute_error(
        y_test, zero_predictions
    )

    zero_rmse = np.sqrt(
        mean_squared_error(y_test, zero_predictions)
    )

    print("\n========== MODEL EVALUATION ==========")

    print("MAE:", mae)
    print("RMSE:", rmse)
    print("R-squared:", r2)

    print(
        "Directional Accuracy:",
        round(direction_accuracy, 2), "%"
    )

    print("\n========== ZERO-RETURN BASELINE ==========")

    print("Zero-return MAE:", zero_mae)
    print("Zero-return RMSE:", zero_rmse)

    print(
        "Improvement over baseline:",
        round((zero_mae - mae) / zero_mae * 100, 2),
        "%"
    )

    # ==========================================
    # 11. DISPLAY MODEL COEFFICIENTS
    # ==========================================

    print("\n========== MODEL COEFFICIENTS ==========")

    for feature, coefficient in zip(
        features, model.coef_
    ):
        print(feature, ":", coefficient)

    print("Intercept:", model.intercept_)

    # ==========================================
    # 12. ACTUAL VS PREDICTED
    # ==========================================

    print("\n========== ACTUAL VS PREDICTED ==========")

    for actual, predicted in zip(
        y_test.head(10), predictions[:10]
    ):
        print(
            "Actual:", actual,
            "| Predicted:", predicted
        )

    # ==========================================
    # 13. INDIVIDUAL STOCK PERFORMANCE
    # ==========================================

    print("\n========== INDIVIDUAL STOCK PERFORMANCE ==========")

for symbol in ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL"]:
        stock_test = test[
            test["symbol"] == symbol
        ]

        if len(stock_test) < 2:
            print(f"\n{symbol}: Not enough testing data.")
            continue

        stock_predictions = model.predict(
            stock_test[features]
        )

        stock_mae = mean_absolute_error(
            stock_test[target],
            stock_predictions
        )

        stock_r2 = r2_score(
            stock_test[target],
            stock_predictions
        )

        stock_direction = np.mean(
            np.sign(stock_test[target])
            == np.sign(stock_predictions)
        ) * 100

        stock_zero_mae = mean_absolute_error(
            stock_test[target],
            np.zeros(len(stock_test))
        )

        print(f"\n{symbol}")

        print("Model MAE:", stock_mae)
        print("Zero-return MAE:", stock_zero_mae)
        print("R-squared:", stock_r2)

        print(
            "Directional Accuracy:",
            round(stock_direction, 2), "%"
        )

    print("\n========== END OF MODEL ==========")

    results = test.copy()

    results["predicted_return"] = predictions

    return {
        "model": model,
        "features": features,
        "results": results,
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "direction_accuracy": direction_accuracy,
        "zero_mae": zero_mae,
        "zero_rmse": zero_rmse,
        "coefficients": model.coef_,
        "intercept": model.intercept_
    }
# ==========================================
# 14. MAIN PROGRAM
# ==========================================

def main():

    if not DB_PATH.is_file():
        raise FileNotFoundError(
            f"Cannot see {DB_PATH}. Connect to the NAS "
            "using the CS-Students account in PowerShell first."
        )

    # Classroom database is read-only
    with sqlite3.connect(DB_URI, uri=True) as conn:

        conn.execute("PRAGMA query_only = ON")

        # 1. Available tables
        query(conn, "Database tables", """
            SELECT name
            FROM sqlite_master
            WHERE type = 'table'
            ORDER BY name
        """)

        # 2. Database columns
        query(
            conn,
            "bars_5m column names and types",
            "PRAGMA table_info(bars_5m)"
        )

        # 3. Available stocks
        query(conn, "Available stock symbols", """
            SELECT DISTINCT symbol
            FROM bars_5m
            ORDER BY symbol
        """)

        # 4. Historical data
        query(conn, "History available by stock", """
            SELECT symbol,
                   COUNT(*) AS bar_count,
                   MIN(ts_utc) AS first_bar,
                   MAX(ts_utc) AS last_bar
            FROM bars_5m
            GROUP BY symbol
            ORDER BY bar_count DESC
        """)

        # 5. Preview recent stock data
        query(
            conn,
            f"Recent five-minute bars for {STOCK_TO_EXPLORE}",
            """
            SELECT symbol, ts_utc, open, high, low, close, volume
            FROM bars_5m
            WHERE symbol = ?
            ORDER BY ts_utc DESC
            LIMIT ?
            """,
            (STOCK_TO_EXPLORE, PREVIEW_ROWS)
        )

        # 6. Explore selected date range
        query(
            conn,
            f"{STOCK_TO_EXPLORE}: chosen date range",
            """
            SELECT symbol, ts_utc, open, high, low, close, volume
            FROM bars_5m
            WHERE symbol = ?
              AND ts_utc >= ?
              AND ts_utc < ?
            ORDER BY ts_utc ASC
            LIMIT ?
            """,
            (
                STOCK_TO_EXPLORE,
                START_DATE,
                END_DATE,
                PREVIEW_ROWS
            )
        )

        # 7. Summarize stock data
        query(
            conn,
            f"{STOCK_TO_EXPLORE}: period summary",
            """
            SELECT symbol,
                   COUNT(*) AS bar_count,
                   MIN(ts_utc) AS first_bar,
                   MAX(ts_utc) AS last_bar,
                   MIN(low) AS lowest_price,
                   MAX(high) AS highest_price,
                   AVG(volume) AS average_bar_volume
            FROM bars_5m
            WHERE symbol = ?
              AND ts_utc >= ?
              AND ts_utc < ?
            GROUP BY symbol
            """,
            (STOCK_TO_EXPLORE, START_DATE, END_DATE)
        )

        # 8. Train and evaluate regression model
        train_regression_model(conn)

    print("\nExploration and model training complete.")


if __name__ == "__main__":
    main()
