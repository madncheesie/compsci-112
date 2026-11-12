
import sqlite3
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DB_PATH = Path(r"\\192.168.1.95\CS-CLASSROOM\intraday_5m.sqlite")
DB_URI = "file:////192.168.1.95/CS-CLASSROOM/intraday_5m.sqlite?mode=ro&immutable=1"

STOCK_TO_EXPLORE = "AAPL"
START_DATE = "2025-01-01"
END_DATE = "2025-02-01"
PREVIEW_ROWS = 15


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

    df["ts_utc"] = pd.to_datetime(df["ts_utc"], utc=True)
    df = df.sort_values(["symbol", "ts_utc"]).copy()

    # Group by stock and trading date
    df["session_date"] = df["ts_utc"].dt.date
    groups = df.groupby(["symbol", "session_date"], sort=False)

    # Calculate returns
    df["previous_time"] = groups["ts_utc"].shift(1)
    df["recent_return"] = groups["close"].pct_change() * 100

    df["return_3bar"] = groups["close"].pct_change(3) * 100
    df["return_6bar"] = groups["close"].pct_change(6) * 100
    df["return_12bar"] = groups["close"].pct_change(12) * 100

    # Calculate price range and volatility
    df["high_low_range"] = (
        (df["high"] - df["low"]) / df["close"]
    ) * 100

    df["volatility_12bar"] = (
        groups["recent_return"]
        .rolling(12)
        .std()
        .reset_index(level=[0, 1], drop=True)
    )

    # Calculate relative trading volume
    df["average_volume"] = (
        groups["volume"]
        .rolling(12)
        .mean()
        .reset_index(level=[0, 1], drop=True)
    )

    df["volume_ratio"] = df["volume"] / df["average_volume"]

    # Find closing price 15 minutes ahead
    df["future_time"] = groups["ts_utc"].shift(-3)
    df["future_close"] = groups["close"].shift(-3)

    valid_previous = (
        df["ts_utc"] - df["previous_time"]
        == pd.Timedelta(minutes=5)
    )

    valid_future = (
        df["future_time"] - df["ts_utc"]
        == pd.Timedelta(minutes=15)
    )

    # Calculate future percentage return
    df["future_return"] = (
        (df["future_close"] - df["close"]) / df["close"]
    ) * 100

    df.loc[~valid_previous, "recent_return"] = np.nan
    df.loc[~valid_future, "future_return"] = np.nan

    features = [
        "recent_return",
        "return_3bar",
        "return_6bar",
        "return_12bar",
        "high_low_range",
        "volatility_12bar",
        "volume_ratio"
    ]

    df = df.dropna(
        subset=features + ["future_return"]
    )

    # Separate training and testing data
    train = df[
        (df["ts_utc"] >= "2024-01-01") &
        (df["ts_utc"] < "2025-01-01") &
        (df["future_time"] < "2025-01-01")
    ].copy()

    test = df[
        (df["ts_utc"] >= "2025-01-01") &
        (df["ts_utc"] < "2025-07-01") &
        (df["future_time"] < "2025-07-01")
    ].copy()

    X_train = train[features]
    y_train = train["future_return"]

    X_test = test[features]
    y_test = test["future_return"]

    print("\nTraining rows:", len(train))
    print("Testing rows:", len(test))

    print("\nTraining records by stock:")
    print(train.groupby("symbol").size())

    print("\nTesting records by stock:")
    print(test.groupby("symbol").size())

    # Train model
    model = LinearRegression()
    model.fit(X_train, y_train)

    # Predict future returns
    predictions = model.predict(X_test)

    # Evaluate model
    print("\n=== MODEL EVALUATION ===")
    print("MAE:", mean_absolute_error(y_test, predictions))
    print("RMSE:", np.sqrt(mean_squared_error(y_test, predictions)))
    print("R-squared:", r2_score(y_test, predictions))

    # Display coefficients
    print("\n=== MODEL COEFFICIENTS ===")
    for feature, coefficient in zip(features, model.coef_):
        print(f"{feature}: {coefficient}")

    print("Intercept:", model.intercept_)


def main():
    if not DB_PATH.is_file():
        raise FileNotFoundError(
            f"Cannot see {DB_PATH}. Connect to the NAS using the CS-Students "
            "account in PowerShell first."
        )

    # The classroom database is read-only.
    with sqlite3.connect(DB_URI, uri=True) as conn:
        conn.execute("PRAGMA query_only = ON")

        # 1. Database tables
        query(conn, "Database tables", """
            SELECT name FROM sqlite_master
            WHERE type = 'table'
            ORDER BY name
        """)

        # 2. Column names and types
        query(conn, "bars_5m column names and types",
              "PRAGMA table_info(bars_5m)")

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

        # 5. Preview recent bars
        query(conn, f"Recent five-minute bars for {STOCK_TO_EXPLORE}", """
            SELECT symbol, ts_utc, open, high, low, close, volume
            FROM bars_5m
            WHERE symbol = ?
            ORDER BY ts_utc DESC
            LIMIT ?
        """, (STOCK_TO_EXPLORE, PREVIEW_ROWS))

        # 6. Explore chosen date range
        query(conn, f"{STOCK_TO_EXPLORE}: chosen date range", """
            SELECT symbol, ts_utc, open, high, low, close, volume
            FROM bars_5m
            WHERE symbol = ?
              AND ts_utc >= ?
              AND ts_utc < ?
            ORDER BY ts_utc ASC
            LIMIT ?
        """, (STOCK_TO_EXPLORE, START_DATE, END_DATE, PREVIEW_ROWS))

        # 7. Compare price range and volume
        query(conn, f"{STOCK_TO_EXPLORE}: period summary", """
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
        """, (STOCK_TO_EXPLORE, START_DATE, END_DATE))

        # 8. Train regression model
        train_regression_model(conn)

    print("\nExploration and model training complete.")


if __name__ == "__main__":
    main()
