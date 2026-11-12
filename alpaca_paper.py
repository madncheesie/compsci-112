"""Fetch recent Alpaca bars and display live linear-regression predictions.

This version is intentionally prediction-only: it does NOT submit orders.
It reuses the trained model and feature selection from linear_regression.py.
"""

import os
from datetime import timedelta

import numpy as np
import pandas as pd
from dotenv import load_dotenv

from alpaca.data.enums import DataFeed
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from alpaca.trading.client import TradingClient

SYMBOLS = ["AAPL", "MSFT", "NVDA"]


def make_live_features(bars: pd.DataFrame) -> pd.DataFrame:
    """Create the same predictor columns used by linear_regression.py."""
    df = bars.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.sort_values(["symbol", "timestamp"]).reset_index(drop=True)

    market_time = df["timestamp"].dt.tz_convert("America/New_York")
    df["session_date"] = market_time.dt.date
    groups = df.groupby(["symbol", "session_date"], sort=False)

    df["recent_return"] = groups["close"].pct_change() * 100
    df["return_3bar"] = groups["close"].pct_change(3) * 100
    df["return_6bar"] = groups["close"].pct_change(6) * 100
    df["return_12bar"] = groups["close"].pct_change(12) * 100

    df["high_low_range"] = (df["high"] - df["low"]) / df["close"] * 100
    df["volatility_12bar"] = groups["recent_return"].transform(
        lambda values: values.rolling(12).std()
    )
    df["average_volume"] = groups["volume"].transform(
        lambda values: values.shift(1).rolling(12).mean()
    )
    df["volume_ratio"] = df["volume"] / df["average_volume"]

    same_time_returns = df.groupby("timestamp")["recent_return"]
    total_returns = same_time_returns.transform("sum")
    stock_count = same_time_returns.transform("count")
    df["market_return"] = np.where(
        stock_count > 1,
        (total_returns - df["recent_return"]) / (stock_count - 1),
        np.nan,
    )
    df["relative_return"] = df["recent_return"] - df["market_return"]

    minutes_after_midnight = market_time.dt.hour * 60 + market_time.dt.minute
    df["minutes_since_open"] = minutes_after_midnight - (9 * 60 + 30)
    df["session_progress"] = df["minutes_since_open"] / 390
    df["time_sin"] = np.sin(2 * np.pi * df["minutes_since_open"] / 390)
    df["time_cos"] = np.cos(2 * np.pi * df["minutes_since_open"] / 390)
    df["opening_period"] = (
        (df["minutes_since_open"] >= 0)
        & (df["minutes_since_open"] < 60)
    ).astype(int)
    df["closing_period"] = (
        (df["minutes_since_open"] >= 330)
        & (df["minutes_since_open"] < 390)
    ).astype(int)

    return df


def main() -> None:
    load_dotenv()
    api_key = os.getenv("APCA_API_KEY_ID")
    secret_key = os.getenv("APCA_API_SECRET_KEY")
    if not api_key or not secret_key:
        raise RuntimeError(
            "Missing APCA_API_KEY_ID or APCA_API_SECRET_KEY GitHub secret."
        )

    print("\n========== ALPACA PAPER ACCOUNT ==========")
    trading_client = TradingClient(api_key, secret_key, paper=True)
    account = trading_client.get_account()
    print("Account status:", account.status)
    print("Trading mode: PAPER (no real-money orders will be sent)")

    print("\n========== LOAD EXISTING LINEAR REGRESSION MODEL ==========")
    import linear_regression as lr

    print("Selected model:", lr.best_name)
    print("Selected features:", lr.best_features)

    # Request completed five-minute bars. Ending at the current five-minute
    # boundary avoids using a still-forming bar as if it were complete.
    now_utc = pd.Timestamp.now(tz="UTC")
    end_utc = now_utc.floor("5min")
    start_utc = end_utc - pd.Timedelta(days=7)

    print("\n========== FETCH RECENT ALPACA MARKET DATA ==========")
    print("Symbols:", ", ".join(SYMBOLS))
    print("Feed: IEX")
    print("Request window:", start_utc, "through", end_utc)

    data_client = StockHistoricalDataClient(api_key, secret_key)
    request = StockBarsRequest(
        symbol_or_symbols=SYMBOLS,
        timeframe=TimeFrame(5, TimeFrameUnit.Minute),
        start=start_utc.to_pydatetime(),
        end=end_utc.to_pydatetime(),
        feed=DataFeed.IEX,
    )
    bar_set = data_client.get_stock_bars(request)
    bars = bar_set.df

    if bars is None or bars.empty:
        raise RuntimeError(
            "Alpaca returned no bars. Check the market-data feed permissions "
            "and whether recent market data is available."
        )

    bars = bars.reset_index()
    bars = bars.rename(columns={"timestamp": "timestamp"})
    required_columns = ["symbol", "timestamp", "open", "high", "low", "close", "volume"]
    missing = [column for column in required_columns if column not in bars.columns]
    if missing:
        raise RuntimeError(f"Alpaca response is missing columns: {missing}")

    bars = bars[required_columns].copy()
    bars["timestamp"] = pd.to_datetime(bars["timestamp"], utc=True)

    # Match the training model's regular US market-session feature logic.
    ny_time = bars["timestamp"].dt.tz_convert("America/New_York")
    minutes = ny_time.dt.hour * 60 + ny_time.dt.minute
    bars = bars[(minutes >= 9 * 60 + 30) & (minutes < 16 * 60)].copy()

    if bars.empty:
        raise RuntimeError(
            "No regular-session bars were returned in the requested window. "
            "Try the workflow during US market hours."
        )

    live = make_live_features(bars)
    feature_columns = list(lr.best_features)
    missing_features = [column for column in feature_columns if column not in live.columns]
    if missing_features:
        raise RuntimeError(f"Live feature engineering is missing: {missing_features}")

    live = live.dropna(subset=feature_columns + ["close"])
    # Use the latest timestamp at which all three symbols have valid features.
    complete_times = (
        live.groupby("timestamp")["symbol"].nunique()
        .loc[lambda counts: counts == len(SYMBOLS)]
    )
    if complete_times.empty:
        raise RuntimeError(
            "Not enough synchronized recent bars to calculate every model feature "
            "for AAPL, MSFT, and NVDA. The script needs at least 13 completed "
            "regular-session bars per stock and matching timestamps."
        )

    latest_timestamp = complete_times.index.max()
    latest_rows = live[live["timestamp"] == latest_timestamp].copy()
    latest_rows = latest_rows.set_index("symbol").loc[SYMBOLS].reset_index()

    predicted_returns = lr.final_model.predict(latest_rows[feature_columns])
    latest_rows["predicted_return"] = predicted_returns
    latest_rows["predicted_price"] = latest_rows["close"] * (
        1 + latest_rows["predicted_return"] / 100
    )

    print("\n========== LIVE 15-MINUTE PREDICTIONS ==========")
    print("Latest completed common bar:", latest_timestamp)
    print("Prediction horizon: 15 minutes (3 five-minute bars)")
    print("\nNOTE: Predictions are estimates, not guaranteed outcomes.")

    for _, row in latest_rows.iterrows():
        print(f"\n{row['symbol']}")
        print(f"  Latest bar close:       ${row['close']:.2f}")
        print(f"  Predicted return:       {row['predicted_return']:+.5f}%")
        print(f"  Implied future price:   ${row['predicted_price']:.2f}")
        direction = "positive estimate" if row["predicted_return"] > 0 else (
            "negative estimate" if row["predicted_return"] < 0 else "zero estimate"
        )
        print(f"  Prediction direction:   {direction}")

    print("\n========== ORDER STATUS ==========")
    print("Orders submitted: 0")
    print("This is prediction-only mode. No buy or sell orders were placed.")


if __name__ == "__main__":
    main()
