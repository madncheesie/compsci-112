"""Live linear-regression predictions with guarded Alpaca PAPER buys only.

This script is paper-only (TradingClient(..., paper=True)). It never connects
 to a live brokerage account and never submits short-sale or sell orders.
Orders are submitted only when a prediction clears a conservative error-based
threshold. A tiny prediction is treated as HOLD, not as a trading signal.
"""

import os
import math
import pandas as pd
import numpy as np
from dotenv import load_dotenv

from alpaca.data.enums import DataFeed
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderSide, TimeInForce, QueryOrderStatus
from alpaca.trading.requests import MarketOrderRequest, GetOrdersRequest

SYMBOLS = ["AAPL", "MSFT", "NVDA"]
DEFAULT_NOTIONAL_USD = 10.0
DEFAULT_MIN_SIGNAL_PCT = 0.25


def make_live_features(bars: pd.DataFrame) -> pd.DataFrame:
    """Build predictor columns using the same calculations as training."""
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

    minutes = market_time.dt.hour * 60 + market_time.dt.minute
    df["minutes_since_open"] = minutes - (9 * 60 + 30)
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
        raise RuntimeError("Missing APCA_API_KEY_ID or APCA_API_SECRET_KEY.")

    # This switch must be explicitly true in the GitHub workflow to place
    # simulated orders. The client is still hard-coded to paper=True below.
    enable_orders = os.getenv("ENABLE_PAPER_ORDERS", "false").lower() == "true"
    order_notional = float(os.getenv("PAPER_ORDER_NOTIONAL_USD", str(DEFAULT_NOTIONAL_USD)))
    min_signal_pct = float(os.getenv("MIN_SIGNAL_PCT", str(DEFAULT_MIN_SIGNAL_PCT)))
    if not math.isfinite(order_notional) or not (1 <= order_notional <= 25):
        raise ValueError("PAPER_ORDER_NOTIONAL_USD must be between $1 and $25.")
    if not math.isfinite(min_signal_pct) or min_signal_pct <= 0:
        raise ValueError("MIN_SIGNAL_PCT must be a positive percentage value.")

    trading = TradingClient(api_key, secret_key, paper=True)
    account = trading.get_account()
    print("\n========== ALPACA PAPER ACCOUNT ==========")
    print("Account status:", account.status)
    print("Trading mode: PAPER ONLY")
    print("Paper order execution enabled:", enable_orders)
    print("Buying power:", account.buying_power)

    print("\n========== LOAD EXISTING LINEAR REGRESSION MODEL ==========")
    import linear_regression as lr
    print("Selected model:", lr.best_name)
    print("Features:", lr.best_features)

    # Use at least twice the model's final-test MAE as the minimum signal.
    # This avoids treating predictions smaller than typical model error as trades.
    model_mae = float(lr.final_metrics["mae"])
    effective_threshold = max(min_signal_pct, 2.0 * model_mae)
    print(f"Final-test MAE: {model_mae:.5f} percentage points")
    print(f"Minimum absolute prediction to consider a BUY: {effective_threshold:.5f}%")

    now_utc = pd.Timestamp.now(tz="UTC")
    end_utc = now_utc.floor("5min")
    start_utc = end_utc - pd.Timedelta(days=7)
    print("\n========== FETCH RECENT ALPACA MARKET DATA ==========")
    print("Symbols:", ", ".join(SYMBOLS), "| Feed: IEX")

    data_client = StockHistoricalDataClient(api_key, secret_key)
    request = StockBarsRequest(
        symbol_or_symbols=SYMBOLS,
        timeframe=TimeFrame(5, TimeFrameUnit.Minute),
        start=start_utc.to_pydatetime(),
        end=end_utc.to_pydatetime(),
        feed=DataFeed.IEX,
    )
    bar_frame = data_client.get_stock_bars(request).df
    if bar_frame is None or bar_frame.empty:
        raise RuntimeError("Alpaca returned no recent bars; check market-data access and market hours.")

    bars = bar_frame.reset_index()
    required = ["symbol", "timestamp", "open", "high", "low", "close", "volume"]
    missing = [name for name in required if name not in bars.columns]
    if missing:
        raise RuntimeError(f"Alpaca data is missing columns: {missing}")
    bars = bars[required].copy()
    bars["timestamp"] = pd.to_datetime(bars["timestamp"], utc=True)
    ny_time = bars["timestamp"].dt.tz_convert("America/New_York")
    minute_of_day = ny_time.dt.hour * 60 + ny_time.dt.minute
    bars = bars[(minute_of_day >= 570) & (minute_of_day < 960)].copy()
    if bars.empty:
        raise RuntimeError("No regular-session bars returned. Run during US market hours.")

    live = make_live_features(bars)
    features = list(lr.best_features)
    missing_features = [name for name in features if name not in live.columns]
    if missing_features:
        raise RuntimeError(f"Live feature engineering is missing: {missing_features}")
    live = live.dropna(subset=features + ["close"])
    common = live.groupby("timestamp")["symbol"].nunique()
    common_times = common[common == len(SYMBOLS)].index
    if len(common_times) == 0:
        raise RuntimeError("No synchronized complete bars for all three stocks.")

    latest_timestamp = common_times.max()
    latest = live[live["timestamp"] == latest_timestamp].copy()
    latest = latest.set_index("symbol").loc[SYMBOLS].reset_index()
    latest["predicted_return"] = lr.final_model.predict(latest[features])
    latest["predicted_price"] = latest["close"] * (1 + latest["predicted_return"] / 100)

    print("\n========== LIVE 15-MINUTE PREDICTIONS ==========")
    print("Latest completed common bar:", latest_timestamp)
    print("Horizon: 15 minutes (three five-minute bars)")
    for _, row in latest.iterrows():
        signal = "BUY CANDIDATE" if row["predicted_return"] >= effective_threshold else "HOLD"
        print(f"\n{row['symbol']}")
        print(f"  Close:             ${row['close']:.2f}")
        print(f"  Predicted return:  {row['predicted_return']:+.5f}%")
        print(f"  Implied price:     ${row['predicted_price']:.2f}")
        print(f"  Model signal:      {signal}")

    print("\n========== PAPER ORDER EXECUTION ==========")
    if not enable_orders:
        print("Orders disabled. Set ENABLE_PAPER_ORDERS=true to enable paper buys.")
        return

    # Existing positions and open orders prevent repeated purchases.
    positions = {p.symbol: p for p in trading.get_all_positions()}
    open_orders = trading.get_orders(
        filter=GetOrdersRequest(status=QueryOrderStatus.OPEN, symbols=SYMBOLS)
    )
    open_symbols = {order.symbol for order in open_orders}
    submitted = 0

    for _, row in latest.iterrows():
        symbol = row["symbol"]
        predicted = float(row["predicted_return"])
        if predicted < effective_threshold:
            print(f"{symbol}: HOLD — prediction does not clear the threshold.")
            continue
        if symbol in positions:
            print(f"{symbol}: SKIP — a position already exists ({positions[symbol].qty} shares).")
            continue
        if symbol in open_symbols:
            print(f"{symbol}: SKIP — an open order already exists.")
            continue
        if str(account.status).upper().endswith("RESTRICTED"):
            print(f"{symbol}: SKIP — Alpaca account is restricted.")
            continue

        order = trading.submit_order(
            order_data=MarketOrderRequest(
                symbol=symbol,
                notional=order_notional,
                side=OrderSide.BUY,
                time_in_force=TimeInForce.DAY,
                client_order_id=f"lrpaper-{symbol}-{latest_timestamp.strftime('%Y%m%d%H%M')}",
            )
        )
        submitted += 1
        print(f"{symbol}: PAPER BUY submitted — ${order_notional:.2f} notional; order ID {order.id}; status {order.status}.")

    print(f"\nPaper buy orders submitted: {submitted}")
    print("Safety: paper account only; long-only; no short sales; no automatic sells.")


if __name__ == "__main__":
    main()
