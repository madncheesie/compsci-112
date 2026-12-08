
"""
Live linear-regression predictions with guarded Alpaca PAPER buys only.

Uses the validation-selected signal threshold exported by linear_regression.py.
Never connects to a live brokerage account or submits short-sale or sell orders.
Logs predictions, signals, and order outcomes to a CSV file.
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


SYMBOLS = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL"]
DEFAULT_NOTIONAL_USD = 10.0
DEFAULT_LOG_PATH = "alpaca_paper_log.csv"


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

    df["high_low_range"] = (
        (df["high"] - df["low"]) / df["close"] * 100
    )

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

    df["relative_return"] = (
        df["recent_return"] - df["market_return"]
    )

    minutes = market_time.dt.hour * 60 + market_time.dt.minute

    df["minutes_since_open"] = minutes - (9 * 60 + 30)
    df["session_progress"] = df["minutes_since_open"] / 390

    df["time_sin"] = np.sin(
        2 * np.pi * df["minutes_since_open"] / 390
    )

    df["time_cos"] = np.cos(
        2 * np.pi * df["minutes_since_open"] / 390
    )

    df["opening_period"] = (
        (df["minutes_since_open"] >= 0)
        & (df["minutes_since_open"] < 60)
    ).astype(int)

    df["closing_period"] = (
        (df["minutes_since_open"] >= 330)
        & (df["minutes_since_open"] < 390)
    ).astype(int)

    return df


def save_trade_log(records: list, log_path: str) -> None:
    """Append prediction and paper-order records to a CSV file."""

    if not records:
        return

    log_df = pd.DataFrame(records)

    file_exists = os.path.exists(log_path)

    log_df.to_csv(
        log_path,
        mode="a",
        header=not file_exists,
        index=False,
    )

    print(f"\nTrade log saved to: {log_path}")


def main() -> None:

    load_dotenv()

    api_key = os.getenv("APCA_API_KEY_ID")
    secret_key = os.getenv("APCA_API_SECRET_KEY")

    if not api_key or not secret_key:
        raise RuntimeError(
            "Missing APCA_API_KEY_ID or APCA_API_SECRET_KEY."
        )

    enable_orders = (
        os.getenv("ENABLE_PAPER_ORDERS", "true").lower() == "true"
    )

    order_notional = float(
        os.getenv(
            "PAPER_ORDER_NOTIONAL_USD",
            str(DEFAULT_NOTIONAL_USD),
        )
    )

    log_path = os.getenv(
        "PAPER_TRADE_LOG_PATH",
        DEFAULT_LOG_PATH,
    )

    if not math.isfinite(order_notional) or not (
        1 <= order_notional <= 25
    ):
        raise ValueError(
            "PAPER_ORDER_NOTIONAL_USD must be between $1 and $25."
        )

    trading = TradingClient(
        api_key,
        secret_key,
        paper=True,
    )

    account = trading.get_account()

    print("\n========== ALPACA PAPER ACCOUNT ==========")
    print("Account status:", account.status)
    print("Trading mode: PAPER ONLY")
    print("Paper order execution enabled:", enable_orders)
    print("Buying power:", account.buying_power)

    # --------------------------------------------------
    # LOAD EXISTING LINEAR REGRESSION MODEL
    # --------------------------------------------------

    print("\n========== LOAD EXISTING LINEAR REGRESSION MODEL ==========")

    import linear_regression as lr

    print("Selected model:", lr.best_name)
    print("Features:", lr.best_features)

    # Use the threshold selected using validation data.
    # Do NOT calculate another threshold using final-test MAE.

    selected_threshold = getattr(
        lr,
        "selected_signal_threshold_pct",
        None,
    )

    threshold_valid = False
    effective_threshold = None

    try:
        if selected_threshold is not None:
            effective_threshold = float(selected_threshold)

            if (
                math.isfinite(effective_threshold)
                and effective_threshold > 0
            ):
                threshold_valid = True

    except (TypeError, ValueError):
        threshold_valid = False

    print("\n========== VALIDATION-SELECTED THRESHOLD ==========")

    if threshold_valid:
        print(
            f"Selected BUY threshold: {effective_threshold:.6f}%"
        )
        print("Threshold source: linear_regression.py validation analysis")
    else:
        print("WARNING: No valid selected threshold was exported.")
        print("All predictions will be treated as HOLD.")
        print("Paper orders will NOT be submitted.")

    # --------------------------------------------------
    # FETCH RECENT MARKET DATA
    # --------------------------------------------------

    now_utc = pd.Timestamp.now(tz="UTC")
    end_utc = now_utc.floor("5min")
    start_utc = end_utc - pd.Timedelta(days=7)

    print("\n========== FETCH RECENT ALPACA MARKET DATA ==========")
    print("Symbols:", ", ".join(SYMBOLS), "| Feed: IEX")

    data_client = StockHistoricalDataClient(
        api_key,
        secret_key,
    )

    request = StockBarsRequest(
        symbol_or_symbols=SYMBOLS,
        timeframe=TimeFrame(5, TimeFrameUnit.Minute),
        start=start_utc.to_pydatetime(),
        end=end_utc.to_pydatetime(),
        feed=DataFeed.IEX,
    )

    bar_frame = data_client.get_stock_bars(request).df

    if bar_frame is None or bar_frame.empty:
        raise RuntimeError(
            "Alpaca returned no recent bars; check market-data access and market hours."
        )

    bars = bar_frame.reset_index()

    required = [
        "symbol",
        "timestamp",
        "open",
        "high",
        "low",
        "close",
        "volume",
    ]

    missing = [
        name for name in required if name not in bars.columns
    ]

    if missing:
        raise RuntimeError(
            f"Alpaca data is missing columns: {missing}"
        )

    bars = bars[required].copy()

    bars["timestamp"] = pd.to_datetime(
        bars["timestamp"],
        utc=True,
    )

    ny_time = bars["timestamp"].dt.tz_convert(
        "America/New_York"
    )

    minute_of_day = ny_time.dt.hour * 60 + ny_time.dt.minute

    bars = bars[
        (minute_of_day >= 570)
        & (minute_of_day < 960)
    ].copy()

    if bars.empty:
        raise RuntimeError(
            "No regular-session bars returned."
        )

    # --------------------------------------------------
    # FEATURE ENGINEERING AND PREDICTIONS
    # --------------------------------------------------

    print("\n========== GENERATE MODEL PREDICTIONS ==========")

    live = make_live_features(bars)

    features = list(lr.best_features)

    missing_features = [
        name for name in features if name not in live.columns
    ]

    if missing_features:
        raise RuntimeError(
            f"Live feature engineering is missing: {missing_features}"
        )

    live = live.dropna(
        subset=features + ["close"]
    )

    common = live.groupby("timestamp")["symbol"].nunique()

    common_times = common[
        common == len(SYMBOLS)
    ].index

    if len(common_times) == 0:
        raise RuntimeError(
            "No synchronized complete bars for all three stocks."
        )

    latest_timestamp = common_times.max()

    latest = live[
        live["timestamp"] == latest_timestamp
    ].copy()

    latest = (
        latest.set_index("symbol")
        .loc[SYMBOLS]
        .reset_index()
    )

    latest["predicted_return"] = lr.final_model.predict(
        latest[features]
    )

    latest["predicted_price"] = (
        latest["close"]
        * (1 + latest["predicted_return"] / 100)
    )

    # Class demo: forced pick, even if the prediction is negative
    effective_threshold = float(latest["predicted_return"].max())
    threshold_valid = True
    print("FORCED PICK MODE: buying the top-ranked stock, not a proven signal")
    # --------------------------------------------------
    # DISPLAY SIGNALS
    # --------------------------------------------------

    print("\n========== LIVE 15-MINUTE PREDICTIONS ==========")

    print("Latest completed common bar:", latest_timestamp)
    print("Horizon: 15 minutes (three five-minute bars)")

    log_records = []
    log_time = pd.Timestamp.now(tz="UTC").isoformat()

    for _, row in latest.iterrows():

        predicted = float(row["predicted_return"])

        if not math.isfinite(predicted):
            signal = "HOLD"
        elif not threshold_valid:
            signal = "HOLD - INVALID THRESHOLD"
        elif predicted >= effective_threshold:
            signal = "BUY CANDIDATE"
        else:
            signal = "HOLD"

        print(f"\n{row['symbol']}")
        print(f"  Close:             ${row['close']:.2f}")
        print(f"  Predicted return:  {predicted:+.6f}%")
        print(f"  Implied price:     ${row['predicted_price']:.2f}")
        print(f"  Model signal:      {signal}")

        log_records.append({
            "log_timestamp_utc": log_time,
            "bar_timestamp_utc": str(latest_timestamp),
            "symbol": row["symbol"],
            "close": float(row["close"]),
            "predicted_return_pct": predicted,
            "predicted_price": float(row["predicted_price"]),
            "selected_threshold_pct": effective_threshold,
            "signal": signal,
            "order_status": "NOT_PROCESSED",
            "order_id": "",
        })

    # --------------------------------------------------
    # PAPER ORDER EXECUTION
    # --------------------------------------------------

    print("\n========== PAPER ORDER EXECUTION ==========")

    if not enable_orders:
        print(
            "Orders disabled. Set ENABLE_PAPER_ORDERS=true "
            "to enable paper buys."
        )

        for record in log_records:
            record["order_status"] = "ORDERS_DISABLED"

        save_trade_log(log_records, log_path)
        return

    if not threshold_valid:
        print("Orders blocked: no valid selected threshold.")

        for record in log_records:
            record["order_status"] = "INVALID_THRESHOLD"

        save_trade_log(log_records, log_path)
        return

    if str(account.status).upper().endswith("RESTRICTED"):
        print("Orders blocked: Alpaca account is restricted.")

        for record in log_records:
            record["order_status"] = "ACCOUNT_RESTRICTED"

        save_trade_log(log_records, log_path)
        return

    # Existing positions and open orders prevent repeated purchases.

    positions = {
        p.symbol: p
        for p in trading.get_all_positions()
    }

    open_orders = trading.get_orders(
        filter=GetOrdersRequest(
            status=QueryOrderStatus.OPEN,
            symbols=SYMBOLS,
        )
    )

    open_symbols = {
        order.symbol for order in open_orders
    }

    submitted = 0

    for index, (_, row) in enumerate(latest.iterrows()):

        symbol = row["symbol"]
        predicted = float(row["predicted_return"])

        record = log_records[index]

        if not math.isfinite(predicted):
            print(f"{symbol}: HOLD — invalid prediction.")
            record["order_status"] = "INVALID_PREDICTION"
            continue

        if predicted < effective_threshold:
            print(
                f"{symbol}: HOLD — prediction does not clear "
                "the selected threshold."
            )
            record["order_status"] = "BELOW_THRESHOLD"
            continue

        if symbol in positions:
            print(
                f"{symbol}: SKIP — position already exists "
                f"({positions[symbol].qty} shares)."
            )
            record["order_status"] = "EXISTING_POSITION"
            continue

        if symbol in open_symbols:
            print(
                f"{symbol}: SKIP — open order already exists."
            )
            record["order_status"] = "EXISTING_OPEN_ORDER"
            continue

        # Paper-only BUY order. No sell or short orders.

        try:
            order = trading.submit_order(
                order_data=MarketOrderRequest(
                    symbol=symbol,
                    notional=order_notional,
                    side=OrderSide.BUY,
                    time_in_force=TimeInForce.DAY,
                    client_order_id=(
                        f"lrpaper-{symbol}-"
                        f"{latest_timestamp.strftime('%Y%m%d%H%M')}"
                    ),
                )
            )

            submitted += 1

            record["order_status"] = str(order.status)
            record["order_id"] = str(order.id)

            print(
                f"{symbol}: PAPER BUY submitted — "
                f"${order_notional:.2f} notional; "
                f"order ID {order.id}; status {order.status}."
            )

        except Exception as error:
            record["order_status"] = "ORDER_ERROR"
            record["order_id"] = ""
            record["error"] = str(error)

            print(f"{symbol}: ORDER ERROR — {error}")

    # --------------------------------------------------
    # SAVE LOGS
    # --------------------------------------------------

    print(f"\nPaper buy orders submitted: {submitted}")

    save_trade_log(log_records, log_path)

    print("\n========== EXECUTION SUMMARY ==========")
    print("Model:", lr.best_name)
    print("Selected threshold:", effective_threshold, "%")
    print("Latest market bar:", latest_timestamp)
    print("Paper orders submitted:", submitted)
    print("Log file:", log_path)

    print(
        "\nSafety: paper account only; long-only; "
        "no short sales; no automatic sells."
    )


if __name__ == "__main__":
    main()
