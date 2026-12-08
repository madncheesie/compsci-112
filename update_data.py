"""
Refresh data/model_stocks.sqlite with 5-minute bars from Alpaca (IEX feed,
the same feed alpaca_paper.py uses live, so training and live data match).

Fetches from the last stored bar (minus a small overlap) up to now, keeps
regular-session bars only, and upserts so reruns never create duplicates.

Usage:   python update_data.py              # incremental
         python update_data.py --since 2025-12-01   # force a start date
Needs APCA_API_KEY_ID / APCA_API_SECRET_KEY (env or .env).
"""
import argparse
import os
import sqlite3
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from alpaca.data.enums import DataFeed
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

SYMBOLS = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL"]
DB_PATH = Path(__file__).resolve().parent / "data" / "model_stocks.sqlite"


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument("--since", help="UTC start date, e.g. 2025-12-01")
    args = parser.parse_args()

    key, secret = os.getenv("APCA_API_KEY_ID"), os.getenv("APCA_API_SECRET_KEY")
    if not key or not secret:
        raise RuntimeError("Missing APCA_API_KEY_ID or APCA_API_SECRET_KEY.")

    DB_PATH.parent.mkdir(exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """CREATE TABLE IF NOT EXISTS bars_5m (
            symbol TEXT, ts_utc TEXT, open REAL, high REAL,
            low REAL, close REAL, volume REAL)"""
    )
    conn.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_symbol_ts ON bars_5m(symbol, ts_utc)"
    )

    # Remove any pre-existing duplicate rows before relying on the unique index.
    conn.execute(
        """DELETE FROM bars_5m WHERE rowid NOT IN
           (SELECT MIN(rowid) FROM bars_5m GROUP BY symbol, ts_utc)"""
    )

    if args.since:
        start = pd.Timestamp(args.since, tz="UTC")
    else:
        # Oldest per-symbol latest bar, so a lagging symbol (e.g. MSFT) is refilled.
        oldest_latest = conn.execute(
            "SELECT MIN(m) FROM (SELECT MAX(ts_utc) m FROM bars_5m GROUP BY symbol)"
        ).fetchone()[0]
        start = pd.Timestamp(oldest_latest) if oldest_latest else pd.Timestamp("2022-03-01", tz="UTC")
        if start.tzinfo is None:
            start = start.tz_localize("UTC")
        start = start - pd.Timedelta(days=2)

    end = pd.Timestamp.now(tz="UTC").floor("5min") - pd.Timedelta(minutes=20)
    print(f"Fetching {SYMBOLS} from {start} to {end} (IEX, 5-minute)")

    client = StockHistoricalDataClient(key, secret)
    total = 0
    # Pull in 60-day chunks to stay well within API response limits.
    chunk_start = start
    while chunk_start < end:
        chunk_end = min(chunk_start + pd.Timedelta(days=60), end)
        request = StockBarsRequest(
            symbol_or_symbols=SYMBOLS,
            timeframe=TimeFrame(5, TimeFrameUnit.Minute),
            start=chunk_start.to_pydatetime(),
            end=chunk_end.to_pydatetime(),
            feed=DataFeed.IEX,
        )
        frame = client.get_stock_bars(request).df
        if frame is not None and not frame.empty:
            bars = frame.reset_index()
            bars["timestamp"] = pd.to_datetime(bars["timestamp"], utc=True)
            ny = bars["timestamp"].dt.tz_convert("America/New_York")
            minute = ny.dt.hour * 60 + ny.dt.minute
            bars = bars[(minute >= 570) & (minute < 960)]  # regular session only
            rows = [
                (r.symbol, r.timestamp.isoformat(), r.open, r.high,
                 r.low, r.close, r.volume)
                for r in bars.itertuples()
            ]
            conn.executemany(
                "INSERT OR REPLACE INTO bars_5m VALUES (?,?,?,?,?,?,?)", rows
            )
            conn.commit()
            total += len(rows)
            print(f"  {chunk_start.date()} -> {chunk_end.date()}: {len(rows):,} bars")
        chunk_start = chunk_end

    print(f"\nUpserted {total:,} bars.")
    for sym, lo, hi, n in conn.execute(
        "SELECT symbol, MIN(ts_utc), MAX(ts_utc), COUNT(*) FROM bars_5m GROUP BY symbol"
    ):
        print(f"{sym}: {lo} -> {hi} ({n:,} bars)")
    conn.close()


if __name__ == "__main__":
    main()
