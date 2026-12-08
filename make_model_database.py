import os
import sqlite3
from pathlib import Path

SOURCE_URI = (
    "file:////192.168.1.95/CS-CLASSROOM/"
    "intraday_5m.sqlite?mode=ro&immutable=1"
)

START_DATE = os.getenv("EXTRACT_START", "2022-03-01")
END_DATE = os.getenv("EXTRACT_END")  # optional; leave unset to take everything

OUTPUT = Path(__file__).resolve().parent / "data" / "model_stocks.sqlite"
OUTPUT.parent.mkdir(exist_ok=True)

if OUTPUT.exists():
    raise FileExistsError(
        f"{OUTPUT} already exists. Rename or remove it before extracting again."
    )

source = sqlite3.connect(SOURCE_URI, uri=True)
target = sqlite3.connect(OUTPUT)

try:
    target.execute("""
        CREATE TABLE bars_5m (
            symbol TEXT,
            ts_utc TEXT,
            open REAL,
            high REAL,
            low REAL,
            close REAL,
            volume REAL
        )
    """)

    query = """
        SELECT symbol, ts_utc, open, high, low, close, volume
        FROM bars_5m
        WHERE symbol IN ('AAPL', 'MSFT', 'NVDA', 'AMZN', 'GOOGL')
          AND ts_utc >= ?
    """
    params = [START_DATE]

    if END_DATE:
        query += " AND ts_utc < ?"
        params.append(END_DATE)

    query += " ORDER BY symbol, ts_utc"

    cursor = source.execute(query, params)
    total = 0

    while True:
        rows = cursor.fetchmany(5000)
        if not rows:
            break

        target.executemany(
            "INSERT INTO bars_5m VALUES (?, ?, ?, ?, ?, ?, ?)",
            rows
        )
        target.commit()
        total += len(rows)
        print(f"Extracted {total:,} rows...")

    target.execute("""
        CREATE UNIQUE INDEX idx_symbol_timestamp
        ON bars_5m(symbol, ts_utc)
    """)
    target.commit()

    print("\nExtraction complete!")
    print(f"Rows extracted: {total:,}")
    print(f"Database: {OUTPUT}")
    print(f"Size: {OUTPUT.stat().st_size / (1024 * 1024):.2f} MB")

    for row in target.execute(
        "SELECT symbol, MIN(ts_utc), MAX(ts_utc), COUNT(*) "
        "FROM bars_5m GROUP BY symbol"
    ):
        print(row)

finally:
    source.close()
    target.close()