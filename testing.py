import sqlite3

SOURCE_URI = (
    "file:////192.168.1.95/CS-CLASSROOM/"
    "intraday_5m.sqlite?mode=ro&immutable=1"
)

source = sqlite3.connect(SOURCE_URI, uri=True)

result = source.execute("""
    SELECT
        MIN(ts_utc),
        MAX(ts_utc),
        COUNT(*)
    FROM bars_5m
    WHERE symbol IN ('AAPL', 'MSFT', 'NVDA')
""").fetchone()

print("Earliest record:", result[0])
print("Latest record:", result[1])
print("Total records:", f"{result[2]:,}")

source.close()