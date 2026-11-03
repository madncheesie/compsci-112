import sqlite3

DB_URI = "file:////192.168.1.95/CS-CLASSROOM/intraday_5m.sqlite?mode=ro&immutable=1"

conn = sqlite3.connect(DB_URI, uri=True)

query = """
SELECT
    symbol,
    SUBSTR(ts_utc, 1, 7) AS month,
    COUNT(*) AS total_bars
FROM bars_5m
WHERE symbol IN ('AAPL', 'MSFT', 'NVDA')
  AND (
      (ts_utc >= '2023-01-01' AND ts_utc < '2024-01-01')
      OR
      (ts_utc >= '2025-01-01' AND ts_utc < '2025-07-01')
  )
GROUP BY symbol, month
ORDER BY symbol, month;
"""

for row in conn.execute(query):
    print(row)

conn.close()