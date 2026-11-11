
import os
import pandas as pd

from dotenv import load_dotenv
from alpaca.trading.client import TradingClient

# ==========================================
# 1. CONNECT TO ALPACA PAPER ACCOUNT
# ==========================================

load_dotenv()

API_KEY = os.getenv("APCA_API_KEY_ID")
SECRET_KEY = os.getenv("APCA_API_SECRET_KEY")

if not API_KEY or not SECRET_KEY:
    raise ValueError("Alpaca credentials are missing.")

client = TradingClient(
    API_KEY,
    SECRET_KEY,
    paper=True
)

account = client.get_account()

print("\n========== ALPACA CONNECTION ==========")
print("Account status:", account.status)
print("Buying power:", account.buying_power)

# ==========================================
# 2. IMPORT EXISTING LINEAR REGRESSION MODEL
# ==========================================

import linear_regression as lr

print("\n========== MODEL INFORMATION ==========")
print("Selected model:", lr.best_name)
print("Features:", lr.best_features)

# ==========================================
# 3. GET EXISTING MODEL PREDICTIONS
# ==========================================

predictions = lr.test.copy()

predictions["predicted_return"] = lr.test_predictions
predictions["actual_return"] = predictions["future_return"]

# ==========================================
# 4. DISPLAY PREDICTIONS
# ==========================================

print("\n========== MODEL PREDICTIONS ==========")

columns = [
    "symbol",
    "ts_utc",
    "close",
    "predicted_return",
    "actual_return"
]

print(
    predictions[columns]
    .tail(20)
    .to_string(index=False)
)

# ==========================================
# 5. STOCK-SPECIFIC SUMMARY
# ==========================================

print("\n========== STOCK SUMMARY ==========")

for symbol in ["AAPL", "MSFT", "NVDA"]:

    stock = predictions[
        predictions["symbol"] == symbol
    ]

    print(f"\n{symbol}")
    print("Observations:", len(stock))
    print(
        "Average predicted return:",
        round(stock["predicted_return"].mean(), 5), "%"
    )
    print(
        "Average actual return:",
        round(stock["actual_return"].mean(), 5), "%"
    )

print("\nPrediction analysis complete.")
