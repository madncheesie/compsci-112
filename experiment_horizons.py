"""
Honest experiment: does ANY horizon / model type show an edge over doing nothing?

For each horizon (15, 30, 60 minutes) it trains on older data, picks nothing
using the test set, and reports held-out results:
  - Ridge regression vs. the zero-return baseline (MAE)
  - Logistic classifier: probability the price is higher after the horizon
  - Top-decile BUY signals: hit rate, average return, and average return
    AFTER an assumed trading cost, compared with simply buying every bar

Read-only: it never writes to the database.
Run:  python experiment_horizons.py
"""
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DB_PATH = Path(__file__).resolve().parent / "data" / "model_stocks.sqlite"
HORIZONS_BARS = [3, 6, 12]          # 15, 30, 60 minutes
COST_PCT = 0.02                     # assumed round-trip cost in percent (spread + slippage)
SIGNAL_PERCENTILE = 90              # fixed in advance; NOT tuned on test data
TEST_MONTHS, VALIDATION_MONTHS, TRAIN_YEARS = 3, 3, 2

FEATURES = [
    "recent_return", "return_3bar", "return_6bar", "return_12bar",
    "volatility_12bar", "market_return", "relative_return",
    "volume_ratio", "high_low_range", "session_progress",
]


def load_bars() -> pd.DataFrame:
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(
        "SELECT symbol, ts_utc, open, high, low, close, volume FROM bars_5m "
        "WHERE symbol IN ('AAPL','MSFT','NVDA', 'AMZN', 'GOOGL') ORDER BY symbol, ts_utc", conn)
    conn.close()
    df["ts_utc"] = pd.to_datetime(df["ts_utc"], utc=True)
    df = df.drop_duplicates(["symbol", "ts_utc"]).sort_values(["symbol", "ts_utc"])

    ny = df["ts_utc"].dt.tz_convert("America/New_York")
    minute = ny.dt.hour * 60 + ny.dt.minute
    df = df[(minute >= 570) & (minute < 960)].copy()
    df = df[df.groupby("ts_utc")["symbol"].transform("nunique") == 3].copy()
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    ny = df["ts_utc"].dt.tz_convert("America/New_York")
    df["session_date"] = ny.dt.date
    g = df.groupby(["symbol", "session_date"], sort=False)

    df["recent_return"] = g["close"].pct_change() * 100
    for n in (3, 6, 12):
        df[f"return_{n}bar"] = g["close"].pct_change(n) * 100
    df["high_low_range"] = (df["high"] - df["low"]) / df["close"] * 100
    df["volatility_12bar"] = g["recent_return"].transform(lambda v: v.rolling(12).std())
    avg_vol = g["volume"].transform(lambda v: v.shift(1).rolling(12).mean())
    df["volume_ratio"] = df["volume"] / avg_vol

    same = df.groupby("ts_utc")["recent_return"]
    total, count = same.transform("sum"), same.transform("count")
    df["market_return"] = np.where(count > 1, (total - df["recent_return"]) / (count - 1), np.nan)
    df["relative_return"] = df["recent_return"] - df["market_return"]

    minutes_open = ny.dt.hour * 60 + ny.dt.minute - 570
    df["session_progress"] = minutes_open / 390
    return df


def add_target(df: pd.DataFrame, bars: int) -> pd.DataFrame:
    out = df.copy()
    grp = out.groupby("symbol")
    out["future_close"] = grp["close"].shift(-bars)
    out["future_ts"] = grp["ts_utc"].shift(-bars)
    out["future_return"] = (out["future_close"] - out["close"]) / out["close"] * 100
    exact = out["future_ts"] - out["ts_utc"] == pd.Timedelta(minutes=5 * bars)
    out = out[exact].dropna(subset=FEATURES + ["future_return"])
    return out


def evaluate_horizon(base: pd.DataFrame, bars: int) -> dict:
    data = add_target(base, bars)
    end = data["ts_utc"].max().normalize() + pd.Timedelta(days=1)
    test_start = end - pd.DateOffset(months=TEST_MONTHS)
    val_start = test_start - pd.DateOffset(months=VALIDATION_MONTHS)
    train_start = val_start - pd.DateOffset(years=TRAIN_YEARS)

    # Targets must be fully resolved before the next period begins.
    train = data[(data.ts_utc >= train_start) & (data.future_ts < val_start)]
    test = data[(data.ts_utc >= test_start) & (data.future_ts < end)]
    # Final model trains through validation (validation is only used to set the cutoff).
    val = data[(data.ts_utc >= val_start) & (data.future_ts < test_start)]
    fit = pd.concat([train, val])

    reg = make_pipeline(StandardScaler(), Ridge(alpha=100.0)).fit(train[FEATURES], train["future_return"])
    val_pred = reg.predict(val[FEATURES])
    cutoff = float(np.percentile(val_pred, SIGNAL_PERCENTILE))   # fixed rule, set on validation

    reg_final = make_pipeline(StandardScaler(), Ridge(alpha=100.0)).fit(fit[FEATURES], fit["future_return"])
    pred = reg_final.predict(test[FEATURES])
    y = test["future_return"].to_numpy()

    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    clf.fit(fit[FEATURES], (fit["future_return"] > 0).astype(int))
    prob_up = clf.predict_proba(test[FEATURES])[:, 1]
    clf_acc = float(((prob_up > 0.5) == (y > 0)).mean() * 100)
    up_rate = float((y > 0).mean() * 100)

    mask = pred >= cutoff
    picked = y[mask]
    return {
        "minutes": bars * 5,
        "test_rows": len(test),
        "mae_model": mean_absolute_error(y, pred),
        "mae_zero": mean_absolute_error(y, np.zeros_like(y)),
        "dir_acc_ridge": float((np.sign(pred) == np.sign(y)).mean() * 100),
        "clf_acc": clf_acc,
        "always_up_acc": max(up_rate, 100 - up_rate),
        "signals": int(mask.sum()),
        "hit_rate": float((picked > 0).mean() * 100) if len(picked) else float("nan"),
        "mean_signal_ret": float(picked.mean()) if len(picked) else float("nan"),
        "mean_all_ret": float(y.mean()),
        "cutoff": cutoff,
        "test_range": f"{test_start.date()} -> {(end - pd.Timedelta(days=1)).date()}",
    }


def main() -> None:
    base = add_features(load_bars())
    print(f"Loaded {len(base):,} synchronized regular-session bars "
          f"({base.ts_utc.min().date()} -> {base.ts_utc.max().date()})")
    print(f"Assumed round-trip cost: {COST_PCT:.3f}% | signal rule: top {100 - SIGNAL_PERCENTILE}% "
          f"of validation predictions (fixed, not tuned)\n")

    results = [evaluate_horizon(base, b) for b in HORIZONS_BARS]
    print(f"Held-out test period: {results[0]['test_range']}\n")

    for r in results:
        beats = r["mae_model"] < r["mae_zero"]
        net = r["mean_signal_ret"] - COST_PCT
        print(f"=== {r['minutes']}-minute horizon ({r['test_rows']:,} test rows) ===")
        print(f"Ridge MAE {r['mae_model']:.5f} vs zero-return {r['mae_zero']:.5f}  ->  "
              f"{'BEATS' if beats else 'does NOT beat'} baseline")
        print(f"Direction accuracy: ridge {r['dir_acc_ridge']:.2f}% | logistic {r['clf_acc']:.2f}% "
              f"| always-guess-majority {r['always_up_acc']:.2f}%")
        print(f"Top-signal buys: {r['signals']:,} | hit rate {r['hit_rate']:.2f}% | "
              f"avg return {r['mean_signal_ret']:+.5f}% | after cost {net:+.5f}% "
              f"| buy-every-bar avg {r['mean_all_ret']:+.5f}%\n")

    winners = [r for r in results
               if r["mae_model"] < r["mae_zero"]
               and r["mean_signal_ret"] - COST_PCT > 0
               and r["mean_signal_ret"] > r["mean_all_ret"]]
    if winners:
        print("Candidates with a possible edge after costs:",
              ", ".join(f"{r['minutes']} min" for r in winners))
        print("Treat this as a lead, not proof: confirm on a later period before trading it.")
    else:
        print("RESULT: no horizon beat the zero-return baseline AND stayed profitable after costs.")


if __name__ == "__main__":
    main()
