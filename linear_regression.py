import sqlite3
import pandas as pd
import numpy as np

from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import(
    mean_absolute_error,
    mean_squared_error,
    r2_score
    
)
def calculate_metrics(actual, predicted):
    return {
        "mae": mean_absolute_error(actual, predicted),
        "rmse": np.sqrt(mean_squared_error(actual, predicted)),
        "r2": r2_score(actual, predicted)
    }
# Thresholds are in percentage points, matching future_return.
THRESHOLD_GRID_PCT = [
    0.001,
    0.0025,
    0.005,
    0.010,
    0.020,
    0.025,
    0.050,
    0.075
]
MIN_VALIDATION_SIGNALS = 30

import os
# Which model family is used for LIVE trading. K-NN is still trained for the
# dashboard comparison, but production defaults to the linear family.
#   "linear" -> Linear Regression or Ridge (best validation MAE)
#   "knn"    -> K-NN only
FALLBACK_PERCENTILE = float(os.getenv("FALLBACK_PERCENTILE", "60"))
# "percentile": live cutoff = Nth percentile of the model's recent predictions
#               (alpaca_paper.py recalibrates it, so it actually gets reached)
# "validated":  use only the fixed threshold chosen on validation data
THRESHOLD_MODE = os.getenv("THRESHOLD_MODE", "percentile").lower()
PRODUCTION_FAMILY = os.getenv("PRODUCTION_FAMILY", "linear").lower()
PRODUCTION_MODEL_TYPES = (
    {"Linear Regression", "Ridge"} if PRODUCTION_FAMILY == "linear" else {"K-NN"}
)
MAX_STALE_DAYS = int(os.getenv("MAX_STALE_DAYS", "10"))

# ============================================================
# 1. CONNECT TO DATABASE
# ============================================================

from pathlib import Path

DB_PATH = Path(__file__).resolve().parent / "data" / "model_stocks.sqlite"

conn = sqlite3.connect(DB_PATH)
query = """
SELECT symbol, ts_utc, open, high, low, close, volume
FROM bars_5m
WHERE symbol IN ('AAPL', 'MSFT', 'NVDA', "AMZN", "GOOGL")
  AND ts_utc >= '2022-03-01'
ORDER BY symbol, ts_utc;
"""

df = pd.read_sql_query(query, conn)
conn.close()

if df.empty:
    raise ValueError(
        "No stock data was loaded. Check the database path and SQL query."
    )

df["ts_utc"] = pd.to_datetime(df["ts_utc"], utc=True)
df = df.drop_duplicates(["symbol", "ts_utc"]).sort_values(["symbol", "ts_utc"]).copy()

# Keep regular session only (09:30-16:00 New York). Pre/post-market bars distort
# the session-based features (minutes_since_open, volatility, volume ratios).
_ny = df["ts_utc"].dt.tz_convert("America/New_York")
_minute = _ny.dt.hour * 60 + _ny.dt.minute
df = df[(_minute >= 570) & (_minute < 960)].copy()

# market_return/relative_return need all three stocks at the same timestamp, so
# keep only timestamps that exist for every symbol.
_n_symbols = df["symbol"].nunique()
_counts = df.groupby("ts_utc")["symbol"].transform("nunique")
df = df[_counts == _n_symbols].copy()

# Fail loudly if a symbol's data stopped updating, instead of silently training
# on a stale/partial database.
_latest_by_symbol = df.groupby("symbol")["ts_utc"].max()
print("\nLatest bar by symbol (after cleaning):")
print(_latest_by_symbol)
_age_days = (pd.Timestamp.now(tz="UTC") - _latest_by_symbol.max()).days
if _age_days > MAX_STALE_DAYS:
    raise ValueError(
        f"Newest synchronized bar is {_age_days} days old. "
        "Run update_data.py to refresh data/model_stocks.sqlite first."
    )
_gap_days = (_latest_by_symbol.max() - _latest_by_symbol.min()).days
if _gap_days > MAX_STALE_DAYS:
    raise ValueError(
        f"Symbols end on different dates ({_gap_days} days apart). "
        "Run update_data.py to refresh data/model_stocks.sqlite first."
    )

# ============================================================
# 2. FEATURE ENGINEERING
# ============================================================

# Convert timestamps to New York time and identify each session.
market_time = df["ts_utc"].dt.tz_convert("America/New_York")
df["session_date"] = market_time.dt.date

session_groups = df.groupby(["symbol", "session_date"], sort=False)

# Returns over different recent periods.
df["recent_return"] = (
    session_groups["close"].pct_change() * 100
)
df["return_3bar"] = (
    session_groups["close"].pct_change(3) * 100
)
df["return_6bar"] = (
    session_groups["close"].pct_change(6) * 100
)
df["return_12bar"] = (
    session_groups["close"].pct_change(12) * 100
)

# Current five-minute high-low range, expressed as a percentage.
df["high_low_range"] = (
    (df["high"] - df["low"]) / df["close"] * 100
)

# Rolling volatility, using only current and previous completed bars.
df["volatility_12bar"] = (
    session_groups["recent_return"]
    .transform(lambda values: values.rolling(12).std())
)

# Compare current volume with the previous 12 bars.
# shift(1) prevents the current bar from being included in its own average.
df["average_volume"] = (
    session_groups["volume"]
    .transform(lambda values: values.shift(1).rolling(12).mean())
)
df["volume_ratio"] = df["volume"] / df["average_volume"]

# Market and relative returns at the same timestamp.
# Each stock's market_return is calculated from the OTHER stocks.
same_time_returns = df.groupby("ts_utc")["recent_return"]
total_returns = same_time_returns.transform("sum")
stock_count = same_time_returns.transform("count")

df["market_return"] = np.where(
    stock_count > 1,
    (total_returns - df["recent_return"]) / (stock_count - 1),
    np.nan
)
df["relative_return"] = df["recent_return"] - df["market_return"]

# Time-of-day features based on the regular US trading session.
# The regular session runs from 9:30 AM to 4:00 PM New York time.
minutes_after_midnight = (
    market_time.dt.hour * 60 + market_time.dt.minute
)
df["minutes_since_open"] = minutes_after_midnight - (9 * 60 + 30)
df["session_progress"] = df["minutes_since_open"] / 390

# A cyclical representation of position within the 6.5-hour session.
df["time_sin"] = np.sin(
    2 * np.pi * df["minutes_since_open"] / 390
)
df["time_cos"] = np.cos(
    2 * np.pi * df["minutes_since_open"] / 390
)

# Broad opening and closing periods (first/last 60 minutes).
df["opening_period"] = (
    (df["minutes_since_open"] >= 0) &
    (df["minutes_since_open"] < 60)
).astype(int)

df["closing_period"] = (
    (df["minutes_since_open"] >= 330) &
    (df["minutes_since_open"] < 390)
).astype(int)

# ============================================================
# 3. CREATE THE 15-MINUTE TARGET
# ============================================================

# Three five-minute bars ahead, calculated separately for each stock.
df["future_close"] = df.groupby("symbol")["close"].shift(-3)
df["future_ts"] = df.groupby("symbol")["ts_utc"].shift(-3)

df["future_return"] = (
    (df["future_close"] - df["close"]) / df["close"]
) * 100

df["future_interval"] = df["future_ts"] - df["ts_utc"]

# Keep only observations whose target is exactly 15 minutes later.
df = df[
    df["future_interval"] == pd.Timedelta(minutes=15)
].copy()

# ============================================================
# 4. DATA QUALITY CHECKS
# ============================================================

print("\n========== DATA QUALITY CHECKS ==========")

print("\nMissing values in key columns:")
print(
    df[[
        "open", "high", "low", "close", "volume",
        "recent_return", "return_3bar", "return_6bar",
        "return_12bar", "volatility_12bar",
        "volume_ratio", "market_return", "future_return"
    ]].isna().sum()
)

print("\nDuplicate symbol/timestamp rows:")
print(df.duplicated(subset=["symbol", "ts_utc"]).sum())

print("\nInvalid prices:")
price_columns = ["open", "high", "low", "close"]
print("Zero or negative prices:")
print((df[price_columns] <= 0).sum())
print("High lower than low:", (df["high"] < df["low"]).sum())

print("\nRows by stock:")
print(df.groupby("symbol").size())

print("\nExact 15-minute target intervals:")
print(df["future_interval"].value_counts())

# ============================================================
# 5. DEFINE FEATURE SETS
# ============================================================

target = "future_return"

feature_sets = {
    "Returns and volatility": [
        "recent_return",
        "return_3bar",
        "return_6bar",
        "return_12bar",
        "volatility_12bar"
    ],

    "Returns and market": [
        "recent_return",
        "return_3bar",
        "return_6bar",
        "return_12bar",
        "volatility_12bar",
        "market_return",
        "relative_return"
    ],

    "Volume and momentum": [
        "recent_return",
        "return_3bar",
        "return_6bar",
        "return_12bar",
        "volatility_12bar",
        "volume_ratio",
        "high_low_range"
    ],

    "Session-aware": [
        "recent_return",
        "return_3bar",
        "return_6bar",
        "return_12bar",
        "volatility_12bar",
        "market_return",
        "relative_return",
        "session_progress",
        "time_sin",
        "time_cos",
        "opening_period",
        "closing_period"
    ],

    "Combined features": [
        "recent_return",
        "return_3bar",
        "return_6bar",
        "return_12bar",
        "volatility_12bar",
        "market_return",
        "relative_return",
        "volume_ratio",
        "high_low_range",
        "session_progress",
        "time_sin",
        "time_cos",
        "opening_period",
        "closing_period"
    ]
}

# Require the union of candidate features so every candidate is evaluated
# on the same observations. This makes the comparison fair.
all_candidate_features = sorted({
    feature
    for selected in feature_sets.values()
    for feature in selected
})

df = df.dropna(
    subset=all_candidate_features + [target, "future_ts"]
).copy()

# The most recent row with a complete 15-minute target determines the
# rolling evaluation endpoint. This automatically advances as the database
# receives newer records.
LATEST_LABELED_TIMESTAMP = df["ts_utc"].max()
TEST_END = LATEST_LABELED_TIMESTAMP.normalize() + pd.Timedelta(days=1)

# Use the most recent 3 months for validation and the preceding 6 months
# for a fully held-out test. The test set is never used for model selection.
TEST_START = TEST_END - pd.DateOffset(months=6)
VALIDATION_START = TEST_START - pd.DateOffset(months=3)
TRAINING_WINDOWS_YEARS = [1, 2, 3, 4]

validation = df[
    (df["ts_utc"] >= VALIDATION_START)
    & (df["ts_utc"] < TEST_START)
    & (df["future_ts"] < TEST_START)
].copy()

test = df[
    (df["ts_utc"] >= TEST_START)
    & (df["ts_utc"] < TEST_END)
    & (df["future_ts"] < TEST_END)
].copy()

if validation.empty or test.empty:
    raise ValueError(
        "The fixed validation or test period is empty. "
        "Check the database date coverage."
    )

print("\n========== FIXED EVALUATION PERIODS ==========")
print("Validation:", VALIDATION_START.date(), "through", (TEST_START - pd.Timedelta(days=1)).date())
print("Final test:", TEST_START.date(), "through", (TEST_END - pd.Timedelta(days=1)).date())
print("Validation rows:", len(validation))
print("Final test rows:", len(test))
print("\nValidation rows by stock:")
print(validation.groupby("symbol").size())
print("\nTest rows by stock:")
print(test.groupby("symbol").size())

# ============================================================
# 7. MODEL DEFINITIONS
# ============================================================

class StandardizedRidge:
    """
    Ridge regression with standardized input features.

    This wrapper keeps the same interface the dashboard expects:
    predict(), coef_, and intercept_.
    """

    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.scaler = StandardScaler()
        self.regression = Ridge(alpha=alpha)
        self.coef_ = None
        self.intercept_ = None

    def fit(self, X, y):
        X_scaled = self.scaler.fit_transform(X)
        self.regression.fit(X_scaled, y)

        # Convert coefficients back to the original feature scale
        # so the dashboard can display interpretable coefficients.
        self.coef_ = (
            self.regression.coef_ / self.scaler.scale_
        )
        self.intercept_ = (
            self.regression.intercept_
            - np.dot(
                self.regression.coef_,
                self.scaler.mean_ / self.scaler.scale_
            )
        )
        return self

    def predict(self, X):
        X_scaled = self.scaler.transform(X)
        return self.regression.predict(X_scaled)


def make_model(model_type, alpha=None):

    if model_type == "Linear Regression":
        return LinearRegression()

    if model_type == "Ridge":
        return StandardizedRidge(alpha=alpha)

    if model_type == "K-NN":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("knn", KNeighborsRegressor(
                n_neighbors=int(alpha),
                weights="distance",
                metric="minkowski",
                p=2
            ))
        ])

    raise ValueError(f"Unknown model type: {model_type}")
# ============================================================
# 8. COMPARE FEATURE SETS AND LINEAR MODEL TYPES
# ============================================================

print("\n========== VALIDATION MODEL COMPARISON ==========")

validation_baseline = np.zeros(len(validation))
baseline_validation_mae = mean_absolute_error(
    validation[target],
    validation_baseline
)

print(
    "Validation zero-return baseline MAE:",
    round(baseline_validation_mae, 6)
)

candidate_results = []

# Test ordinary linear regression and several Ridge strengths.
model_options = [
    ("Linear Regression", None),

    ("Ridge", 0.1),
    ("Ridge", 1.0),
    ("Ridge", 10.0),
    ("Ridge", 100.0),

    ("K-NN", 5),
    ("K-NN", 10),
    ("K-NN", 20),
    ("K-NN", 30),
    ("K-NN", 50)
]

# Each training window ends immediately before the SAME validation period.
# Only the start date changes; validation observations never change.
for window_years in TRAINING_WINDOWS_YEARS:
    requested_start = VALIDATION_START - pd.DateOffset(years=window_years)
    window_fit_train = df[
        (df["ts_utc"] >= requested_start)
        & (df["ts_utc"] < VALIDATION_START)
        & (df["future_ts"] < VALIDATION_START)
    ].copy()

    if window_fit_train.empty:
        print(f"\nSkipping {window_years}-year window: no training rows available.")
        continue

    actual_start = window_fit_train["ts_utc"].min()
    print(
        f"\n========== {window_years}-YEAR TRAINING WINDOW =========="
    )
    print("Requested training start:", requested_start.date())
    print("Actual training start:", actual_start.date())
    print("Training rows:", len(window_fit_train))

    for feature_name, selected_features in feature_sets.items():
        X_fit = window_fit_train[selected_features]
        y_fit = window_fit_train[target]

        X_val = validation[selected_features]
        y_val = validation[target]

        for model_type, alpha in model_options:
            model = make_model(model_type, alpha)
            model.fit(X_fit, y_fit)

            predictions = model.predict(X_val)
            metrics = calculate_metrics(y_val, predictions)

            label = model_type
            if model_type == "Ridge":
                label += f" (alpha={alpha})"

            elif model_type == "K-NN": 
                  label += f" (k={alpha})"

            candidate_results.append({
                "training_years": window_years,
                "requested_start": requested_start,
                "actual_start": actual_start,
                "training_rows": len(window_fit_train),
                "feature_name": feature_name,
                "features": selected_features,
                "model_name": label,
                "model_type": model_type,
                "alpha": alpha,
                "mae": metrics["mae"],
                "rmse": metrics["rmse"],
                "r2": metrics["r2"]
            })

            print(
                f"{feature_name} | {label}\n"
                f"Validation MAE: {metrics['mae']:.6f} | "
                f"RMSE: {metrics['rmse']:.6f} | "
                f"R-squared: {metrics['r2']:.6f}"
            )

if not candidate_results:
    raise ValueError(
        "No training-window experiments could run. "
        "Check the database date coverage."
    )

# Show the best feature/model configuration inside each requested window.
print("\n========== BEST RESULT BY TRAINING WINDOW ==========")
for window_years in TRAINING_WINDOWS_YEARS:
    window_candidates = [
        result for result in candidate_results
        if result["training_years"] == window_years
    ]
    if not window_candidates:
        print(f"{window_years}-year window: unavailable")
        continue

    window_best_mae = min(window_candidates, key=lambda result: result["mae"])
    window_best_r2 = max(window_candidates, key=lambda result: result["r2"])
    available_years = (
        VALIDATION_START - window_best_mae["actual_start"]
    ).days / 365.25
    coverage_note = ""
    if available_years + 0.05 < window_years:
        coverage_note = f" | only {available_years:.2f} years actually available"

    print(f"\n{window_years}-year request{coverage_note}")
    print(
        f"  Best MAE: {window_best_mae['mae']:.6f} | "
        f"R² {window_best_mae['r2']:.6f} | "
        f"{window_best_mae['feature_name']} | {window_best_mae['model_name']}"
    )
    print(
        f"  Best R²:  {window_best_r2['r2']:.6f} | "
        f"MAE {window_best_r2['mae']:.6f} | "
        f"{window_best_r2['feature_name']} | {window_best_r2['model_name']}"
    )
    print("  Training rows:", window_best_mae["training_rows"])

# Evaluate each window's validation-selected (lowest validation MAE) model
# on the SAME untouched final test period. This directly compares how the
# training-window length generalizes without using test results for selection.
print("\n========== HELD-OUT TEST COMPARISON BY TRAINING WINDOW ==========")
print("Each window's model/configuration is selected using validation MAE only.")
print("The final test period is identical for every window.")
window_test_results = []

for window_years in TRAINING_WINDOWS_YEARS:
    window_candidates = [
        result for result in candidate_results
        if result["training_years"] == window_years
    ]
    if not window_candidates:
        print(f"{window_years}-year window: unavailable")
        continue

    window_best = min(window_candidates, key=lambda result: result["mae"])
    window_final_start = TEST_START - pd.DateOffset(years=window_years)
    window_final_train = df[
        (df["ts_utc"] >= window_final_start)
        & (df["ts_utc"] < TEST_START)
        & (df["future_ts"] < TEST_START)
    ].copy()

    if window_final_train.empty:
        print(f"{window_years}-year window: no final training rows")
        continue

    window_model = make_model(
        window_best["model_type"], window_best["alpha"]
    )
    window_model.fit(
        window_final_train[window_best["features"]],
        window_final_train[target]
    )
    window_test_predictions = window_model.predict(
        test[window_best["features"]]
    )
    window_test_metrics = calculate_metrics(
        test[target], window_test_predictions
    )

    window_test_results.append({
        "training_years": window_years,
        "validation_mae": window_best["mae"],
        "test_mae": window_test_metrics["mae"],
        "test_rmse": window_test_metrics["rmse"],
        "test_r2": window_test_metrics["r2"],
        "training_rows": len(window_final_train),
        "actual_start": window_final_train["ts_utc"].min(),
        "configuration": (
            window_best["feature_name"] + " | " + window_best["model_name"]
        ),
    })

    print(
        f"{window_years}-year request | rows {len(window_final_train)} | "
        f"Validation MAE {window_best['mae']:.6f} | "
        f"Test MAE {window_test_metrics['mae']:.6f} | "
        f"Test RMSE {window_test_metrics['rmse']:.6f} | "
        f"Test R² {window_test_metrics['r2']:.6f} | "
        f"{window_best['feature_name']} | {window_best['model_name']}"
    )


# Select the production model from the configured family (default: linear).
# All model types are still trained above so the dashboard can compare them.
production_candidates = [
    result for result in candidate_results
    if result["model_type"] in PRODUCTION_MODEL_TYPES
]

if not production_candidates:
    raise ValueError("No candidates trained for family: " + PRODUCTION_FAMILY)

best_result = min(
    production_candidates,
    key=lambda result: result["mae"]
)

selected_training_years = best_result["training_years"]
selected_fit_start = VALIDATION_START - pd.DateOffset(
    years=selected_training_years
)
fit_train = df[
    (df["ts_utc"] >= selected_fit_start)
    & (df["ts_utc"] < VALIDATION_START)
    & (df["future_ts"] < VALIDATION_START)
].copy()

# Refit the selected configuration through the end of the validation period
# for final testing. Keep the final test dates fixed across all experiments.
final_train_start = TEST_START - pd.DateOffset(
    years=selected_training_years
)
train = df[
    (df["ts_utc"] >= final_train_start)
    & (df["ts_utc"] < TEST_START)
    & (df["future_ts"] < TEST_START)
].copy()

if fit_train.empty or train.empty:
    raise ValueError("Selected training window produced an empty training split.")

best_features = best_result["features"]
best_name = (
    f"{selected_training_years}-year window | "
    + best_result["feature_name"] + " | "
    + best_result["model_name"]
)

print("\n========== SELECTED MODEL AND TRAINING WINDOW ==========")
print("Selected training window:", selected_training_years, "years")
print("Model-selection training start:", fit_train["ts_utc"].min())
print("Model-selection training rows:", len(fit_train))
print("Final training start:", train["ts_utc"].min())
print("Final training rows:", len(train))
print("Validation rows:", len(validation))
print("Final testing rows:", len(test))
print("Selected configuration:", best_name)
print("Selected features:", best_features)
print("Validation MAE:", best_result["mae"])
print("Validation baseline MAE:", baseline_validation_mae)

if best_result["mae"] < baseline_validation_mae:
    print("Validation result: BEATS zero-return baseline")
else:
    print("Validation result: DOES NOT beat zero-return baseline")

# ============================================================
# 9. SELECT A LONG-ONLY SIGNAL THRESHOLD ON VALIDATION DATA
# ============================================================

# IMPORTANT: Threshold selection uses November-December 2024 only.
# The final January-June 2025 test set is not used to choose a threshold.
validation_model = make_model(
    best_result["model_type"],
    best_result["alpha"]
)
validation_model.fit(
    fit_train[best_features],
    fit_train[target]
)
validation_predictions = validation_model.predict(validation[best_features])

# Thresholds built from the model's own prediction scale
data_driven_grid = sorted({
    float(np.percentile(validation_predictions, p))
    for p in [80, 85, 90, 92, 94, 95, 96, 97, 98, 99]
    if np.percentile(validation_predictions, p) > 0
})
threshold_grid = sorted(set(THRESHOLD_GRID_PCT) | set(data_driven_grid))

validation_threshold_results = []
for threshold in threshold_grid:
    signal_mask = validation_predictions >= threshold
    signal_count = int(signal_mask.sum())

    if signal_count:
        actual = validation.loc[signal_mask, target].to_numpy()
        hit_rate = float((actual > 0).mean() * 100)
        mean_return = float(actual.mean())
        median_return = float(np.median(actual))
        total_return_points = float(actual.sum())
    else:
        hit_rate = mean_return = median_return = float("nan")
        total_return_points = 0.0

    validation_threshold_results.append({
        "threshold_pct": threshold,
        "signals": signal_count,
        "hit_rate_pct": hit_rate,
        "mean_actual_return_pct": mean_return,
        "median_actual_return_pct": median_return,
        "sum_actual_returns_pct_points": total_return_points,
    })

eligible_thresholds = [
    r for r in validation_threshold_results
    if r["signals"] >= MIN_VALIDATION_SIGNALS
    and np.isfinite(r["mean_actual_return_pct"])
    and r["mean_actual_return_pct"] > 0
]

THRESHOLD_IS_FALLBACK = False
if eligible_thresholds:
    selected_threshold_result = max(
        eligible_thresholds, key=lambda r: r["mean_actual_return_pct"]
    )
    selected_signal_threshold_pct = float(selected_threshold_result["threshold_pct"])
else:
    # No validated edge: trade only the model's strongest predictions (paper only)
    selected_threshold_result = None
    fallback = float(np.percentile(validation_predictions, FALLBACK_PERCENTILE))
    selected_signal_threshold_pct = max(fallback, 1e-6)
    THRESHOLD_IS_FALLBACK = True
    print(f"\nNO VALIDATED EDGE. Fallback threshold at the "
          f"{FALLBACK_PERCENTILE:.0f}th percentile: {selected_signal_threshold_pct:.6f}%")

print("\n========== VALIDATION THRESHOLD COMPARISON ==========")
print("Threshold units: predicted return in percentage points")
print("Minimum validation signals required:", MIN_VALIDATION_SIGNALS)
print("Only positive predictions are evaluated as long-only BUY signals.")
print("\nThreshold | Signals | Hit rate | Mean actual 15m return | Median actual return")
for result in validation_threshold_results:
    if result["signals"]:
        print(
            f"{result['threshold_pct']:.6f}% | "
            f"{result['signals']} | "
            f"{result['hit_rate_pct']:.2f}% | "
            f"{result['mean_actual_return_pct']:+.5f}% | "
            f"{result['median_actual_return_pct']:+.5f}%"
        )
    else:
        print(f"{result['threshold_pct']:.6f}% | 0 | n/a | n/a | n/a")

if selected_signal_threshold_pct is None:
    print("\nVALIDATION DECISION: No threshold qualifies.")
    print("Reason: No tested threshold had both enough signals and a positive average return.")
else:
    print("\nSELECTED SIGNAL THRESHOLD:", f"{selected_signal_threshold_pct:.6f}%")
    print("Selection basis: highest mean actual validation return among eligible thresholds.")

# ============================================================
# 10. TRAIN FINAL MODEL USING THE SELECTED HISTORICAL WINDOW
# ============================================================

X_train = train[best_features]
y_train = train[target]

X_test = test[best_features]
y_test = test[target]

final_model = make_model(
    best_result["model_type"],
    best_result["alpha"]
)
final_model.fit(X_train, y_train)
# ============================================================
# TRAIN SEPARATE MODELS FOR DASHBOARD SELECTION
# ============================================================

def train_dashboard_model(model_type):

    # Find the best configuration for this model type
    candidates = [
        result for result in candidate_results
        if result["model_type"] == model_type
    ]

    if not candidates:
        raise ValueError(f"No {model_type} model was trained.")

    best_candidate = min(
        candidates,
        key=lambda result: result["mae"]
    )

    # For dashboard/current predictions, refit through the latest
    # labeled observations using the candidate's selected window length.
    model_start = LATEST_LABELED_TIMESTAMP - pd.DateOffset(
        years=best_candidate["training_years"]
    )

    model_train = df[
        df["ts_utc"] >= model_start
    ].copy()

    features = best_candidate["features"]

    model = make_model(
        best_candidate["model_type"],
        best_candidate["alpha"]
    )

    model.fit(
        model_train[features],
        model_train[target]
    )

    return model, features


# Train both models independently
linear_model, linear_features = train_dashboard_model(
    "Linear Regression"
)

knn_model, knn_features = train_dashboard_model(
    "K-NN"
)

print("\nDashboard models successfully trained:")
print("Linear Regression features:", linear_features)
print("K-NN features:", knn_features)
# Dashboard-compatible test predictions.
test_predictions = final_model.predict(X_test)

# ============================================================
# 10. FINAL TEST EVALUATION
# ============================================================

final_metrics = calculate_metrics(y_test, test_predictions)

zero_predictions = np.zeros(len(y_test))
zero_metrics = calculate_metrics(y_test, zero_predictions)

print("\n========== FINAL TEST RESULTS ==========")
print("Selected configuration:", best_name)
print("Selected features:", best_features)
print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))

print("\nModel performance:")
print("MAE:", final_metrics["mae"])
print("RMSE:", final_metrics["rmse"])
print("R-squared:", final_metrics["r2"])

print("\nZero-return baseline:")
print("MAE:", zero_metrics["mae"])
print("RMSE:", zero_metrics["rmse"])
print("R-squared:", zero_metrics["r2"])

mae_improvement = (
    (zero_metrics["mae"] - final_metrics["mae"])
    / zero_metrics["mae"] * 100
)

print("\nMAE improvement over baseline:", f"{mae_improvement:.4f}%")

if final_metrics["mae"] < zero_metrics["mae"]:
    print("Final test result: MODEL BEATS ZERO-RETURN BASELINE")
else:
    print("Final test result: MODEL DOES NOT BEAT ZERO-RETURN BASELINE")

# Direction accuracy: whether predicted and actual returns have
# the same positive/negative direction. Zero predictions count
# as correct only when the actual return is exactly zero.
direction_accuracy = (
    np.sign(y_test.to_numpy()) ==
    np.sign(test_predictions)
).mean() * 100

print("Direction accuracy:", f"{direction_accuracy:.2f}%")

# ============================================================
# 12. EVALUATE THE VALIDATION-SELECTED THRESHOLD ON HELD-OUT TEST
# ============================================================

# This is a one-time, out-of-sample evaluation. Do not change the threshold
# based on these test results; doing so would leak test-set information.
print("\n========== HELD-OUT TEST THRESHOLD EVALUATION ==========")
print("Selected from validation:", selected_signal_threshold_pct)
print("Continuous-prediction R-squared (unchanged by threshold):", final_metrics["r2"])

if selected_signal_threshold_pct is None:
    test_threshold_result = None
    print("No threshold was selected, so no test BUY signals are evaluated.")
else:
    test_signal_mask = test_predictions >= selected_signal_threshold_pct
    test_signal_count = int(test_signal_mask.sum())
    if test_signal_count:
        test_signal_actual = y_test.to_numpy()[test_signal_mask]
        test_hit_rate = float((test_signal_actual > 0).mean() * 100)
        test_mean_return = float(test_signal_actual.mean())
        test_median_return = float(np.median(test_signal_actual))
        test_sum_return_points = float(test_signal_actual.sum())
    else:
        test_hit_rate = float("nan")
        test_mean_return = float("nan")
        test_median_return = float("nan")
        test_sum_return_points = 0.0

    test_threshold_result = {
        "threshold_pct": selected_signal_threshold_pct,
        "signals": test_signal_count,
        "hit_rate_pct": test_hit_rate,
        "mean_actual_return_pct": test_mean_return,
        "median_actual_return_pct": test_median_return,
        "sum_actual_returns_pct_points": test_sum_return_points,
    }
    print("Test BUY signals:", test_signal_count)
    if test_signal_count:
        print("Test direction hit rate:", f"{test_hit_rate:.2f}%")
        print("Mean actual 15-minute return:", f"{test_mean_return:+.5f}%")
        print("Median actual 15-minute return:", f"{test_median_return:+.5f}%")
        print("Sum of signal returns (NOT portfolio return):", f"{test_sum_return_points:+.5f} percentage points")
    else:
        print("No held-out test predictions crossed the selected threshold.")

    print("\nHeld-out test BUY signal breakdown by stock:")
    test_results_frame = test[["symbol", target]].copy()
    test_results_frame["predicted_return"] = test_predictions
    test_results_frame["buy_signal"] = (
        test_results_frame["predicted_return"] >= selected_signal_threshold_pct
    )
    for symbol in ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL"]:
        stock_signals = test_results_frame[
            (test_results_frame["symbol"] == symbol)
            & test_results_frame["buy_signal"]
        ]
        count = len(stock_signals)
        if count:
            hit_rate = (stock_signals[target] > 0).mean() * 100
            average_return = stock_signals[target].mean()
            print(
                f"{symbol}: {count} signals | "
                f"hit rate {hit_rate:.2f}% | "
                f"mean actual return {average_return:+.5f}%"
            )
        else:
            print(f"{symbol}: 0 signals")

print("\nNOTE: Signal observations overlap in time; summed returns are not a portfolio return.")
print("NOTE: This analysis excludes transaction costs, spread, slippage, and order execution.")

# ============================================================
# 11. DISPLAY COEFFICIENTS
# ============================================================

print("\n========== MODEL COEFFICIENTS ==========")

if hasattr(final_model, "coef_"):

    for feature, coefficient in zip(best_features, final_model.coef_):
        print(f"{feature}: {coefficient:.10f}")

    print("Intercept:", final_model.intercept_)

else:
    print("K-NN does not use traditional regression coefficients.")
    print("Selected K:", best_result["alpha"])

# ============================================================
# 12. ACTUAL VS PREDICTED EXAMPLES
# ============================================================

print("\n========== ACTUAL VS PREDICTED ==========")

for actual, predicted in zip(y_test.head(10), test_predictions[:10]):
    print(
        f"Actual: {actual:.6f}% | "
        f"Predicted: {predicted:.6f}%"
    )

# ============================================================
# 13. INDIVIDUAL STOCK PERFORMANCE
# ============================================================

print("\n========== INDIVIDUAL STOCK PERFORMANCE ==========")

for symbol in ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL"]:
    stock_test = test[test["symbol"] == symbol]
    stock_predictions = final_model.predict(
        stock_test[best_features]
    )

    stock_actual = stock_test[target]
    stock_zero = np.zeros(len(stock_test))

    stock_metrics = calculate_metrics(
        stock_actual,
        stock_predictions
    )
    stock_baseline_mae = mean_absolute_error(
        stock_actual,
        stock_zero
    )

    stock_direction = (
        np.sign(stock_actual.to_numpy()) ==
        np.sign(stock_predictions)
    ).mean() * 100

    print(f"\n{symbol}")
    print("Model MAE:", stock_metrics["mae"])
    print("Zero-return MAE:", stock_baseline_mae)
    print("RMSE:", stock_metrics["rmse"])
    print("R-squared:", stock_metrics["r2"])
    print("Direction accuracy:", f"{stock_direction:.2f}%")

# ============================================================
# 14. REFIT THE SELECTED K-NN MODEL FOR CURRENT PREDICTIONS
# ============================================================

# Historical test metrics above are calculated before this refit.
# The exported final_model is trained through the latest available
# labeled data, using the training-window length selected on validation.
production_start = LATEST_LABELED_TIMESTAMP - pd.DateOffset(
    years=selected_training_years
)
production_train = df[
    df["ts_utc"] >= production_start
].copy()

if production_train.empty:
    raise ValueError("Production training set is empty.")

final_model = make_model(
    best_result["model_type"],
    best_result["alpha"]
)
final_model.fit(
    production_train[best_features],
    production_train[target]
)

print("\n========== PRODUCTION MODEL REFIT ==========")
print("Production training start:", production_train["ts_utc"].min())
print("Production training end:", production_train["ts_utc"].max())
print("Production training rows:", len(production_train))
print("Production model:", best_name)

# ============================================================
# 14. DASHBOARD-COMPATIBLE OUTPUTS
# ============================================================

# These names are intentionally preserved because dashboard.py
# imports them directly from this module:
# lr.test, lr.final_model, lr.best_features, lr.best_name.
# Public values consumed by alpaca_paper.py and dashboard.py.
# Threshold is validation-selected; final test data is never used to set it.
selected_threshold_pct = selected_signal_threshold_pct
threshold_is_fallback = THRESHOLD_IS_FALLBACK or THRESHOLD_MODE == "percentile"
threshold_selection_source = (
    f"{VALIDATION_START.date()} through "
    f"{(TEST_START - pd.Timedelta(days=1)).date()} validation set"
)

print("\n========== EXPORTS FOR OTHER PROJECT FILES ==========")
print("selected_signal_threshold_pct:", selected_signal_threshold_pct)
print("final_metrics:", final_metrics)

print("\n========== END OF LINEAR REGRESSION PROGRAM ==========")
