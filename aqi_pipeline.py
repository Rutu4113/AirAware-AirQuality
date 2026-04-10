"""
================================================================================
  AQI FORECASTING PIPELINE — Production-Level Time-Series ML System
  Dataset  : city_day.csv
  Target   : AQI
  Model    : XGBoost (gradient boosted trees)
  Split    : TimeSeriesSplit (no data leakage)
  Author   : AirAware ML Pipeline
================================================================================

GOOGLE COLAB QUICKSTART
------------------------
Step 1: Upload city_day.csv to Colab (/content/)
Step 2: Run in a cell:
            !pip install xgboost -q
Step 3: Run in the next cell:
            %run aqi_pipeline.py
Step 4: All outputs (model, CSV, plots) appear in /content/outputs/

STRUCTURE
---------
  Section 0  — Imports & Config
  Section 1  — Data Loading & Inspection
  Section 2  — Cleaning & Imputation
  Section 3  — Feature Engineering
  Section 4  — TimeSeriesSplit + XGBoost Training
  Section 5  — Evaluation (MAE, RMSE, R2)
  Section 6  — Plots (actual vs predicted, cross-val scores, trend)
  Section 7  — 30-Day Recursive Forecast
  Section 8  — Save Model (pickle) + Forecast (CSV)
================================================================================
"""

# ==============================================================================
# SECTION 0 — IMPORTS & CONFIGURATION
# ==============================================================================

import os
import warnings
import pickle

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # non-interactive backend — safe for Colab & scripts
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing   import LabelEncoder
from sklearn.metrics         import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")

try:
    import xgboost as xgb
    USING_XGB = True
except ImportError:
    # Fallback if xgboost not installed — swap in sklearn's HistGradientBoosting
    # (identical algorithm).  Install with:  !pip install xgboost -q
    from sklearn.ensemble import HistGradientBoostingRegressor
    USING_XGB = False
    print("[WARN] xgboost not found — using HistGradientBoostingRegressor.")
    print("       To use XGBoost:  !pip install xgboost -q  then re-run.")

# --------------------------------------------------------------------------
# User-editable settings
# --------------------------------------------------------------------------

DATA_PATH    = "/content/city_day.csv"   # path to dataset in Colab
OUT_DIR      = "/content/outputs"        # all outputs go here

FORECAST_CITY  = "Delhi"   # city to forecast next 30 days
FORECAST_DAYS  = 30        # number of future days to predict

N_SPLITS       = 5         # TimeSeriesSplit folds
TEST_FOLD      = -1        # which fold to use as final test (-1 = last fold)

# XGBoost hyperparameters
XGB_PARAMS = dict(
    n_estimators      = 800,
    learning_rate     = 0.05,
    max_depth         = 5,
    subsample         = 0.8,
    colsample_bytree  = 0.8,
    min_child_weight  = 10,
    random_state      = 42,
    verbosity         = 0,
    n_jobs            = -1,
)

# Output directory
os.makedirs(OUT_DIR, exist_ok=True)


def save_fig(name: str) -> None:
    """Save current matplotlib figure to OUT_DIR and close it."""
    path = os.path.join(OUT_DIR, name)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [plot saved] {path}")


# ==============================================================================
# SECTION 1 — DATA LOADING & INSPECTION
# ==============================================================================

def load_data(path: str) -> pd.DataFrame:
    """Load CSV, parse dates, sort by City then Date."""
    print("\n[1] Loading data ...")
    df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values(["City", "Date"]).reset_index(drop=True)

    print(f"    Rows x Cols : {df.shape}")
    print(f"    Cities      : {df['City'].nunique()} | "
          f"Date range: {df['Date'].min().date()} to {df['Date'].max().date()}")
    print(f"    AQI missing : {df['AQI'].isna().sum()} rows "
          f"({df['AQI'].isna().mean()*100:.1f}%)")
    return df


# ==============================================================================
# SECTION 2 — CLEANING & IMPUTATION
# ==============================================================================

POLLUTANT_COLS = [
    "PM2.5", "PM10", "NO", "NO2", "NOx",
    "NH3", "CO", "SO2", "O3", "Benzene", "Toluene", "Xylene",
]


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    1. Remove AQI_Bucket (derived label).
    2. Clip negative pollutant readings (sensor faults).
    3. Clip extreme outliers at 99.5th percentile per pollutant.
    4. Impute within each city using forward-fill -> back-fill -> linear interp.
       This respects temporal order and avoids cross-city contamination.
    5. Drop any rows where AQI remains null after imputation.
    """
    print("\n[2] Cleaning data ...")
    df = df.drop(columns=["AQI_Bucket"], errors="ignore").copy()

    # Remove negatives (physically impossible readings)
    for col in POLLUTANT_COLS + ["AQI"]:
        if col in df.columns:
            df.loc[df[col] < 0, col] = np.nan

    # Clip at 99.5th percentile
    for col in POLLUTANT_COLS:
        if col in df.columns:
            cap = df[col].quantile(0.995)
            df[col] = df[col].clip(upper=cap)

    # Time-series imputation per city (ffill -> bfill -> interpolate)
    impute_cols = [c for c in POLLUTANT_COLS + ["AQI"] if c in df.columns]
    df[impute_cols] = (
        df.groupby("City")[impute_cols]
          .transform(lambda s: s.ffill().bfill().interpolate(method="linear"))
    )

    before = len(df)
    df = df.dropna(subset=["AQI"])
    print(f"    Dropped {before - len(df)} rows still missing AQI")
    print(f"    Clean shape: {df.shape}")
    return df.reset_index(drop=True)


# ==============================================================================
# SECTION 3 — FEATURE ENGINEERING
# ==============================================================================

def engineer_features(df: pd.DataFrame):
    """
    Adds:
      - Time features   : Year, Month, Day, DayOfWeek, DayOfYear, WeekOfYear
      - Cyclical encode : Month_sin/cos, DOW_sin/cos
      - City encoding   : integer label via LabelEncoder
      - Lag features    : AQI_lag1/2/3/7, PM25_lag1/2/3, PM10_lag1/2
        (computed with groupby City to keep each city's lags separate)
      - Rolling stats   : 7-day and 14-day rolling mean/std for AQI and PM2.5
        (shift(1) before rolling to prevent look-ahead leakage)

    Returns:
        df with new columns, fitted LabelEncoder, list of feature column names.
    """
    print("\n[3] Engineering features ...")
    df = df.copy()

    # 3a. Time features
    df["Year"]       = df["Date"].dt.year
    df["Month"]      = df["Date"].dt.month
    df["Day"]        = df["Date"].dt.day
    df["DayOfWeek"]  = df["Date"].dt.dayofweek
    df["DayOfYear"]  = df["Date"].dt.dayofyear
    df["WeekOfYear"] = df["Date"].dt.isocalendar().week.astype(int)

    # Cyclical encoding preserves the circular nature (Dec -> Jan is a small step)
    df["Month_sin"] = np.sin(2 * np.pi * df["Month"] / 12)
    df["Month_cos"] = np.cos(2 * np.pi * df["Month"] / 12)
    df["DOW_sin"]   = np.sin(2 * np.pi * df["DayOfWeek"] / 7)
    df["DOW_cos"]   = np.cos(2 * np.pi * df["DayOfWeek"] / 7)

    # 3b. City label encoding
    le = LabelEncoder()
    df["City_enc"] = le.fit_transform(df["City"])
    print(f"    Cities encoded: {len(le.classes_)}")

    # 3c. Lag features — per city (groupby prevents cross-city leakage)
    lag_config = {
        "AQI"  : [1, 2, 3, 7],
        "PM2.5": [1, 2, 3],
        "PM10" : [1, 2],
    }
    for col, lags in lag_config.items():
        if col not in df.columns:
            continue
        safe = col.replace(".", "")
        for lag in lags:
            df[f"{safe}_lag{lag}"] = df.groupby("City")[col].shift(lag)

    # 3d. Rolling statistics — shift(1) BEFORE rolling prevents look-ahead
    # Without shift(1), the rolling window includes the current day -> data leakage
    roll_config = [("AQI", 7), ("AQI", 14), ("PM2.5", 7), ("PM10", 7)]
    for col, w in roll_config:
        if col not in df.columns:
            continue
        safe = col.replace(".", "")
        df[f"{safe}_roll{w}_mean"] = (
            df.groupby("City")[col]
              .transform(lambda s, w=w: s.shift(1).rolling(w, min_periods=1).mean())
        )
        df[f"{safe}_roll{w}_std"] = (
            df.groupby("City")[col]
              .transform(lambda s, w=w: s.shift(1).rolling(w, min_periods=1).std())
        )

    # 3e. Drop rows with NaN in any lag/rolling feature
    lag_roll_cols = [c for c in df.columns if "_lag" in c or "_roll" in c]
    before = len(df)
    df = df.dropna(subset=lag_roll_cols).reset_index(drop=True)
    print(f"    Dropped {before - len(df)} rows with NaN lag/roll features")

    # 3f. Define final feature set
    base_feats = [c for c in POLLUTANT_COLS if c in df.columns]
    time_feats = [
        "Year", "Month", "Day", "DayOfWeek", "DayOfYear", "WeekOfYear",
        "Month_sin", "Month_cos", "DOW_sin", "DOW_cos",
    ]
    city_feats = ["City_enc"]
    lag_feats  = [c for c in df.columns if "_lag" in c]
    roll_feats = [c for c in df.columns if "_roll" in c]
    feature_cols = base_feats + time_feats + city_feats + lag_feats + roll_feats

    print(f"    Total features : {len(feature_cols)}")
    print(f"    Dataset shape  : {df.shape}")
    return df, le, feature_cols


# ==============================================================================
# SECTION 4 — TIMESERIESSPLIT + XGBOOST TRAINING
# ==============================================================================

def build_model():
    """Return a fresh XGBoost (or fallback) regressor."""
    if USING_XGB:
        return xgb.XGBRegressor(**XGB_PARAMS)
    return HistGradientBoostingRegressor(
        max_iter      = XGB_PARAMS["n_estimators"],
        learning_rate = XGB_PARAMS["learning_rate"],
        max_depth     = XGB_PARAMS["max_depth"],
        min_samples_leaf = XGB_PARAMS["min_child_weight"],
        random_state  = XGB_PARAMS["random_state"],
    )


def train_with_tscv(df: pd.DataFrame, feature_cols: list, target: str = "AQI"):
    """
    TimeSeriesSplit cross-validation + final model training.

    Why TimeSeriesSplit and not random KFold?
    - In time series, the future must NEVER appear in training data.
    - TimeSeriesSplit always uses older data for training, newer for validation.
    - Each fold expands the training window forward in time.
    - This mirrors real deployment: train on history, validate on future.

    Returns:
        model       : final model trained on the chosen fold's training set
        X_test      : feature array for the test fold
        y_test      : true AQI values for the test fold
        y_pred      : model predictions for the test fold
        test_dates  : dates of test fold rows
        cv_scores   : list of (fold, mae, rmse, r2) for each fold
        fold_splits : list of (train_idx, test_idx) for each fold
        df_sorted   : df sorted globally by Date (used in plotting)
    """
    print(f"\n[4] TimeSeriesSplit training — {N_SPLITS} folds ...")

    # Sort globally by Date across all cities before splitting
    df_sorted = df.sort_values("Date").reset_index(drop=True)
    X = df_sorted[feature_cols].values
    y = df_sorted[target].values

    tscv = TimeSeriesSplit(n_splits=N_SPLITS)
    cv_scores   = []
    fold_splits = []
    best_model  = None
    best_X_test = None
    best_y_test = None
    best_preds  = None
    best_dates  = None

    target_fold_idx = (N_SPLITS + TEST_FOLD) if TEST_FOLD < 0 else TEST_FOLD

    for fold, (train_idx, test_idx) in enumerate(tscv.split(X)):
        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr, y_te = y[train_idx], y[test_idx]

        model = build_model()
        model.fit(X_tr, y_tr)
        preds = model.predict(X_te)
        preds = np.clip(preds, 0, None)   # AQI >= 0

        mae  = mean_absolute_error(y_te, preds)
        rmse = np.sqrt(mean_squared_error(y_te, preds))
        r2   = r2_score(y_te, preds)

        cv_scores.append((fold + 1, mae, rmse, r2))
        fold_splits.append((train_idx, test_idx))

        print(f"    Fold {fold+1}/{N_SPLITS}  |  "
              f"MAE={mae:.2f}  RMSE={rmse:.2f}  R2={r2:.4f}  "
              f"(train={len(train_idx):,}  test={len(test_idx):,})")

        if fold == target_fold_idx:
            best_model  = model
            best_X_test = X_te
            best_y_test = y_te
            best_preds  = preds
            best_dates  = df_sorted["Date"].iloc[test_idx].values

    # Retrain final model on the full training portion of the chosen fold
    chosen_train_idx = fold_splits[target_fold_idx][0]
    final_model = build_model()
    final_model.fit(X[chosen_train_idx], y[chosen_train_idx])
    print(f"\n    Final model retrained on fold {target_fold_idx + 1} "
          f"training set ({len(chosen_train_idx):,} samples)")

    return (
        final_model,
        best_X_test, best_y_test, best_preds,
        best_dates,
        cv_scores, fold_splits,
        df_sorted,
    )


# ==============================================================================
# SECTION 5 — EVALUATION (MAE, RMSE, R2)
# ==============================================================================

def evaluate(y_true: np.ndarray, y_pred: np.ndarray, label: str = "Test") -> dict:
    """Compute MAE, RMSE, R2 and print a formatted summary."""
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2   = r2_score(y_true, y_pred)
    bias = float(np.mean(y_pred - y_true))

    baseline_mae = mean_absolute_error(
        y_true, np.full_like(y_true, y_true.mean())
    )

    print(f"\n[5] Evaluation — {label}")
    print(f"    MAE              : {mae:.2f} AQI units")
    print(f"    RMSE             : {rmse:.2f} AQI units")
    print(f"    R2 score         : {r2:.4f}  (1.0 = perfect)")
    print(f"    Bias             : {bias:+.2f}  (+ over-predict, - under-predict)")
    print(f"    Baseline MAE     : {baseline_mae:.2f}  (always predict mean)")
    print(f"    Improvement      : {(1 - mae/baseline_mae)*100:.1f}% over baseline")

    return {"mae": mae, "rmse": rmse, "r2": r2, "bias": bias}


# ==============================================================================
# SECTION 6 — PLOTS
# ==============================================================================

def plot_actual_vs_predicted(
    dates: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metrics: dict,
) -> None:
    """Line chart of actual vs predicted AQI on the test fold."""
    print("\n[6a] Plotting actual vs predicted ...")

    result = (
        pd.DataFrame({"Date": dates, "Actual": y_true, "Predicted": y_pred})
          .groupby("Date")[["Actual", "Predicted"]].mean()
          .reset_index()
          .sort_values("Date")
    )

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(result["Date"], result["Actual"],
            label="Actual AQI", color="#1A73E8", linewidth=1.5, alpha=0.9)
    ax.plot(result["Date"], result["Predicted"],
            label="Predicted AQI", color="#E84855",
            linewidth=1.5, linestyle="--", alpha=0.9)
    ax.fill_between(result["Date"],
                    result["Actual"], result["Predicted"],
                    alpha=0.10, color="#555555")
    ax.axhline(100, color="orange", linestyle=":", linewidth=0.9, alpha=0.7,
               label="Moderate threshold (100)")
    ax.axhline(200, color="red",    linestyle=":", linewidth=0.9, alpha=0.7,
               label="Poor threshold (200)")
    ax.set_title(
        f"Actual vs Predicted AQI (Test Fold) | "
        f"MAE={metrics['mae']:.1f}  RMSE={metrics['rmse']:.1f}  R2={metrics['r2']:.3f}",
        fontsize=11, fontweight="bold",
    )
    ax.set_xlabel("Date")
    ax.set_ylabel("AQI")
    ax.legend(fontsize=9)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    plt.xticks(rotation=30)
    plt.tight_layout()
    save_fig("plot_01_actual_vs_predicted.png")


def plot_cv_scores(cv_scores: list) -> None:
    """Bar chart of MAE / RMSE / R2 across TimeSeriesSplit folds."""
    print("[6b] Plotting cross-validation scores ...")

    folds = [f"Fold {s[0]}" for s in cv_scores]
    maes  = [s[1] for s in cv_scores]
    rmses = [s[2] for s in cv_scores]
    r2s   = [s[3] for s in cv_scores]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))

    x = np.arange(len(folds))
    w = 0.35
    axes[0].bar(x - w/2, maes,  w, label="MAE",  color="#1A73E8", alpha=0.85)
    axes[0].bar(x + w/2, rmses, w, label="RMSE", color="#E84855", alpha=0.85)
    for i, (m, r) in enumerate(zip(maes, rmses)):
        axes[0].text(i - w/2, m + 0.5, f"{m:.1f}", ha="center", fontsize=8)
        axes[0].text(i + w/2, r + 0.5, f"{r:.1f}", ha="center", fontsize=8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(folds)
    axes[0].set_title("MAE & RMSE per Fold", fontweight="bold")
    axes[0].set_ylabel("Error (AQI units)")
    axes[0].legend()

    colors = ["#1A73E8" if v >= 0.80 else "#E84855" for v in r2s]
    bars = axes[1].bar(folds, r2s, color=colors, alpha=0.85)
    axes[1].axhline(0.80, color="black", linestyle="--",
                    linewidth=0.9, label="Target R2=0.80")
    for bar, v in zip(bars, r2s):
        axes[1].text(bar.get_x() + bar.get_width()/2,
                     v + 0.005, f"{v:.3f}", ha="center", fontsize=8)
    axes[1].set_title("R2 Score per Fold", fontweight="bold")
    axes[1].set_ylabel("R2")
    axes[1].set_ylim(0, 1.08)
    axes[1].legend()

    plt.suptitle("TimeSeriesSplit Cross-Validation Results", fontweight="bold")
    plt.tight_layout()
    save_fig("plot_02_cv_scores.png")


def plot_residuals(y_true: np.ndarray, y_pred: np.ndarray) -> None:
    """Residual histogram + fitted vs residual scatter."""
    print("[6c] Plotting residuals ...")

    residuals = y_true - y_pred

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))

    axes[0].hist(residuals, bins=60, color="#1A73E8", edgecolor="white", alpha=0.85)
    axes[0].axvline(0, color="red", linestyle="--", linewidth=1.2, label="Zero")
    axes[0].axvline(residuals.mean(), color="orange", linestyle="--",
                    label=f"Mean={residuals.mean():.1f}")
    axes[0].set_title("Residual Distribution", fontweight="bold")
    axes[0].set_xlabel("Actual - Predicted")
    axes[0].set_ylabel("Count")
    axes[0].legend()

    axes[1].scatter(y_pred, residuals, s=6, alpha=0.25, color="#1A73E8")
    axes[1].axhline(0, color="red", linestyle="--", linewidth=1.2)
    axes[1].set_title("Residuals vs Fitted Values", fontweight="bold")
    axes[1].set_xlabel("Predicted AQI")
    axes[1].set_ylabel("Residual (Actual - Predicted)")

    plt.tight_layout()
    save_fig("plot_03_residuals.png")


def plot_feature_importance(model, feature_cols: list) -> None:
    """Horizontal bar chart of top-20 feature importances (XGBoost only)."""
    print("[6d] Plotting feature importance ...")
    if not USING_XGB:
        print("    [skip] Feature importance plot requires XGBoost.")
        return

    importance = pd.Series(model.feature_importances_, index=feature_cols)
    importance = importance.sort_values(ascending=False).head(20)

    fig, ax = plt.subplots(figsize=(10, 7))
    importance.plot(kind="barh", ax=ax, color="#1A73E8", edgecolor="white")
    ax.invert_yaxis()
    ax.set_title("Top 20 Feature Importances — XGBoost", fontweight="bold")
    ax.set_xlabel("Importance Score")
    plt.tight_layout()
    save_fig("plot_04_feature_importance.png")


def plot_forecast(
    city_hist: pd.DataFrame,
    forecast_df: pd.DataFrame,
    city: str,
) -> None:
    """Historical AQI (last 60 days) + 30-day future forecast with confidence band."""
    print("[6e] Plotting forecast ...")

    tail = city_hist.tail(60)[["Date", "AQI"]].copy()

    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(tail["Date"], tail["AQI"],
            label="Historical AQI", color="#1A73E8", linewidth=1.8)
    ax.plot(forecast_df["Date"], forecast_df["Predicted_AQI"],
            label="Forecast AQI", color="#E84855",
            linewidth=2, linestyle="--", marker="o", markersize=4)
    ax.fill_between(
        forecast_df["Date"],
        forecast_df["Predicted_AQI"] * 0.85,
        forecast_df["Predicted_AQI"] * 1.15,
        alpha=0.15, color="#E84855", label="+/-15% confidence band",
    )
    ax.axvline(tail["Date"].max(), color="#333333",
               linestyle=":", linewidth=1.2, label="Forecast start")
    ax.axhline(100, color="orange", linestyle=":", linewidth=0.8, alpha=0.6)
    ax.axhline(200, color="red",    linestyle=":", linewidth=0.8, alpha=0.6)
    ax.set_title(
        f"{city} — Last 60 Days + {len(forecast_df)}-Day Forecast",
        fontweight="bold",
    )
    ax.set_xlabel("Date")
    ax.set_ylabel("AQI")
    ax.legend(ncol=2, fontsize=9)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    plt.xticks(rotation=30)
    plt.tight_layout()
    save_fig("plot_05_forecast.png")


# ==============================================================================
# SECTION 7 — 30-DAY RECURSIVE FORECAST
# ==============================================================================

AQI_THRESHOLDS = [
    (50,          "Good"),
    (100,         "Satisfactory"),
    (200,         "Moderate"),
    (300,         "Poor"),
    (400,         "Very Poor"),
    (float("inf"), "Severe"),
]


def aqi_category(value: float) -> str:
    for threshold, label in AQI_THRESHOLDS:
        if value <= threshold:
            return label
    return "Severe"


def recursive_forecast(
    df: pd.DataFrame,
    model,
    feature_cols: list,
    le: LabelEncoder,
    city: str,
    days: int = 30,
) -> pd.DataFrame:
    """
    Predicts `days` future AQI values using recursive (auto-regressive) forecasting.

    How it works:
      Day t+1: build features from actual historical data -> predict AQI(t+1)
      Day t+2: AQI_lag1 = predicted AQI(t+1), shift other lags -> predict AQI(t+2)
      ...
      Each prediction is appended to a rolling buffer before the next step.

    Pollutant values beyond the known horizon use the trailing 14-day mean,
    which is the most honest estimate when future sensor data is unavailable.
    """
    print(f"\n[7] Recursive forecast for {city} (+{days} days) ...")

    city_hist = df[df["City"] == city].sort_values("Date").copy()
    if city_hist.empty:
        raise ValueError(
            f"City '{city}' not found. Available: {sorted(df['City'].unique())}"
        )

    last_date = city_hist["Date"].max()
    city_enc  = int(le.transform([city])[0])
    BUFFER    = 30

    aqi_buf  = list(city_hist["AQI"].tail(BUFFER))
    pm25_buf = list(city_hist["PM2.5"].tail(BUFFER))
    pm10_buf = list(city_hist["PM10"].tail(BUFFER))

    def buf_lag(buf: list, n: int) -> float:
        return float(buf[-n]) if len(buf) >= n else float(buf[0])

    def tail_mean(series: pd.Series, n: int = 14) -> float:
        vals = series.dropna().tail(n)
        return float(vals.mean()) if len(vals) > 0 else 0.0

    # Pre-compute trailing means for static pollutants
    static_means = {
        col: tail_mean(city_hist[col])
        for col in POLLUTANT_COLS
        if col in city_hist.columns and col not in ["PM2.5", "PM10"]
    }

    forecast_rows = []

    for step in range(1, days + 1):
        future_date = last_date + pd.Timedelta(days=step)
        month = future_date.month
        dow   = future_date.dayofweek

        pm25_est = tail_mean(city_hist["PM2.5"])
        pm10_est = tail_mean(city_hist["PM10"])

        feat_map = {
            # Raw pollutant estimates
            "PM2.5"   : pm25_est,
            "PM10"    : pm10_est,
            **static_means,
            # Time features
            "Year"      : future_date.year,
            "Month"     : month,
            "Day"       : future_date.day,
            "DayOfWeek" : dow,
            "DayOfYear" : future_date.dayofyear,
            "WeekOfYear": future_date.isocalendar()[1],
            "Month_sin" : np.sin(2 * np.pi * month / 12),
            "Month_cos" : np.cos(2 * np.pi * month / 12),
            "DOW_sin"   : np.sin(2 * np.pi * dow / 7),
            "DOW_cos"   : np.cos(2 * np.pi * dow / 7),
            # City
            "City_enc"  : city_enc,
            # AQI lags from rolling buffer
            "AQI_lag1"  : buf_lag(aqi_buf, 1),
            "AQI_lag2"  : buf_lag(aqi_buf, 2),
            "AQI_lag3"  : buf_lag(aqi_buf, 3),
            "AQI_lag7"  : buf_lag(aqi_buf, 7),
            # PM lags
            "PM25_lag1" : buf_lag(pm25_buf, 1),
            "PM25_lag2" : buf_lag(pm25_buf, 2),
            "PM25_lag3" : buf_lag(pm25_buf, 3),
            "PM10_lag1" : buf_lag(pm10_buf, 1),
            "PM10_lag2" : buf_lag(pm10_buf, 2),
            # Rolling stats from buffer
            "AQI_roll7_mean"  : float(np.mean(aqi_buf[-7:])),
            "AQI_roll7_std"   : float(np.std(aqi_buf[-7:]) if len(aqi_buf) >= 2 else 0),
            "AQI_roll14_mean" : float(np.mean(aqi_buf[-14:]) if len(aqi_buf) >= 7 else np.mean(aqi_buf)),
            "AQI_roll14_std"  : float(np.std(aqi_buf[-14:]) if len(aqi_buf) >= 2 else 0),
            "PM25_roll7_mean" : float(np.mean(pm25_buf[-7:])),
            "PM25_roll7_std"  : float(np.std(pm25_buf[-7:]) if len(pm25_buf) >= 2 else 0),
            "PM10_roll7_mean" : float(np.mean(pm10_buf[-7:])),
            "PM10_roll7_std"  : float(np.std(pm10_buf[-7:]) if len(pm10_buf) >= 2 else 0),
        }

        # Build feature row in exact order of feature_cols (0 for any missing key)
        row = np.array(
            [feat_map.get(f, 0.0) for f in feature_cols],
            dtype=float,
        ).reshape(1, -1)

        pred_aqi = float(model.predict(row)[0])
        pred_aqi = max(0.0, pred_aqi)

        forecast_rows.append({
            "Date"          : future_date,
            "Predicted_AQI" : round(pred_aqi, 1),
            "Category"      : aqi_category(pred_aqi),
        })

        # Update buffers (recursive: new prediction feeds the next step's lags)
        aqi_buf.append(pred_aqi)
        pm25_buf.append(pm25_est)
        pm10_buf.append(pm10_est)

    forecast_df = pd.DataFrame(forecast_rows)

    print(f"\n    {days}-Day Forecast for {city}:")
    print(forecast_df.to_string(index=False))

    mean_aqi = forecast_df["Predicted_AQI"].mean()
    max_row  = forecast_df.loc[forecast_df["Predicted_AQI"].idxmax()]
    min_row  = forecast_df.loc[forecast_df["Predicted_AQI"].idxmin()]
    alerts   = forecast_df[forecast_df["Predicted_AQI"] > 200]

    print(f"\n    Summary | Mean={mean_aqi:.1f}  "
          f"Max={max_row['Predicted_AQI']:.1f} on {max_row['Date'].date()}  "
          f"Min={min_row['Predicted_AQI']:.1f} on {min_row['Date'].date()}")
    if len(alerts):
        print(f"    [ALERT] {len(alerts)} day(s) forecast above AQI 200 (Poor or worse):")
        for _, r in alerts.iterrows():
            print(f"      {r['Date'].date()}  AQI={r['Predicted_AQI']:.0f}  [{r['Category']}]")
    else:
        print("    No days forecast above AQI 200 in this window.")

    return forecast_df


# ==============================================================================
# SECTION 8 — SAVE MODEL (PICKLE) + FORECAST (CSV) + METRICS REPORT
# ==============================================================================

def save_model(model, feature_cols: list, le: LabelEncoder,
               metrics: dict, cv_scores: list) -> str:
    """
    Save trained model + inference metadata to a pickle file.
    Everything needed to make new predictions is bundled together:
      - model         : trained XGBoost regressor
      - feature_cols  : ordered list of feature names (critical for row assembly)
      - label_encoder : maps city name strings to integer codes
      - metrics       : test fold evaluation scores
      - cv_scores     : cross-validation fold results
    """
    bundle = {
        "model"        : model,
        "feature_cols" : feature_cols,
        "label_encoder": le,
        "metrics"      : metrics,
        "cv_scores"    : cv_scores,
    }
    path = os.path.join(OUT_DIR, "aqi_model.pkl")
    with open(path, "wb") as f:
        pickle.dump(bundle, f)
    print(f"\n[8a] Model pickle saved -> {path}")
    return path


def save_forecast(forecast_df: pd.DataFrame, city: str) -> str:
    fname = f"{city.lower().replace(' ', '_')}_forecast_{FORECAST_DAYS}day.csv"
    path  = os.path.join(OUT_DIR, fname)
    forecast_df.to_csv(path, index=False)
    print(f"[8b] Forecast CSV saved -> {path}")
    return path


def save_metrics_report(metrics: dict, cv_scores: list,
                        feature_cols: list) -> str:
    path = os.path.join(OUT_DIR, "metrics_report.txt")
    lines = [
        "AirAware — Model Evaluation Report",
        "=" * 45,
        f"Model               : {'XGBoost' if USING_XGB else 'HistGradientBoosting'}",
        f"TimeSeriesSplit folds: {N_SPLITS}",
        f"Feature count        : {len(feature_cols)}",
        "",
        "Test Fold Results",
        "-" * 30,
        f"  MAE   : {metrics['mae']:.2f}",
        f"  RMSE  : {metrics['rmse']:.2f}",
        f"  R2    : {metrics['r2']:.4f}",
        f"  Bias  : {metrics['bias']:+.2f}",
        "",
        "Cross-Validation Fold Scores",
        "-" * 30,
    ]
    for fold, mae, rmse, r2 in cv_scores:
        lines.append(
            f"  Fold {fold}  |  MAE={mae:.2f}  RMSE={rmse:.2f}  R2={r2:.4f}"
        )
    with open(path, "w") as f:
        f.write("\n".join(lines))
    print(f"[8c] Metrics report saved -> {path}")
    return path


# ==============================================================================
# MAIN
# ==============================================================================

def main():
    print("=" * 70)
    print("  AIRAWARE — AQI FORECASTING PIPELINE  (TimeSeriesSplit + XGBoost)")
    print("=" * 70)

    # 1. Load
    df_raw = load_data(DATA_PATH)

    # 2. Clean
    df_clean = clean_data(df_raw)

    # 3. Feature engineering
    df_feat, le, feature_cols = engineer_features(df_clean)

    # 4. Train with TimeSeriesSplit
    (
        model,
        X_test, y_test, y_pred,
        test_dates,
        cv_scores, fold_splits,
        df_sorted,
    ) = train_with_tscv(df_feat, feature_cols)

    # 5. Evaluate
    metrics = evaluate(y_test, y_pred,
                       label=f"Fold {N_SPLITS} (final test fold)")

    # 6. Plots
    plot_actual_vs_predicted(test_dates, y_test, y_pred, metrics)
    plot_cv_scores(cv_scores)
    plot_residuals(y_test, y_pred)
    plot_feature_importance(model, feature_cols)

    # 7. Forecast
    forecast_df = recursive_forecast(
        df_feat, model, feature_cols, le,
        city=FORECAST_CITY, days=FORECAST_DAYS,
    )
    city_hist_df = df_feat[df_feat["City"] == FORECAST_CITY].sort_values("Date")
    plot_forecast(city_hist_df, forecast_df, FORECAST_CITY)

    # 8. Save
    save_model(model, feature_cols, le, metrics, cv_scores)
    save_forecast(forecast_df, FORECAST_CITY)
    save_metrics_report(metrics, cv_scores, feature_cols)

    # Final summary
    print("\n" + "=" * 70)
    print("  PIPELINE COMPLETE")
    print("=" * 70)
    print(f"  Dataset      : {len(df_feat):,} rows  |  {df_feat['City'].nunique()} cities")
    print(f"  Features     : {len(feature_cols)}")
    print(f"  CV folds     : {N_SPLITS}  (TimeSeriesSplit)")
    print(f"  Test MAE     : {metrics['mae']:.2f} AQI units")
    print(f"  Test RMSE    : {metrics['rmse']:.2f} AQI units")
    print(f"  Test R2      : {metrics['r2']:.4f}")
    print(f"  Forecast     : {FORECAST_CITY}  (+{FORECAST_DAYS} days)")
    print(f"  Outputs in   : {OUT_DIR}/")
    print("=" * 70)


if __name__ == "__main__":
    main()
