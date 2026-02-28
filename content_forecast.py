"""
Content Economics & Management Decision Support (Task 1.2)
==========================================================
1. Monthly performance analysis (overall + per-genre watch-hours)
2. Forecasting via SARIMA, Holt-Winters, and Prophet with walk-forward validation
3. 3-month forecast (Jul-Sep 2019) with confidence intervals
4. Saves charts and CSV results to outputs/

Usage:
    python content_forecast.py
"""

import os
import sys
import warnings
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(line_buffering=True)

OUTPUT_DIR = "outputs"
WATCH_THRESHOLD = 60
SEASONAL_PERIOD = 12
TRAIN_END = "2018-12"
FORECAST_HORIZON = 3

TOP_GENRES = [
    "Drama", "Comedy", "Action", "Thriller", "Adventure",
    "Sci-Fi", "Romance", "Crime", "Fantasy", "Mystery",
]


# ============================================================================
# STEP 1: MONTHLY AGGREGATION
# ============================================================================

def load_and_aggregate():
    """Build monthly watch-hours series: overall and per-genre."""
    print("[forecast] Loading data...", flush=True)
    df = pd.read_csv(
        os.path.join(OUTPUT_DIR, "cleaned_data.csv"),
        usecols=["datetime", "duration", "genres", "watched", "click_month"],
    )
    watched = df[df["watched"] == 1].copy()
    watched["watch_hours"] = watched["duration"] / 3600

    # overall monthly
    overall = (
        watched.groupby("click_month")["watch_hours"]
        .sum()
        .sort_index()
    )
    overall.index = pd.PeriodIndex(overall.index, freq="M")
    overall.name = "watch_hours"

    # per-genre monthly (explode genres)
    watched["genre_list"] = watched["genres"].str.split(", ")
    exploded = watched.explode("genre_list")
    genre_monthly = (
        exploded[exploded["genre_list"].isin(TOP_GENRES)]
        .groupby(["click_month", "genre_list"])["watch_hours"]
        .sum()
        .unstack(fill_value=0)
        .sort_index()
    )
    genre_monthly.index = pd.PeriodIndex(genre_monthly.index, freq="M")

    print(f"[forecast] Aggregated {len(overall)} months, {len(TOP_GENRES)} genres", flush=True)
    print(f"[forecast] Overall watch-hours range: {overall.min():,.0f} - {overall.max():,.0f}", flush=True)
    return overall, genre_monthly


def plot_decomposition(series, title, filename):
    """STL-style seasonal decomposition plot."""
    ts = series.copy()
    ts.index = ts.index.to_timestamp()
    result = seasonal_decompose(ts, model="additive", period=SEASONAL_PERIOD)

    fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True)
    fig.suptitle(title, fontsize=14, fontweight="bold")

    axes[0].plot(result.observed, color="#2196F3", linewidth=1.5)
    axes[0].set_ylabel("Observed")
    axes[0].grid(alpha=0.3)

    axes[1].plot(result.trend, color="#FF9800", linewidth=1.5)
    axes[1].set_ylabel("Trend")
    axes[1].grid(alpha=0.3)

    axes[2].plot(result.seasonal, color="#4CAF50", linewidth=1.5)
    axes[2].set_ylabel("Seasonal")
    axes[2].grid(alpha=0.3)

    axes[3].plot(result.resid, color="#9E9E9E", linewidth=1.0)
    axes[3].set_ylabel("Residual")
    axes[3].grid(alpha=0.3)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[forecast] Saved {filename}", flush=True)


def plot_genre_heatmap(genre_monthly, filename):
    """Month x genre heatmap of watch-hours."""
    plot_data = genre_monthly.copy()
    plot_data.index = [str(p) for p in plot_data.index]

    fig, ax = plt.subplots(figsize=(16, 10))
    sns.heatmap(
        plot_data.T / 1000,
        cmap="YlOrRd",
        annot=True,
        fmt=".1f",
        linewidths=0.5,
        ax=ax,
        annot_kws={"size": 9},
        cbar_kws={"label": "Watch-hours (thousands)"},
    )
    ax.set_title("Monthly Watch-Hours by Genre (thousands)", fontsize=15, fontweight="bold")
    ax.set_xlabel("Month", fontsize=12)
    ax.set_ylabel("Genre", fontsize=12)
    ax.tick_params(axis='x', labelsize=10, rotation=45)
    ax.tick_params(axis='y', labelsize=11)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[forecast] Saved {filename}", flush=True)


def plot_monthly_trend(overall, filename):
    """Overall monthly watch-hours trend line."""
    ts = overall.copy()
    ts.index = ts.index.to_timestamp()

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(ts.index, ts.values, marker="o", linewidth=2, color="#2196F3", markersize=5)
    ax.fill_between(ts.index, ts.values, alpha=0.15, color="#2196F3")
    ax.set_title("Overall Monthly Watch-Hours (Jan 2017 - Jun 2019)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Month")
    ax.set_ylabel("Watch-Hours")
    ax.grid(alpha=0.3)

    avg = ts.mean()
    ax.axhline(avg, color="#FF5722", linestyle="--", alpha=0.6, label=f"Mean: {avg:,.0f}")
    ax.legend()
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[forecast] Saved {filename}", flush=True)


# ============================================================================
# STEP 2 & 3: FORECASTING MODELS + WALK-FORWARD VALIDATION
# ============================================================================

def fit_sarima(train, seasonal_order=(1, 1, 1, SEASONAL_PERIOD)):
    """Fit SARIMA model. Returns fitted model or None on failure."""
    try:
        ts = train.copy()
        ts.index = ts.index.to_timestamp()
        model = SARIMAX(
            ts,
            order=(1, 1, 1),
            seasonal_order=seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        result = model.fit(disp=False, maxiter=500)
        return result
    except Exception:
        return None


def predict_sarima(fitted, steps):
    """Forecast from a fitted SARIMA model."""
    if fitted is None:
        return None, None, None
    fc = fitted.get_forecast(steps=steps)
    mean = fc.predicted_mean.values
    ci = fc.conf_int(alpha=0.2)
    lower = ci.iloc[:, 0].values
    upper = ci.iloc[:, 1].values
    return mean, lower, upper


def fit_hw(train, seasonal="add"):
    """Fit Holt-Winters exponential smoothing. Returns fitted model or None."""
    try:
        ts = train.copy()
        ts.index = ts.index.to_timestamp()
        model = ExponentialSmoothing(
            ts,
            trend="add",
            seasonal=seasonal,
            seasonal_periods=SEASONAL_PERIOD,
            initialization_method="estimated",
        )
        result = model.fit(optimized=True)
        return result
    except Exception:
        return None


def predict_hw(fitted, steps):
    """Forecast from a fitted HW model. CI approximated via residual std."""
    if fitted is None:
        return None, None, None
    mean = fitted.forecast(steps).values
    residuals = fitted.resid
    std = residuals.std()
    z = 1.28  # 80% CI
    lower = mean - z * std
    upper = mean + z * std
    return mean, lower, upper


def fit_prophet(train):
    """Fit Prophet model. Returns (model, forecast_df) or (None, None)."""
    if not PROPHET_AVAILABLE:
        return None
    try:
        ts = train.copy()
        ts.index = ts.index.to_timestamp()
        pdf = pd.DataFrame({"ds": ts.index, "y": ts.values})
        m = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=False,
            daily_seasonality=False,
            interval_width=0.80,
            changepoint_prior_scale=0.05,
        )
        m.fit(pdf)
        return m
    except Exception:
        return None


def predict_prophet(fitted, steps, last_date=None):
    """Forecast from a fitted Prophet model."""
    if fitted is None:
        return None, None, None
    future = fitted.make_future_dataframe(periods=steps, freq="MS")
    fc = fitted.predict(future)
    fc_tail = fc.tail(steps)
    mean = fc_tail["yhat"].values
    lower = fc_tail["yhat_lower"].values
    upper = fc_tail["yhat_upper"].values
    return mean, lower, upper


def walk_forward_validate(series, train_end=TRAIN_END):
    """
    Validate SARIMA and HW on the hold-out period.
    Returns dict with metrics per model.
    """
    train = series[series.index <= pd.Period(train_end, freq="M")]
    test = series[series.index > pd.Period(train_end, freq="M")]
    n_test = len(test)

    if n_test == 0 or len(train) < SEASONAL_PERIOD + 2:
        return None

    actual = test.values
    results = {}

    # SARIMA
    sarima_fit = fit_sarima(train)
    sarima_pred, _, _ = predict_sarima(sarima_fit, n_test)
    if sarima_pred is not None:
        mae = np.mean(np.abs(actual - sarima_pred))
        mape = np.mean(np.abs((actual - sarima_pred) / np.clip(actual, 1, None))) * 100
        rmse = np.sqrt(np.mean((actual - sarima_pred) ** 2))
        results["SARIMA"] = {"mae": mae, "mape": mape, "rmse": rmse, "pred": sarima_pred}

    # Holt-Winters
    hw_fit = fit_hw(train)
    hw_pred, _, _ = predict_hw(hw_fit, n_test)
    if hw_pred is not None:
        mae = np.mean(np.abs(actual - hw_pred))
        mape = np.mean(np.abs((actual - hw_pred) / np.clip(actual, 1, None))) * 100
        rmse = np.sqrt(np.mean((actual - hw_pred) ** 2))
        results["HoltWinters"] = {"mae": mae, "mape": mape, "rmse": rmse, "pred": hw_pred}

    # Prophet
    if PROPHET_AVAILABLE:
        prophet_fit = fit_prophet(train)
        prophet_pred, _, _ = predict_prophet(prophet_fit, n_test)
        if prophet_pred is not None:
            mae = np.mean(np.abs(actual - prophet_pred))
            mape = np.mean(np.abs((actual - prophet_pred) / np.clip(actual, 1, None))) * 100
            rmse = np.sqrt(np.mean((actual - prophet_pred) ** 2))
            results["Prophet"] = {"mae": mae, "mape": mape, "rmse": rmse, "pred": prophet_pred}

    if results:
        best_model = min(results, key=lambda m: results[m]["mape"])
        for m in results:
            results[m]["is_best"] = (m == best_model)

    return {"train": train, "test": test, "actual": actual, "models": results}


def select_best_model(validation_result):
    """Return the name of the best model from validation."""
    if validation_result is None or not validation_result["models"]:
        return "HoltWinters"
    for name, info in validation_result["models"].items():
        if info.get("is_best"):
            return name
    return list(validation_result["models"].keys())[0]


# ============================================================================
# STEP 4: 3-MONTH FORECAST
# ============================================================================

def forecast_series(series, model_name, steps=FORECAST_HORIZON):
    """Fit on full series and forecast `steps` ahead. Returns (mean, lower, upper)."""
    if model_name == "SARIMA":
        fitted = fit_sarima(series)
        return predict_sarima(fitted, steps)
    elif model_name == "Prophet":
        fitted = fit_prophet(series)
        return predict_prophet(fitted, steps)
    else:
        fitted = fit_hw(series)
        return predict_hw(fitted, steps)


def plot_forecast(series, forecast_mean, forecast_lower, forecast_upper,
                  title, filename, model_name, validation_result=None):
    """Plot historical series + forecast with CI."""
    ts = series.copy()
    ts.index = ts.index.to_timestamp()

    last_date = ts.index[-1]
    forecast_dates = pd.date_range(start=last_date + pd.offsets.MonthBegin(1),
                                   periods=len(forecast_mean), freq="MS")

    fig, ax = plt.subplots(figsize=(14, 6))

    # historical
    ax.plot(ts.index, ts.values, marker="o", linewidth=2, color="#2196F3",
            markersize=4, label="Historical", zorder=3)

    # validation overlay
    if validation_result and validation_result["models"]:
        test_ts = validation_result["test"]
        test_idx = test_ts.index.to_timestamp()
        best = select_best_model(validation_result)
        pred = validation_result["models"][best]["pred"]
        ax.plot(test_idx, pred, marker="s", linewidth=1.5, color="#FF9800",
                markersize=4, linestyle="--", label=f"Validation ({best})", zorder=3)

    # forecast
    ax.plot(forecast_dates, forecast_mean, marker="D", linewidth=2,
            color="#4CAF50", markersize=6, label=f"Forecast ({model_name})", zorder=4)
    ax.fill_between(forecast_dates, forecast_lower, forecast_upper,
                    alpha=0.2, color="#4CAF50", label="80% CI")

    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("Month")
    ax.set_ylabel("Watch-Hours")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[forecast] Saved {filename}", flush=True)


# ============================================================================
# MAIN
# ============================================================================

def run():
    t0 = time.time()
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ── Step 1: Aggregation & Visualisation ──
    overall, genre_monthly = load_and_aggregate()

    plot_monthly_trend(overall, "forecast_monthly_trend.png")
    plot_decomposition(overall, "Overall Watch-Hours: Seasonal Decomposition",
                       "forecast_decomposition.png")
    plot_genre_heatmap(genre_monthly, "forecast_genre_heatmap.png")

    # ── Step 2-3: Validation ──
    print("\n[forecast] === WALK-FORWARD VALIDATION ===", flush=True)

    all_validation = {}

    # overall
    print("[forecast] Validating: Overall", flush=True)
    val = walk_forward_validate(overall)
    all_validation["Overall"] = val
    if val and val["models"]:
        for m, info in val["models"].items():
            star = " *BEST*" if info.get("is_best") else ""
            print(f"  {m}: MAE={info['mae']:,.0f}  MAPE={info['mape']:.1f}%  RMSE={info['rmse']:,.0f}{star}", flush=True)

    # per-genre
    for genre in TOP_GENRES:
        print(f"[forecast] Validating: {genre}", flush=True)
        series = genre_monthly[genre] if genre in genre_monthly.columns else None
        if series is None or series.sum() == 0:
            print(f"  Skipped (no data)", flush=True)
            continue
        val = walk_forward_validate(series)
        all_validation[genre] = val
        if val and val["models"]:
            for m, info in val["models"].items():
                star = " *BEST*" if info.get("is_best") else ""
                print(f"  {m}: MAE={info['mae']:,.0f}  MAPE={info['mape']:.1f}%  RMSE={info['rmse']:,.0f}{star}", flush=True)

    # save validation summary
    val_rows = []
    for series_name, val in all_validation.items():
        if val and val["models"]:
            for model_name, info in val["models"].items():
                val_rows.append({
                    "series": series_name,
                    "model": model_name,
                    "MAE": round(info["mae"], 1),
                    "MAPE": round(info["mape"], 2),
                    "RMSE": round(info["rmse"], 1),
                    "best": info.get("is_best", False),
                })
    val_df = pd.DataFrame(val_rows)
    val_df.to_csv(os.path.join(OUTPUT_DIR, "forecast_validation.csv"), index=False)
    print(f"\n[forecast] Saved forecast_validation.csv ({len(val_rows)} rows)", flush=True)

    # ── Step 4: 3-Month Forecast ──
    print("\n[forecast] === 3-MONTH FORECAST (Jul-Sep 2019) ===", flush=True)

    forecast_months = ["2019-07", "2019-08", "2019-09"]
    forecast_results = []

    # overall forecast
    best_overall = select_best_model(all_validation.get("Overall"))
    mean_o, lower_o, upper_o = forecast_series(overall, best_overall)
    if mean_o is not None:
        print(f"[forecast] Overall ({best_overall}):", flush=True)
        for i, m in enumerate(forecast_months):
            print(f"  {m}: {mean_o[i]:,.0f}  [{lower_o[i]:,.0f} - {upper_o[i]:,.0f}]", flush=True)
            forecast_results.append({
                "series": "Overall", "month": m, "model": best_overall,
                "forecast": round(mean_o[i], 1),
                "lower_80": round(lower_o[i], 1),
                "upper_80": round(upper_o[i], 1),
            })

        plot_forecast(overall, mean_o, lower_o, upper_o,
                      f"Overall Watch-Hours Forecast ({best_overall})",
                      "forecast_overall.png", best_overall,
                      all_validation.get("Overall"))

    # per-genre forecasts
    for genre in TOP_GENRES:
        series = genre_monthly[genre] if genre in genre_monthly.columns else None
        if series is None or series.sum() == 0:
            continue
        best_g = select_best_model(all_validation.get(genre))
        mean_g, lower_g, upper_g = forecast_series(series, best_g)
        if mean_g is not None:
            print(f"[forecast] {genre} ({best_g}):", flush=True)
            for i, m in enumerate(forecast_months):
                print(f"  {m}: {mean_g[i]:,.0f}  [{lower_g[i]:,.0f} - {upper_g[i]:,.0f}]", flush=True)
                forecast_results.append({
                    "series": genre, "month": m, "model": best_g,
                    "forecast": round(mean_g[i], 1),
                    "lower_80": round(lower_g[i], 1),
                    "upper_80": round(upper_g[i], 1),
                })

            plot_forecast(series, mean_g, lower_g, upper_g,
                          f"{genre} Watch-Hours Forecast ({best_g})",
                          f"forecast_{genre.lower().replace('-', '')}.png",
                          best_g, all_validation.get(genre))

    # save forecast
    fc_df = pd.DataFrame(forecast_results)
    fc_df.to_csv(os.path.join(OUTPUT_DIR, "content_forecast.csv"), index=False)
    print(f"\n[forecast] Saved content_forecast.csv ({len(forecast_results)} rows)", flush=True)

    # ── Growth analysis for executive recommendations ──
    print("\n[forecast] === GENRE GROWTH ANALYSIS ===", flush=True)
    growth_rows = []
    for genre in TOP_GENRES:
        s = genre_monthly[genre] if genre in genre_monthly.columns else None
        if s is None:
            continue
        y1 = s[s.index.year == 2017].sum()
        y2 = s[s.index.year == 2018].sum()
        h1_2019 = s[s.index.year == 2019].sum()
        yoy_growth = ((y2 - y1) / y1 * 100) if y1 > 0 else 0
        share_2018 = y2 / genre_monthly[genre_monthly.index.year == 2018].sum().sum() * 100

        fc_total = sum(r["forecast"] for r in forecast_results if r["series"] == genre)
        growth_rows.append({
            "genre": genre,
            "2017_hours": round(y1),
            "2018_hours": round(y2),
            "H1_2019_hours": round(h1_2019),
            "yoy_growth_pct": round(yoy_growth, 1),
            "share_2018_pct": round(share_2018, 1),
            "forecast_Q3_2019": round(fc_total),
        })
        print(f"  {genre}: 2017={y1:,.0f}h  2018={y2:,.0f}h  YoY={yoy_growth:+.1f}%  "
              f"share={share_2018:.1f}%  Q3fc={fc_total:,.0f}h", flush=True)

    growth_df = pd.DataFrame(growth_rows)
    growth_df.to_csv(os.path.join(OUTPUT_DIR, "genre_growth_analysis.csv"), index=False)

    elapsed = time.time() - t0
    print(f"\n[forecast] COMPLETE in {elapsed:.1f}s", flush=True)
    return forecast_results, val_df, growth_df


if __name__ == "__main__":
    run()
