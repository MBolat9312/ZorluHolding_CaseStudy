"""
Genre Combination Analysis
===========================
Full analysis of 2-genre and 3-genre combinations:
  A. Volume & Viewing Habits
  B. Return-to-Finish Rates
  C. Retention & Churn
  D. Content Lifecycle Decay
  E. Monthly Forecasting (Prophet + Holt-Winters)
  F. Investment Scorecard

Usage:
    python genre_combo_analysis.py
"""

import os, sys, time, warnings, itertools
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from scipy.optimize import curve_fit
from statsmodels.tsa.holtwinters import ExponentialSmoothing

try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(line_buffering=True)

OUTPUT_DIR = "outputs"
WATCH_THRESHOLD = 60
MEDIUM_MIN = 20 * 60
MEDIUM_MAX = 60 * 60
CHURN_CUTOFF = "2019-04-01"
OBS_START = "2018-01-01"
TRAIN_END = "2018-12"
FORECAST_HORIZON = 3
MIN_EVENTS = 5000
TOP_N_PAIRS = 10
TOP_N_TRIPLES = 8

TOP_GENRES = [
    "Drama", "Comedy", "Action", "Thriller", "Adventure",
    "Sci-Fi", "Romance", "Crime", "Fantasy", "Mystery",
]

UK_ARPU_MONTHLY = 10.99  # GBP, Netflix UK standard plan circa 2019

CLUSTER_NAMES = {
    -1: "Casual/Bouncers", 0: "Prestige Drama", 1: "Doc & Niche",
    2: "Thriller/Crime", 3: "Family/Anim", 4: "Rom-Com/Light",
    5: "Action/Sci-Fi",
}


# ============================================================================
# DATA LOADING & COMBO EXTRACTION
# ============================================================================

def load_data():
    print("[combo] Loading data...", flush=True)
    df = pd.read_csv(os.path.join(OUTPUT_DIR, "cleaned_data.csv"))
    df["datetime"] = pd.to_datetime(df["datetime"])
    cl = pd.read_csv(os.path.join(OUTPUT_DIR, "user_clusters.csv"))
    df = df.merge(cl, on="user_id", how="left")
    df["cluster"] = df["cluster"].fillna(-1).astype(int)
    df["genre_list"] = df["genres"].str.split(", ")
    df["watch_hours"] = df["duration"] / 3600
    print(f"[combo] Loaded {len(df):,} events, {df['user_id'].nunique():,} users", flush=True)
    return df


def extract_combos(genre_list, n):
    """Extract sorted n-genre combos from a genre list, filtered to TOP_GENRES."""
    filtered = sorted(set(g for g in genre_list if g in TOP_GENRES))
    if len(filtered) < n:
        return []
    return [" + ".join(c) for c in itertools.combinations(filtered, n)]


def build_combo_events(df, n):
    """Expand each event into its n-genre combos, returning a long DataFrame."""
    print(f"[combo] Extracting {n}-genre combos...", flush=True)
    df = df.copy()
    df["combos"] = df["genre_list"].apply(lambda gl: extract_combos(gl, n))
    exploded = df[df["combos"].map(len) > 0].explode("combos").rename(columns={"combos": "combo"})
    counts = exploded["combo"].value_counts()
    top_combos = counts[counts >= MIN_EVENTS].head(TOP_N_PAIRS if n == 2 else TOP_N_TRIPLES).index.tolist()
    exploded = exploded[exploded["combo"].isin(top_combos)]
    print(f"[combo] Selected {len(top_combos)} {n}-genre combos (>= {MIN_EVENTS} events)", flush=True)
    for c in top_combos:
        print(f"  {c}: {counts[c]:,} events", flush=True)
    return exploded, top_combos


# ============================================================================
# BLOCK A: VOLUME & VIEWING HABITS
# ============================================================================

def analysis_volume(combo_df, combos, label):
    print(f"\n[combo] === BLOCK A: VOLUME & VIEWING HABITS ({label}) ===", flush=True)

    watched = combo_df[combo_df["watched"] == 1]

    stats = watched.groupby("combo").agg(
        total_events=("movie_id", "size"),
        total_wh=("watch_hours", "sum"),
        mean_duration_min=("duration", lambda x: x.mean() / 60),
        median_duration_min=("duration", lambda x: x.median() / 60),
        unique_users=("user_id", "nunique"),
        unique_movies=("movie_id", "nunique"),
    ).sort_values("total_wh", ascending=False)

    bounce_rates = combo_df.groupby("combo").agg(
        total=("watched", "size"),
        bounced=("watched", lambda x: (x == 0).sum()),
    )
    bounce_rates["bounce_rate"] = bounce_rates["bounced"] / bounce_rates["total"]
    stats = stats.join(bounce_rates[["bounce_rate"]])

    combo_df_w = watched.copy()
    combo_df_w["click_month"] = combo_df_w["datetime"].dt.to_period("M")
    monthly = combo_df_w.groupby(["click_month", "combo"])["watch_hours"].sum().unstack(fill_value=0)
    monthly = monthly[combos].sort_index()

    print("[combo] Volume summary:", flush=True)
    for c, row in stats.iterrows():
        print(f"  {c}: WH={row['total_wh']:,.0f}, users={row['unique_users']:,}, "
              f"avg_dur={row['mean_duration_min']:.1f}min, bounce={row['bounce_rate']:.1%}", flush=True)

    return stats, monthly


# ============================================================================
# BLOCK B: RETURN-TO-FINISH
# ============================================================================

def analysis_return_rates(combo_df, combos, label):
    print(f"\n[combo] === BLOCK B: RETURN-TO-FINISH ({label}) ===", flush=True)

    medium = combo_df[
        (combo_df["duration"] >= MEDIUM_MIN) & (combo_df["duration"] < MEDIUM_MAX)
    ].copy()

    if len(medium) == 0:
        print("[combo] No medium-duration events found.", flush=True)
        return pd.DataFrame()

    medium_pairs = medium[["user_id", "movie_id", "datetime", "combo"]].copy()
    medium_pairs = medium_pairs.rename(columns={"datetime": "partial_dt"})

    all_views = combo_df[["user_id", "movie_id", "datetime"]].drop_duplicates()

    merged = medium_pairs.merge(all_views, on=["user_id", "movie_id"], how="left")
    later = merged[merged["datetime"] > merged["partial_dt"]]

    returned_keys = later[["user_id", "movie_id", "partial_dt", "combo"]].drop_duplicates(
        subset=["user_id", "movie_id", "partial_dt", "combo"]
    )

    medium_unique = medium_pairs.drop_duplicates(subset=["user_id", "movie_id", "partial_dt", "combo"])
    medium_unique = medium_unique.set_index(["user_id", "movie_id", "partial_dt", "combo"])
    returned_keys = returned_keys.set_index(["user_id", "movie_id", "partial_dt", "combo"])
    medium_unique["returned"] = medium_unique.index.isin(returned_keys.index).astype(int)
    medium_unique = medium_unique.reset_index()

    return_stats = medium_unique.groupby("combo").agg(
        partial_views=("returned", "size"),
        returns=("returned", "sum"),
    )
    return_stats["return_rate"] = return_stats["returns"] / return_stats["partial_views"]
    return_stats = return_stats.sort_values("return_rate", ascending=False)

    print("[combo] Return-to-finish rates:", flush=True)
    for c, row in return_stats.iterrows():
        print(f"  {c}: {row['return_rate']:.1%} (n={int(row['partial_views'])})", flush=True)

    return return_stats


# ============================================================================
# BLOCK C: RETENTION
# ============================================================================

def analysis_retention(combo_df, combos, label):
    print(f"\n[combo] === BLOCK C: RETENTION ({label}) ===", flush=True)

    watched = combo_df[combo_df["watched"] == 1].copy()
    cutoff = pd.Timestamp(CHURN_CUTOFF)
    obs_start = pd.Timestamp(OBS_START)

    user_combo_wh = watched.groupby(["user_id", "combo"])["watch_hours"].sum().reset_index()
    primary_combo = user_combo_wh.sort_values("watch_hours", ascending=False).drop_duplicates("user_id")
    primary_combo = primary_combo.rename(columns={"combo": "primary_combo"})

    user_activity = combo_df.groupby("user_id").agg(
        first_act=("datetime", "min"),
        last_act=("datetime", "max"),
    )
    user_activity = user_activity[user_activity["first_act"] >= obs_start]
    user_activity["retained"] = (user_activity["last_act"] >= cutoff).astype(int)
    user_activity = user_activity.merge(primary_combo[["user_id", "primary_combo"]], left_index=True, right_on="user_id", how="inner")

    retention_by_combo = user_activity.groupby("primary_combo").agg(
        n_users=("retained", "size"),
        n_retained=("retained", "sum"),
    )
    retention_by_combo["retention_rate"] = retention_by_combo["n_retained"] / retention_by_combo["n_users"]
    retention_by_combo = retention_by_combo[retention_by_combo["n_users"] >= 30].sort_values("retention_rate", ascending=False)

    print("[combo] Retention by primary combo:", flush=True)
    for c, row in retention_by_combo.iterrows():
        print(f"  {c}: {row['retention_rate']:.1%} ({int(row['n_retained'])}/{int(row['n_users'])})", flush=True)

    return retention_by_combo


# ============================================================================
# BLOCK D: CONTENT LIFECYCLE DECAY
# ============================================================================

def exp_decay(t, A, lam):
    return A * np.exp(-lam * t)


def analysis_lifecycle(combo_df, combos, label):
    print(f"\n[combo] === BLOCK D: CONTENT LIFECYCLE DECAY ({label}) ===", flush=True)

    watched = combo_df[combo_df["watched"] == 1].copy()

    first_seen = watched.groupby("movie_id")["datetime"].min().rename("first_seen")
    watched = watched.merge(first_seen, on="movie_id")
    watched["days_since"] = (watched["datetime"] - watched["first_seen"]).dt.days
    watched["week_bucket"] = watched["days_since"] // 7

    results = {}
    for combo in combos:
        c_data = watched[watched["combo"] == combo]
        c_decay = c_data.groupby("week_bucket").size()
        c_decay = c_decay[c_decay.index <= 26]
        if len(c_decay) < 5 or c_decay.iloc[0] == 0:
            continue
        c_norm = c_decay / c_decay.iloc[0]
        t_vals = c_norm.index.values.astype(float)
        y_vals = c_norm.values
        try:
            popt, _ = curve_fit(exp_decay, t_vals, y_vals, p0=[1.0, 0.3], maxfev=5000)
            if popt[1] <= 0:
                results[combo] = {"half_life_weeks": None, "lambda": None, "week0_views": int(c_decay.iloc[0])}
                continue
            hl = np.log(2) / popt[1]
            results[combo] = {
                "half_life_weeks": round(hl, 2),
                "lambda": round(popt[1], 4),
                "week0_views": int(c_decay.iloc[0]),
            }
            print(f"  {combo}: half-life = {hl:.1f} weeks, week-0 = {c_decay.iloc[0]:,}", flush=True)
        except Exception:
            results[combo] = {"half_life_weeks": None, "lambda": None, "week0_views": int(c_decay.iloc[0])}

    return results


# ============================================================================
# BLOCK E: FORECASTING
# ============================================================================

def fit_hw(train):
    try:
        ts = train.copy()
        ts.index = ts.index.to_timestamp()
        model = ExponentialSmoothing(
            ts, trend="add", seasonal="add", seasonal_periods=12,
            initialization_method="estimated",
        )
        result = model.fit(optimized=True)
        return result
    except Exception:
        return None


def predict_hw(fitted, steps):
    if fitted is None:
        return None, None, None
    mean = fitted.forecast(steps).values
    std = fitted.resid.std()
    z = 1.28
    return mean, mean - z * std, mean + z * std


def fit_prophet(train):
    if not PROPHET_AVAILABLE:
        return None
    try:
        ts = train.copy()
        ts.index = ts.index.to_timestamp()
        pdf = pd.DataFrame({"ds": ts.index, "y": ts.values})
        m = Prophet(
            yearly_seasonality=True, weekly_seasonality=False,
            daily_seasonality=False, interval_width=0.80,
            changepoint_prior_scale=0.05,
        )
        m.fit(pdf)
        return m
    except Exception:
        return None


def predict_prophet(fitted, steps):
    if fitted is None:
        return None, None, None
    future = fitted.make_future_dataframe(periods=steps, freq="MS")
    fc = fitted.predict(future).tail(steps)
    return fc["yhat"].values, fc["yhat_lower"].values, fc["yhat_upper"].values


def analysis_forecasting(monthly_series, combos, label):
    print(f"\n[combo] === BLOCK E: FORECASTING ({label}) ===", flush=True)

    monthly_series = monthly_series.copy()
    if not isinstance(monthly_series.index, pd.PeriodIndex):
        monthly_series.index = pd.PeriodIndex(monthly_series.index, freq="M")
    train_end = pd.Period(TRAIN_END, freq="M")
    forecast_months = ["2019-07", "2019-08", "2019-09"]

    validation_results = {}
    forecast_results = []

    for combo in combos:
        if combo not in monthly_series.columns:
            continue
        series = monthly_series[combo]
        train = series[series.index <= train_end]
        test = series[series.index > train_end]

        if len(train) < 14 or len(test) == 0:
            print(f"  {combo}: insufficient data (train={len(train)}, test={len(test)})", flush=True)
            continue

        actual = test.values
        models = {}

        hw_fit = fit_hw(train)
        hw_pred, _, _ = predict_hw(hw_fit, len(test))
        if hw_pred is not None:
            mae = np.mean(np.abs(actual - hw_pred))
            mape = np.mean(np.abs((actual - hw_pred) / np.clip(actual, 1, None))) * 100
            models["HoltWinters"] = {"mae": mae, "mape": mape, "pred": hw_pred}

        if PROPHET_AVAILABLE:
            p_fit = fit_prophet(train)
            p_pred, _, _ = predict_prophet(p_fit, len(test))
            if p_pred is not None:
                mae = np.mean(np.abs(actual - p_pred))
                mape = np.mean(np.abs((actual - p_pred) / np.clip(actual, 1, None))) * 100
                models["Prophet"] = {"mae": mae, "mape": mape, "pred": p_pred}

        if not models:
            continue

        best = min(models, key=lambda m: models[m]["mape"])
        validation_results[combo] = {"best_model": best, "mape": models[best]["mape"],
                                      "mae": models[best]["mae"], "models": models}
        print(f"  {combo}: best={best}, MAPE={models[best]['mape']:.1f}%", flush=True)

        # Q3 forecast using best model on full series
        if best == "Prophet":
            fitted = fit_prophet(series)
            mean, lower, upper = predict_prophet(fitted, FORECAST_HORIZON)
        else:
            fitted = fit_hw(series)
            mean, lower, upper = predict_hw(fitted, FORECAST_HORIZON)

        if mean is not None:
            for i, m in enumerate(forecast_months):
                forecast_results.append({
                    "combo": combo, "month": m, "model": best,
                    "forecast_wh": round(float(mean[i]), 1),
                    "lower_80": round(float(lower[i]), 1),
                    "upper_80": round(float(upper[i]), 1),
                })

    return validation_results, forecast_results


# ============================================================================
# BLOCK F: INVESTMENT SCORECARD
# ============================================================================

def build_scorecard(volume_stats, return_stats, retention_stats, lifecycle_results,
                    validation_results, forecast_results, combos, label):
    print(f"\n[combo] === BLOCK F: INVESTMENT SCORECARD ({label}) ===", flush=True)

    rows = []
    fc_df = pd.DataFrame(forecast_results) if forecast_results else pd.DataFrame()

    for combo in combos:
        row = {"combo": combo}

        # Volume rank (by total WH)
        if combo in volume_stats.index:
            row["total_wh"] = volume_stats.loc[combo, "total_wh"]
            row["unique_users"] = volume_stats.loc[combo, "unique_users"]
            row["bounce_rate"] = volume_stats.loc[combo, "bounce_rate"]
        else:
            row["total_wh"] = 0
            row["unique_users"] = 0
            row["bounce_rate"] = 1.0

        # Return rate
        if not return_stats.empty and combo in return_stats.index:
            row["return_rate"] = return_stats.loc[combo, "return_rate"]
        else:
            row["return_rate"] = np.nan

        # Retention rate
        if not retention_stats.empty and combo in retention_stats.index:
            row["retention_rate"] = retention_stats.loc[combo, "retention_rate"]
        else:
            row["retention_rate"] = np.nan

        # Half-life
        if combo in lifecycle_results and lifecycle_results[combo]["half_life_weeks"]:
            row["half_life_weeks"] = lifecycle_results[combo]["half_life_weeks"]
        else:
            row["half_life_weeks"] = np.nan

        # Forecast MAPE & Q3 total
        if combo in validation_results:
            row["validation_mape"] = validation_results[combo]["mape"]
        else:
            row["validation_mape"] = np.nan

        if not fc_df.empty and combo in fc_df["combo"].values:
            row["forecast_q3_wh"] = fc_df[fc_df["combo"] == combo]["forecast_wh"].sum()
        else:
            row["forecast_q3_wh"] = np.nan

        rows.append(row)

    scorecard = pd.DataFrame(rows).set_index("combo")

    # Percentile ranking (0-1, higher = better) for each dimension
    def pct_rank(series, ascending=True):
        if series.dropna().empty:
            return series
        return series.rank(ascending=ascending, pct=True)

    scorecard["score_volume"] = pct_rank(scorecard["total_wh"])
    scorecard["score_return"] = pct_rank(scorecard["return_rate"])
    scorecard["score_retention"] = pct_rank(scorecard["retention_rate"])
    scorecard["score_durability"] = pct_rank(scorecard["half_life_weeks"])
    scorecard["score_accuracy"] = pct_rank(scorecard["validation_mape"], ascending=False)  # lower MAPE = better
    scorecard["score_growth"] = pct_rank(scorecard["forecast_q3_wh"])

    score_cols = [c for c in scorecard.columns if c.startswith("score_")]
    scorecard["composite_score"] = scorecard[score_cols].mean(axis=1)
    scorecard = scorecard.sort_values("composite_score", ascending=False)

    print(f"[combo] Scorecard ({label}):", flush=True)
    for c, row in scorecard.iterrows():
        print(f"  {c}: composite={row['composite_score']:.2f}, WH={row['total_wh']:,.0f}, "
              f"ret={row.get('retention_rate', 0):.1%}, HL={row.get('half_life_weeks', 0):.1f}w", flush=True)

    return scorecard


# ============================================================================
# CHART GENERATION
# ============================================================================

def plot_volume_ranking(stats_2, stats_3):
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))

    for ax, stats, title in zip(axes, [stats_2, stats_3], ["2-Genre Combos", "3-Genre Combos"]):
        s = stats.sort_values("total_wh", ascending=True)
        colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(s)))
        bars = ax.barh(s.index, s["total_wh"], color=colors)
        ax.set_title(f"Total Watch-Hours: {title}", fontsize=14, fontweight="bold")
        ax.set_xlabel("Watch-Hours")
        for bar, wh in zip(bars, s["total_wh"]):
            ax.text(bar.get_width() + 50, bar.get_y() + bar.get_height() / 2,
                    f"{wh:,.0f}", va="center", fontsize=9)
        ax.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "combo_volume_ranking.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[combo] Saved {path}", flush=True)


def plot_combo_heatmap(monthly_2, monthly_3):
    fig, axes = plt.subplots(2, 1, figsize=(18, 14))

    for ax, monthly, title in zip(axes, [monthly_2, monthly_3], ["2-Genre", "3-Genre"]):
        plot_data = monthly.copy()
        plot_data.index = [str(p) for p in plot_data.index]
        sns.heatmap(
            plot_data.T / 1000, cmap="YlOrRd", annot=True, fmt=".1f",
            linewidths=0.5, ax=ax, annot_kws={"size": 7},
            cbar_kws={"label": "Watch-hours (thousands)"},
        )
        ax.set_title(f"Monthly Watch-Hours: {title} Combos (thousands)", fontsize=14, fontweight="bold")
        ax.set_xlabel("Month", fontsize=11)
        ax.tick_params(axis="x", labelsize=8, rotation=45)
        ax.tick_params(axis="y", labelsize=9)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "combo_heatmap.png")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[combo] Saved {path}", flush=True)


def plot_retention_decay(retention_2, retention_3, lifecycle_2, lifecycle_3,
                         return_2, return_3):
    fig = plt.figure(figsize=(20, 12))
    gs = gridspec.GridSpec(2, 3, hspace=0.35, wspace=0.3)

    def _plot_retention(ax, ret_stats, title):
        if ret_stats.empty:
            ax.text(0.5, 0.5, "Insufficient data", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(title, fontsize=13, fontweight="bold")
            return
        s = ret_stats.sort_values("retention_rate", ascending=True)
        bars = ax.barh(s.index, s["retention_rate"] * 100,
                       color=plt.cm.RdYlGn(np.linspace(0.2, 0.8, len(s))))
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_xlabel("Retention Rate (%)")
        for bar, rate in zip(bars, s["retention_rate"]):
            ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
                    f"{rate:.1%}", va="center", fontsize=9)
        ax.grid(axis="x", alpha=0.3)

    _plot_retention(fig.add_subplot(gs[0, 0]), retention_2, "Retention: 2-Genre Combos")
    _plot_retention(fig.add_subplot(gs[1, 0]), retention_3, "Retention: 3-Genre Combos")

    def _plot_halflife(ax, lc_results, title):
        if not lc_results:
            ax.text(0.5, 0.5, "Insufficient data", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(title, fontsize=13, fontweight="bold")
            return
        valid = {k: v for k, v in lc_results.items() if v.get("half_life_weeks")}
        if not valid:
            return
        sorted_hl = sorted(valid.items(), key=lambda x: x[1]["half_life_weeks"])
        names = [x[0] for x in sorted_hl]
        hls = [x[1]["half_life_weeks"] for x in sorted_hl]
        bars = ax.barh(names, hls, color="#4CAF50")
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_xlabel("Half-Life (weeks)")
        for bar, hl in zip(bars, hls):
            ax.text(bar.get_width() + 0.05, bar.get_y() + bar.get_height() / 2,
                    f"{hl:.1f}w", va="center", fontsize=9)
        ax.grid(axis="x", alpha=0.3)

    _plot_halflife(fig.add_subplot(gs[0, 1]), lifecycle_2, "Half-Life: 2-Genre Combos")
    _plot_halflife(fig.add_subplot(gs[1, 1]), lifecycle_3, "Half-Life: 3-Genre Combos")

    def _plot_returns(ax, ret_stats, title):
        if ret_stats.empty:
            ax.text(0.5, 0.5, "Insufficient data", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(title, fontsize=13, fontweight="bold")
            return
        s = ret_stats.sort_values("return_rate", ascending=True)
        bars = ax.barh(s.index, s["return_rate"] * 100,
                       color=plt.cm.Blues(np.linspace(0.3, 0.8, len(s))))
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_xlabel("Return Rate (%)")
        for bar, rate in zip(bars, s["return_rate"]):
            ax.text(bar.get_width() + 0.2, bar.get_y() + bar.get_height() / 2,
                    f"{rate:.1%}", va="center", fontsize=9)
        ax.grid(axis="x", alpha=0.3)

    _plot_returns(fig.add_subplot(gs[0, 2]), return_2, "Return Rate: 2-Genre")
    _plot_returns(fig.add_subplot(gs[1, 2]), return_3, "Return Rate: 3-Genre")

    plt.savefig(os.path.join(OUTPUT_DIR, "combo_retention_decay.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[combo] Saved combo_retention_decay.png", flush=True)


def plot_forecast_chart(forecast_results, validation_results, monthly_2, monthly_3):
    if not forecast_results:
        return
    fc_df = pd.DataFrame(forecast_results)
    all_combos = fc_df["combo"].unique()

    n_combos = len(all_combos)
    if n_combos == 0:
        return

    cols = min(3, n_combos)
    rows = (n_combos + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(7 * cols, 5 * rows), squeeze=False)

    for idx, combo in enumerate(all_combos):
        ax = axes[idx // cols][idx % cols]
        monthly = monthly_2 if combo in monthly_2.columns else monthly_3
        if combo not in monthly.columns:
            continue
        series = monthly[combo]
        ts = series.copy()
        ts.index = ts.index.to_timestamp()

        ax.plot(ts.index, ts.values, marker="o", linewidth=2, color="#2196F3",
                markersize=4, label="Historical", zorder=3)

        combo_fc = fc_df[fc_df["combo"] == combo]
        fc_dates = pd.to_datetime(combo_fc["month"])
        ax.plot(fc_dates, combo_fc["forecast_wh"], marker="D", linewidth=2,
                color="#4CAF50", markersize=6, label=f"Forecast ({combo_fc['model'].iloc[0]})", zorder=4)
        ax.fill_between(fc_dates, combo_fc["lower_80"], combo_fc["upper_80"],
                        alpha=0.2, color="#4CAF50", label="80% CI")

        if combo in validation_results:
            val = validation_results[combo]
            ax.set_title(f"{combo}\n(MAPE: {val['mape']:.1f}%)", fontsize=11, fontweight="bold")
        else:
            ax.set_title(combo, fontsize=11, fontweight="bold")
        ax.set_xlabel("Month")
        ax.set_ylabel("Watch-Hours")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
        ax.tick_params(axis="x", rotation=30, labelsize=8)

    for idx in range(n_combos, rows * cols):
        axes[idx // cols][idx % cols].set_visible(False)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "combo_forecast.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[combo] Saved {path}", flush=True)


def plot_scorecard(scorecard_2, scorecard_3):
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))

    score_cols = ["score_volume", "score_return", "score_retention",
                  "score_durability", "score_accuracy", "score_growth"]
    dim_labels = ["Volume", "Return Rate", "Retention", "Durability", "Forecast\nAccuracy", "Growth"]

    for ax, sc, title in zip(axes, [scorecard_2, scorecard_3], ["2-Genre", "3-Genre"]):
        if sc.empty or not any(c in sc.columns for c in score_cols):
            ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(title, fontsize=14, fontweight="bold")
            continue

        available_cols = [c for c in score_cols if c in sc.columns]
        available_labels = [dim_labels[score_cols.index(c)] for c in available_cols]

        top = sc.head(6)
        data = top[available_cols].fillna(0).values

        x = np.arange(len(available_labels))
        width = 0.8 / len(top)
        colors = plt.cm.Set2(np.linspace(0, 1, len(top)))

        for i, (combo, row_data) in enumerate(zip(top.index, data)):
            short = combo[:20] + "..." if len(combo) > 20 else combo
            ax.bar(x + i * width, row_data, width, label=short, color=colors[i])

        ax.set_xticks(x + width * len(top) / 2)
        ax.set_xticklabels(available_labels, fontsize=9)
        ax.set_ylabel("Percentile Score (0-1)")
        ax.set_title(f"Investment Scorecard: {title} Combos", fontsize=14, fontweight="bold")
        ax.legend(fontsize=7, loc="upper right")
        ax.set_ylim(0, 1.15)
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "combo_investment_scorecard.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[combo] Saved {path}", flush=True)


# ============================================================================
# BLOCK G: SUBSCRIBER ECONOMICS
# ============================================================================

def analysis_subscriber_economics(scorecard, label):
    """Estimate subscriber revenue impact per combo using retention × users × ARPU."""
    print(f"\n[combo] === BLOCK G: SUBSCRIBER ECONOMICS ({label}) ===", flush=True)

    sc = scorecard.copy()
    # Approximation: unique_users counts all viewers of the combo, retention_rate
    # is measured on users whose *primary* combo matches.  This yields an upper-bound
    # estimate suitable for relative ranking, not absolute subscriber counts.
    sc["retained_subscribers"] = sc["unique_users"] * sc["retention_rate"]
    sc["quarterly_revenue_gbp"] = sc["retained_subscribers"] * UK_ARPU_MONTHLY * 3
    sc["revenue_per_wh"] = sc["quarterly_revenue_gbp"] / sc["total_wh"].clip(lower=1)

    def pct_rank(series):
        if series.dropna().empty:
            return series
        return series.rank(pct=True)

    sc["score_subscriber_value"] = pct_rank(sc["quarterly_revenue_gbp"])

    existing_scores = [c for c in sc.columns if c.startswith("score_") and c != "score_subscriber_value"]
    sc["composite_score_v2"] = sc[existing_scores + ["score_subscriber_value"]].mean(axis=1)
    sc = sc.sort_values("composite_score_v2", ascending=False)

    print(f"[combo] Subscriber economics ({label}):", flush=True)
    for c, row in sc.iterrows():
        print(f"  {c}: retained_subs={row['retained_subscribers']:,.0f}, "
              f"Q3_rev=£{row['quarterly_revenue_gbp']:,.0f}, "
              f"rev/WH=£{row['revenue_per_wh']:.2f}, "
              f"v2_score={row['composite_score_v2']:.2f}", flush=True)

    return sc


def plot_subscriber_revenue(sc_2, sc_3):
    """Bar chart of estimated Q3 revenue impact per combo."""
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))

    for ax, sc, title in zip(axes, [sc_2, sc_3], ["2-Genre Combos", "3-Genre Combos"]):
        s = sc.sort_values("quarterly_revenue_gbp", ascending=True)
        colors = plt.cm.RdYlGn(np.linspace(0.2, 0.9, len(s)))
        bars = ax.barh(s.index, s["quarterly_revenue_gbp"] / 1000, color=colors)
        ax.set_title(f"Est. Q3 Subscriber Revenue: {title}", fontsize=14, fontweight="bold")
        ax.set_xlabel("Estimated Revenue (£ thousands)")
        for bar, rev, rpwh in zip(bars, s["quarterly_revenue_gbp"], s["revenue_per_wh"]):
            ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height() / 2,
                    f"£{rev / 1000:,.0f}k  (£{rpwh:.2f}/WH)", va="center", fontsize=8)
        ax.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "combo_subscriber_revenue.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[combo] Saved {path}", flush=True)


def plot_wh_vs_subscriber_matrix(sc_2, sc_3):
    """2x2 quadrant scatter: watch-hours vs subscriber value."""
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))

    for ax, sc, title in zip(axes, [sc_2, sc_3], ["2-Genre Combos", "3-Genre Combos"]):
        wh = sc["total_wh"] / 1000
        rev = sc["quarterly_revenue_gbp"] / 1000

        wh_med = wh.median()
        rev_med = rev.median()

        colors = []
        for w, r in zip(wh, rev):
            if w >= wh_med and r >= rev_med:
                colors.append("#4CAF50")   # Star
            elif w < wh_med and r >= rev_med:
                colors.append("#2196F3")   # Retention Anchor
            elif w >= wh_med and r < rev_med:
                colors.append("#FF9800")   # Volume Play
            else:
                colors.append("#9E9E9E")   # Deprioritise

        ax.scatter(wh, rev, c=colors, s=200, edgecolors="white", linewidth=1.5, zorder=3)

        for combo, w, r in zip(sc.index, wh, rev):
            short = combo.replace(" + ", "+\n") if len(combo) > 18 else combo
            ax.annotate(short, (w, r), textcoords="offset points",
                        xytext=(8, 6), fontsize=7, ha="left")

        ax.axvline(wh_med, color="gray", linestyle="--", alpha=0.5)
        ax.axhline(rev_med, color="gray", linestyle="--", alpha=0.5)

        pad_x = (wh.max() - wh.min()) * 0.05
        pad_y = (rev.max() - rev.min()) * 0.05
        ax.text(wh.max() - pad_x, rev.max() - pad_y, "STARS", fontsize=11,
                fontweight="bold", color="#4CAF50", ha="right", va="top", alpha=0.7)
        ax.text(wh.min() + pad_x, rev.max() - pad_y, "RETENTION\nANCHORS", fontsize=10,
                fontweight="bold", color="#2196F3", ha="left", va="top", alpha=0.7)
        ax.text(wh.max() - pad_x, rev.min() + pad_y, "VOLUME\nPLAYS", fontsize=10,
                fontweight="bold", color="#FF9800", ha="right", va="bottom", alpha=0.7)
        ax.text(wh.min() + pad_x, rev.min() + pad_y, "DEPRIORITISE", fontsize=10,
                fontweight="bold", color="#9E9E9E", ha="left", va="bottom", alpha=0.7)

        ax.set_title(f"Watch-Hours vs Subscriber Revenue: {title}", fontsize=13, fontweight="bold")
        ax.set_xlabel("Total Watch-Hours (thousands)")
        ax.set_ylabel("Est. Q3 Revenue (£ thousands)")
        ax.grid(alpha=0.3)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "combo_wh_vs_subscriber_matrix.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[combo] Saved {path}", flush=True)


def plot_scorecard_v2(sc_2, sc_3):
    """Updated scorecard including subscriber value dimension."""
    fig, axes = plt.subplots(1, 2, figsize=(20, 8))

    score_cols = ["score_volume", "score_return", "score_retention",
                  "score_durability", "score_accuracy", "score_growth",
                  "score_subscriber_value"]
    dim_labels = ["Volume", "Return\nRate", "Retention", "Durability",
                  "Forecast\nAccuracy", "Growth", "Subscriber\nValue"]

    for ax, sc, title in zip(axes, [sc_2, sc_3], ["2-Genre", "3-Genre"]):
        if sc.empty:
            ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(title, fontsize=14, fontweight="bold")
            continue

        available_cols = [c for c in score_cols if c in sc.columns]
        available_labels = [dim_labels[score_cols.index(c)] for c in available_cols]

        top = sc.head(6)
        data = top[available_cols].fillna(0).values

        x = np.arange(len(available_labels))
        width = 0.8 / len(top)
        colors = plt.cm.Set2(np.linspace(0, 1, len(top)))

        for i, (combo, row_data) in enumerate(zip(top.index, data)):
            short = combo[:20] + "..." if len(combo) > 20 else combo
            ax.bar(x + i * width, row_data, width, label=short, color=colors[i])

        ax.set_xticks(x + width * len(top) / 2)
        ax.set_xticklabels(available_labels, fontsize=8)
        ax.set_ylabel("Percentile Score (0-1)")
        ax.set_title(f"Investment Scorecard (Subscriber-Weighted): {title}", fontsize=13, fontweight="bold")
        ax.legend(fontsize=6, loc="upper right")
        ax.set_ylim(0, 1.15)
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "combo_investment_scorecard.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[combo] Saved {path}", flush=True)


# ============================================================================
# MAIN
# ============================================================================

def run():
    t0 = time.time()
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    df = load_data()

    # ── Extract combos ──
    combo_df_2, combos_2 = build_combo_events(df, 2)
    combo_df_3, combos_3 = build_combo_events(df, 3)

    # ── Block A: Volume ──
    vol_2, monthly_2 = analysis_volume(combo_df_2, combos_2, "2-genre")
    vol_3, monthly_3 = analysis_volume(combo_df_3, combos_3, "3-genre")

    # ── Block B: Return rates ──
    ret_2 = analysis_return_rates(combo_df_2, combos_2, "2-genre")
    ret_3 = analysis_return_rates(combo_df_3, combos_3, "3-genre")

    # ── Block C: Retention ──
    rtn_2 = analysis_retention(combo_df_2, combos_2, "2-genre")
    rtn_3 = analysis_retention(combo_df_3, combos_3, "3-genre")

    # ── Block D: Lifecycle ──
    lc_2 = analysis_lifecycle(combo_df_2, combos_2, "2-genre")
    lc_3 = analysis_lifecycle(combo_df_3, combos_3, "3-genre")

    # ── Block E: Forecasting ──
    val_2, fc_2 = analysis_forecasting(monthly_2, combos_2, "2-genre")
    val_3, fc_3 = analysis_forecasting(monthly_3, combos_3, "3-genre")
    all_forecasts = fc_2 + fc_3
    all_validations = {**val_2, **val_3}

    # ── Block F: Scorecard ──
    sc_2 = build_scorecard(vol_2, ret_2, rtn_2, lc_2, val_2, fc_2, combos_2, "2-genre")
    sc_3 = build_scorecard(vol_3, ret_3, rtn_3, lc_3, val_3, fc_3, combos_3, "3-genre")

    # ── Block G: Subscriber Economics ──
    sc_2 = analysis_subscriber_economics(sc_2, "2-genre")
    sc_3 = analysis_subscriber_economics(sc_3, "3-genre")

    # ── Charts ──
    print("\n[combo] === GENERATING CHARTS ===", flush=True)
    plot_volume_ranking(vol_2, vol_3)
    plot_combo_heatmap(monthly_2, monthly_3)
    plot_retention_decay(rtn_2, rtn_3, lc_2, lc_3, ret_2, ret_3)
    plot_forecast_chart(all_forecasts, all_validations, monthly_2, monthly_3)
    plot_subscriber_revenue(sc_2, sc_3)
    plot_wh_vs_subscriber_matrix(sc_2, sc_3)
    plot_scorecard_v2(sc_2, sc_3)

    # ── Save CSVs ──
    print("\n[combo] === SAVING CSVs ===", flush=True)
    vol_2.to_csv(os.path.join(OUTPUT_DIR, "combo_2genre_volume.csv"))
    vol_3.to_csv(os.path.join(OUTPUT_DIR, "combo_3genre_volume.csv"))

    if not ret_2.empty:
        ret_2.to_csv(os.path.join(OUTPUT_DIR, "combo_2genre_return_rates.csv"))
    if not ret_3.empty:
        ret_3.to_csv(os.path.join(OUTPUT_DIR, "combo_3genre_return_rates.csv"))

    if not rtn_2.empty:
        rtn_2.to_csv(os.path.join(OUTPUT_DIR, "combo_2genre_retention.csv"))
    if not rtn_3.empty:
        rtn_3.to_csv(os.path.join(OUTPUT_DIR, "combo_3genre_retention.csv"))

    lc_rows = [{"combo": k, **v} for k, v in {**lc_2, **lc_3}.items()]
    if lc_rows:
        pd.DataFrame(lc_rows).to_csv(os.path.join(OUTPUT_DIR, "combo_lifecycle.csv"), index=False)

    if all_forecasts:
        pd.DataFrame(all_forecasts).to_csv(os.path.join(OUTPUT_DIR, "combo_forecast.csv"), index=False)

    sc_all = pd.concat([sc_2, sc_3])
    sc_all.to_csv(os.path.join(OUTPUT_DIR, "combo_investment_scorecard.csv"))

    elapsed = time.time() - t0
    print(f"\n[combo] ALL COMPLETE in {elapsed:.1f}s", flush=True)

    return {
        "volume_2": vol_2, "volume_3": vol_3,
        "return_2": ret_2, "return_3": ret_3,
        "retention_2": rtn_2, "retention_3": rtn_3,
        "lifecycle_2": lc_2, "lifecycle_3": lc_3,
        "validation_2": val_2, "validation_3": val_3,
        "forecasts": all_forecasts,
        "scorecard_2": sc_2, "scorecard_3": sc_3,
    }


if __name__ == "__main__":
    run()
