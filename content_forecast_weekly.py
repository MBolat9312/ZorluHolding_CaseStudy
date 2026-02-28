"""
Weekly Granularity Forecast with Cluster Features (Task 1.2 Alternative)
=========================================================================
Rebuilds the content forecast at weekly granularity (~130 data points),
enabling ML regression models (XGBoost, Ridge) that incorporate cluster-
derived features alongside a weekly Prophet baseline.

Usage:
    python content_forecast_weekly.py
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
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from prophet import Prophet

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(line_buffering=True)

OUTPUT_DIR = "outputs"
WATCH_THRESHOLD = 60
TRAIN_CUTOFF = "2018-12-30"   # last Sunday of 2018
FORECAST_WEEKS = 13           # Q3 2019

TOP_GENRES = [
    "Drama", "Comedy", "Action", "Thriller", "Adventure",
    "Sci-Fi", "Romance", "Crime", "Fantasy", "Mystery",
]

CLUSTER_IDS = [-1, 0, 1, 2, 3, 4, 5]

# Genre decay constants from lifecycle analysis (Section 10.A)
GENRE_DECAY_LAMBDA = {}
_lc_path = os.path.join(OUTPUT_DIR, "content_lifecycle_halflife.csv")
if os.path.isfile(_lc_path):
    _lc = pd.read_csv(_lc_path)
    GENRE_DECAY_LAMBDA = dict(zip(_lc["genre"], _lc["lambda"]))

# Genre YoY growth rates from growth analysis
GENRE_GROWTH_RATE = {}
_gg_path = os.path.join(OUTPUT_DIR, "genre_growth_analysis.csv")
if os.path.isfile(_gg_path):
    _gg = pd.read_csv(_gg_path)
    GENRE_GROWTH_RATE = dict(zip(_gg["genre"], _gg["yoy_growth_pct"]))


# ============================================================================
# SENTIMENT FEATURE BUILDER
# ============================================================================

def build_weekly_sentiment_features(watched_df):
    """Build weekly sentiment ratio per genre from the sentiment CSV.

    For each week, computes the fraction of (user, movie) interactions
    that were LIKED out of all interactions that week.  This is a leading
    indicator -- if engagement quality drops, watch-hours may follow.
    """
    sent_path = os.path.join(OUTPUT_DIR, "user_movie_sentiment.csv")
    if not os.path.isfile(sent_path):
        print("[weekly] No sentiment data found, skipping sentiment features", flush=True)
        return None

    sent = pd.read_csv(sent_path, usecols=["user_id", "movie_id", "sentiment_label", "genres"])

    raw = pd.read_csv(
        os.path.join(OUTPUT_DIR, "cleaned_data.csv"),
        usecols=["user_id", "movie_id", "datetime"],
    )
    raw["datetime"] = pd.to_datetime(raw["datetime"])
    first_click = raw.groupby(["user_id", "movie_id"])["datetime"].min().reset_index()
    first_click.columns = ["user_id", "movie_id", "first_dt"]

    merged = sent.merge(first_click, on=["user_id", "movie_id"], how="inner")
    merged["week"] = merged["first_dt"].dt.to_period("W")
    merged["is_liked"] = (merged["sentiment_label"] == "LIKED").astype(int)

    overall_sent = merged.groupby("week").agg(
        liked_ratio=("is_liked", "mean"),
        n_interactions=("is_liked", "count"),
    )

    genre_sent = {}
    merged["genre_list"] = merged["genres"].str.split(", ")
    exploded = merged.explode("genre_list")
    for g in TOP_GENRES:
        g_data = exploded[exploded["genre_list"] == g]
        if len(g_data) > 0:
            gs = g_data.groupby("week").agg(liked_ratio=("is_liked", "mean"))
            genre_sent[g] = gs["liked_ratio"]

    print(f"[weekly] Sentiment features built: {len(overall_sent)} weeks, "
          f"{len(genre_sent)} genres", flush=True)
    return {"overall": overall_sent, "by_genre": genre_sent}


# ============================================================================
# STEP 1: WEEKLY AGGREGATION + FEATURE ENGINEERING
# ============================================================================

def load_and_aggregate_weekly():
    """Build weekly watch-hours with cluster-derived features."""
    print("[weekly] Loading data...", flush=True)
    df = pd.read_csv(
        os.path.join(OUTPUT_DIR, "cleaned_data.csv"),
        usecols=["datetime", "duration", "genres", "watched", "user_id"],
    )
    df["datetime"] = pd.to_datetime(df["datetime"])
    cl = pd.read_csv(os.path.join(OUTPUT_DIR, "user_clusters.csv"))
    df = df.merge(cl, on="user_id", how="left")
    df["cluster"] = df["cluster"].fillna(-1).astype(int)

    watched = df[df["watched"] == 1].copy()
    watched["watch_hours"] = watched["duration"] / 3600
    watched["week"] = watched["datetime"].dt.to_period("W")

    # --- Overall weekly watch-hours ---
    overall = watched.groupby("week")["watch_hours"].sum()
    overall = overall.sort_index()
    overall.name = "watch_hours"

    # --- Per-genre weekly ---
    watched["genre_list"] = watched["genres"].str.split(", ")
    exploded = watched.explode("genre_list")
    genre_weekly = (
        exploded[exploded["genre_list"].isin(TOP_GENRES)]
        .groupby(["week", "genre_list"])["watch_hours"]
        .sum()
        .unstack(fill_value=0)
        .sort_index()
    )

    # --- Cluster features per week ---
    cluster_features = _build_cluster_features(watched)

    print(f"[weekly] Aggregated {len(overall)} weeks, {len(TOP_GENRES)} genres", flush=True)
    print(f"[weekly] Cluster features: {cluster_features.shape[1]} columns", flush=True)
    return overall, genre_weekly, cluster_features, watched


def _build_cluster_features(watched):
    """Per-week cluster-derived features."""
    watched_copy = watched.copy()
    watched_copy["week"] = watched_copy["datetime"].dt.to_period("W")

    rows = []
    for week, grp in watched_copy.groupby("week"):
        row = {"week": week}

        # active user counts per cluster
        total_active = grp["user_id"].nunique()
        engaged_mask = grp["cluster"] >= 0
        row["active_users_total"] = total_active
        row["active_users_engaged"] = grp[engaged_mask]["user_id"].nunique()
        row["active_users_casual"] = grp[~engaged_mask]["user_id"].nunique()
        row["engaged_share"] = row["active_users_engaged"] / max(total_active, 1)

        for cid in CLUSTER_IDS:
            cmask = grp["cluster"] == cid
            row[f"active_c{cid}"] = grp[cmask]["user_id"].nunique()

        # MITIGATION 3: Removed circular features (wh_per_engaged_user,
        # wh_per_casual_user, engagement_depth_ratio) that leaked the target
        # variable into the feature set. Only non-circular composition features
        # (active user counts, engaged_share) are retained.

        rows.append(row)

    cf = pd.DataFrame(rows).set_index("week").sort_index()
    return cf


def build_ml_features(target_series, cluster_features, series_name="Overall",
                      sentiment_data=None, use_enriched=True):
    """
    Build feature matrix for ML models by combining time-series features
    with cluster-derived features and (optionally) enriched signals.
    Returns (X, y, feature_names) aligned by week index.
    """
    idx = target_series.index
    ts_idx = idx.to_timestamp()

    feat = pd.DataFrame(index=idx)
    feat["y"] = target_series.values

    # --- Time features ---
    feat["week_of_year"] = ts_idx.isocalendar().week.values.astype(int)
    feat["month"] = ts_idx.month
    feat["sin_week"] = np.sin(2 * np.pi * feat["week_of_year"] / 52)
    feat["cos_week"] = np.cos(2 * np.pi * feat["week_of_year"] / 52)
    feat["sin_month"] = np.sin(2 * np.pi * feat["month"] / 12)
    feat["cos_month"] = np.cos(2 * np.pi * feat["month"] / 12)

    # trend
    feat["trend"] = np.arange(len(feat))

    # --- Lag features ---
    for lag in [1, 2, 4, 13]:
        feat[f"lag_{lag}"] = feat["y"].shift(lag)

    # t-52 may not exist for all rows
    if len(feat) > 52:
        feat["lag_52"] = feat["y"].shift(52)

    # --- Rolling means ---
    feat["roll_4w"] = feat["y"].shift(1).rolling(4, min_periods=2).mean()
    feat["roll_13w"] = feat["y"].shift(1).rolling(13, min_periods=4).mean()

    # --- Cluster features ---
    cf_aligned = cluster_features.reindex(idx).shift(1).ffill().fillna(0)
    for col in cf_aligned.columns:
        feat[f"cl_{col}"] = cf_aligned[col].values

    # --- Enriched features (Task 1.1 signals) ---
    if use_enriched:
        genre = series_name if series_name != "Overall" else None

        # Feature E1: Genre decay lambda (static per genre, constant column)
        if genre and genre in GENRE_DECAY_LAMBDA:
            feat["decay_lambda"] = GENRE_DECAY_LAMBDA[genre]
        elif not genre and GENRE_DECAY_LAMBDA:
            feat["decay_lambda"] = np.mean(list(GENRE_DECAY_LAMBDA.values()))

        # Feature E2: Genre YoY growth rate (static per genre)
        if genre and genre in GENRE_GROWTH_RATE:
            feat["yoy_growth"] = GENRE_GROWTH_RATE[genre] / 100.0
        elif not genre and GENRE_GROWTH_RATE:
            feat["yoy_growth"] = np.mean(list(GENRE_GROWTH_RATE.values())) / 100.0

        # Feature E3: Weekly sentiment ratio (time-varying, lagged by 1 week)
        if sentiment_data is not None:
            if genre and genre in sentiment_data.get("by_genre", {}):
                sent_series = sentiment_data["by_genre"][genre]
                sent_aligned = sent_series.reindex(idx).ffill().fillna(0.25)
                feat["sent_liked_ratio"] = sent_aligned.shift(1).values
                feat["sent_liked_roll4"] = sent_aligned.shift(1).rolling(4, min_periods=1).mean().values
            elif not genre and "overall" in sentiment_data:
                sent_overall = sentiment_data["overall"]["liked_ratio"]
                sent_aligned = sent_overall.reindex(idx).ffill().fillna(0.25)
                feat["sent_liked_ratio"] = sent_aligned.shift(1).values
                feat["sent_liked_roll4"] = sent_aligned.shift(1).rolling(4, min_periods=1).mean().values

    # drop rows with NaN from lags
    feat = feat.dropna()

    y = feat["y"]
    X = feat.drop(columns=["y"])
    return X, y, list(X.columns)


# ============================================================================
# STEP 2: MODELS
# ============================================================================

def fit_predict_xgboost(X_train, y_train, X_test):
    """Fit XGBoost and predict."""
    model = XGBRegressor(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=1.0,
        random_state=42,
        verbosity=0,
    )
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    return pred, model


def fit_predict_ridge(X_train, y_train, X_test):
    """Fit Ridge regression with scaling."""
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_train)
    X_te_s = scaler.transform(X_test)
    model = Ridge(alpha=10.0)
    model.fit(X_tr_s, y_train)
    pred = model.predict(X_te_s)
    coefs = pd.Series(model.coef_, index=X_train.columns)
    return pred, model, scaler, coefs


def fit_predict_prophet_weekly(train_series, n_forecast):
    """Fit Prophet on weekly data and forecast."""
    ts = train_series.copy()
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

    future = m.make_future_dataframe(periods=n_forecast, freq="W-MON")
    fc = m.predict(future)
    fc_tail = fc.tail(n_forecast)
    return fc_tail["yhat"].values, fc_tail["yhat_lower"].values, fc_tail["yhat_upper"].values, m


# ============================================================================
# STEP 3: WALK-FORWARD VALIDATION
# ============================================================================

def compute_metrics(actual, pred):
    """MAE, MAPE, RMSE."""
    actual = np.array(actual)
    pred = np.array(pred)
    mae = np.mean(np.abs(actual - pred))
    mape = np.mean(np.abs((actual - pred) / np.clip(actual, 1, None))) * 100
    rmse = np.sqrt(np.mean((actual - pred) ** 2))
    return {"mae": mae, "mape": mape, "rmse": rmse}


def aggregate_weekly_to_monthly(weekly_values, weekly_index):
    """Sum weekly values into monthly totals."""
    s = pd.Series(weekly_values, index=weekly_index.to_timestamp())
    return s.resample("MS").sum()


def validate_series(series_name, target_series, cluster_features, cutoff=TRAIN_CUTOFF,
                    sentiment_data=None, use_enriched=True):
    """Validate all weekly models on one series. Returns results dict."""
    cutoff_period = pd.Period(cutoff, freq="W")
    train_raw = target_series[target_series.index <= cutoff_period]
    test_raw = target_series[target_series.index > cutoff_period]

    if len(test_raw) == 0 or len(train_raw) < 20:
        return None

    results = {}

    # --- ML models (XGBoost, Ridge) ---
    X_full, y_full, feat_names = build_ml_features(
        target_series, cluster_features, series_name=series_name,
        sentiment_data=sentiment_data, use_enriched=use_enriched)
    train_mask = X_full.index <= cutoff_period
    test_mask = X_full.index > cutoff_period

    X_train = X_full[train_mask]
    y_train = y_full[train_mask]
    X_test = X_full[test_mask]
    y_test = y_full[test_mask]

    if len(X_train) < 10 or len(X_test) == 0:
        return None

    actual_weekly = y_test.values

    # XGBoost
    xgb_pred, xgb_model = fit_predict_xgboost(X_train, y_train, X_test)
    results["XGBoost"] = compute_metrics(actual_weekly, xgb_pred)
    results["XGBoost"]["pred"] = xgb_pred
    results["XGBoost"]["model"] = xgb_model

    # Ridge
    ridge_pred, ridge_model, ridge_scaler, ridge_coefs = fit_predict_ridge(X_train, y_train, X_test)
    results["Ridge"] = compute_metrics(actual_weekly, ridge_pred)
    results["Ridge"]["pred"] = ridge_pred
    results["Ridge"]["coefs"] = ridge_coefs

    # --- Prophet weekly ---
    prophet_pred, _, _, _ = fit_predict_prophet_weekly(train_raw, len(test_raw))
    # align prophet predictions with the test period
    prophet_pred_aligned = prophet_pred[:len(test_raw)]
    actual_prophet = test_raw.values[:len(prophet_pred_aligned)]
    results["Prophet_W"] = compute_metrics(actual_prophet, prophet_pred_aligned)
    results["Prophet_W"]["pred"] = prophet_pred_aligned

    # --- Monthly aggregated MAPE (for comparison with monthly models) ---
    test_idx = y_test.index
    actual_monthly = aggregate_weekly_to_monthly(actual_weekly, test_idx)

    for model_name in ["XGBoost", "Ridge"]:
        pred_monthly = aggregate_weekly_to_monthly(results[model_name]["pred"], test_idx)
        common_months = actual_monthly.index.intersection(pred_monthly.index)
        if len(common_months) > 0:
            a = actual_monthly[common_months].values
            p = pred_monthly[common_months].values
            results[model_name]["monthly_mape"] = np.mean(np.abs((a - p) / np.clip(a, 1, None))) * 100
            results[model_name]["monthly_mae"] = np.mean(np.abs(a - p))

    # Prophet monthly
    test_raw_idx = test_raw.index
    actual_monthly_p = aggregate_weekly_to_monthly(actual_prophet, test_raw_idx[:len(actual_prophet)])
    pred_monthly_p = aggregate_weekly_to_monthly(prophet_pred_aligned, test_raw_idx[:len(prophet_pred_aligned)])
    common_p = actual_monthly_p.index.intersection(pred_monthly_p.index)
    if len(common_p) > 0:
        a = actual_monthly_p[common_p].values
        p = pred_monthly_p[common_p].values
        results["Prophet_W"]["monthly_mape"] = np.mean(np.abs((a - p) / np.clip(a, 1, None))) * 100
        results["Prophet_W"]["monthly_mae"] = np.mean(np.abs(a - p))

    # mark best
    best = min(results, key=lambda m: results[m]["mape"])
    for m in results:
        results[m]["is_best"] = (m == best)

    return {
        "models": results,
        "actual_weekly": actual_weekly,
        "test_index": test_idx,
        "train_raw": train_raw,
        "test_raw": test_raw,
        "feat_names": feat_names,
    }


# ============================================================================
# STEP 4: FORECAST Q3 2019
# ============================================================================

def forecast_weekly_q3(target_series, cluster_features, best_model_name, val_result,
                       series_name="Overall", sentiment_data=None, use_enriched=True):
    """
    Train best model on full data, forecast 13 weeks, aggregate to monthly.
    For ML models, we need to generate features for future weeks by
    using last known values + extrapolated cluster features.
    """
    if best_model_name == "Prophet_W":
        pred, lower, upper, _ = fit_predict_prophet_weekly(target_series, FORECAST_WEEKS)
        last_ts = target_series.index[-1].to_timestamp()
        fc_dates = pd.date_range(start=last_ts + pd.Timedelta(days=7), periods=FORECAST_WEEKS, freq="W-MON")
        fc_series = pd.Series(pred, index=fc_dates)
        fc_monthly = fc_series.resample("MS").sum()
        lower_series = pd.Series(lower, index=fc_dates).resample("MS").sum()
        upper_series = pd.Series(upper, index=fc_dates).resample("MS").sum()
        return fc_monthly, lower_series, upper_series

    # ML models: build features iteratively for future weeks
    X_full, y_full, feat_names = build_ml_features(
        target_series, cluster_features, series_name=series_name,
        sentiment_data=sentiment_data, use_enriched=use_enriched)

    if best_model_name == "XGBoost":
        _, model = fit_predict_xgboost(X_full, y_full, X_full.iloc[:1])
    else:
        scaler = StandardScaler()
        X_s = scaler.fit_transform(X_full)
        model = Ridge(alpha=10.0)
        model.fit(X_s, y_full)

    # iteratively forecast: predict one week, append, repeat
    extended_y = list(y_full.values)
    extended_idx = list(y_full.index)

    # use last known cluster features as proxy for future weeks
    last_cf = cluster_features.iloc[-4:].mean()

    for step in range(FORECAST_WEEKS):
        last_period = extended_idx[-1]
        next_period = last_period + 1

        next_ts = next_period.to_timestamp()
        woy = next_ts.isocalendar()[1]
        mon = next_ts.month

        feat_row = {
            "week_of_year": woy,
            "month": mon,
            "sin_week": np.sin(2 * np.pi * woy / 52),
            "cos_week": np.cos(2 * np.pi * woy / 52),
            "sin_month": np.sin(2 * np.pi * mon / 12),
            "cos_month": np.cos(2 * np.pi * mon / 12),
            "trend": len(extended_y),
            "lag_1": extended_y[-1],
            "lag_2": extended_y[-2],
            "lag_4": extended_y[-4],
            "lag_13": extended_y[-13] if len(extended_y) >= 13 else extended_y[-1],
        }
        if "lag_52" in feat_names:
            feat_row["lag_52"] = extended_y[-52] if len(extended_y) >= 52 else extended_y[-1]
        feat_row["roll_4w"] = np.mean(extended_y[-4:])
        feat_row["roll_13w"] = np.mean(extended_y[-13:])

        for col in cluster_features.columns:
            feat_row[f"cl_{col}"] = last_cf.get(col, 0)

        # Enriched features: static values carried forward into future
        if use_enriched:
            genre = series_name if series_name != "Overall" else None
            if "decay_lambda" in feat_names:
                if genre and genre in GENRE_DECAY_LAMBDA:
                    feat_row["decay_lambda"] = GENRE_DECAY_LAMBDA[genre]
                elif GENRE_DECAY_LAMBDA:
                    feat_row["decay_lambda"] = np.mean(list(GENRE_DECAY_LAMBDA.values()))
            if "yoy_growth" in feat_names:
                if genre and genre in GENRE_GROWTH_RATE:
                    feat_row["yoy_growth"] = GENRE_GROWTH_RATE[genre] / 100.0
                elif GENRE_GROWTH_RATE:
                    feat_row["yoy_growth"] = np.mean(list(GENRE_GROWTH_RATE.values())) / 100.0
            if "sent_liked_ratio" in feat_names:
                last_sent = X_full["sent_liked_ratio"].iloc[-1] if "sent_liked_ratio" in X_full.columns else 0.25
                feat_row["sent_liked_ratio"] = last_sent
            if "sent_liked_roll4" in feat_names:
                last_roll = X_full["sent_liked_roll4"].iloc[-1] if "sent_liked_roll4" in X_full.columns else 0.25
                feat_row["sent_liked_roll4"] = last_roll

        X_next = pd.DataFrame([feat_row])[feat_names]

        if best_model_name == "XGBoost":
            pred = model.predict(X_next)[0]
        else:
            pred = model.predict(scaler.transform(X_next))[0]

        pred = max(pred, 0)
        extended_y.append(pred)
        extended_idx.append(next_period)

    forecast_values = extended_y[-FORECAST_WEEKS:]
    forecast_idx = extended_idx[-FORECAST_WEEKS:]

    fc_dates = pd.PeriodIndex(forecast_idx).to_timestamp()
    fc_series = pd.Series(forecast_values, index=fc_dates)
    fc_monthly = fc_series.resample("MS").sum()

    # MITIGATION 4: Conformal prediction CIs using held-out residuals
    # Split training data into calibration set for honest residual estimation
    cal_size = min(26, len(X_full) // 4)
    X_cal = X_full.iloc[-cal_size:]
    y_cal = y_full.iloc[-cal_size:]
    X_proper = X_full.iloc[:-cal_size]
    y_proper = y_full.iloc[:-cal_size]

    if best_model_name == "XGBoost":
        _, cal_model = fit_predict_xgboost(X_proper, y_proper, X_cal)
        cal_pred = cal_model.predict(X_cal)
    else:
        cal_scaler = StandardScaler()
        X_p_s = cal_scaler.fit_transform(X_proper)
        cal_model = Ridge(alpha=10.0)
        cal_model.fit(X_p_s, y_proper)
        cal_pred = cal_model.predict(cal_scaler.transform(X_cal))

    cal_residuals = np.abs(y_cal.values - cal_pred)
    # 80% CI -> take the 90th percentile of absolute residuals (symmetric)
    q_80 = np.quantile(cal_residuals, 0.90)

    n_weeks_per_month = fc_monthly.index.map(
        lambda d: len([x for x in fc_dates if x.month == d.month]))
    lower_monthly = fc_monthly - q_80 * np.sqrt(n_weeks_per_month)
    upper_monthly = fc_monthly + q_80 * np.sqrt(n_weeks_per_month)

    return fc_monthly, lower_monthly, upper_monthly


# ============================================================================
# VISUALISATION
# ============================================================================

def plot_weekly_validation(series_name, val_result, filename):
    """Plot weekly actual vs predictions for all models."""
    actual = val_result["actual_weekly"]
    test_idx = val_result["test_index"].to_timestamp()
    train = val_result["train_raw"]
    train_idx = train.index.to_timestamp()

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(train_idx, train.values, color="#2196F3", linewidth=1, alpha=0.5, label="Train")
    ax.plot(test_idx, actual, marker="o", color="#2196F3", linewidth=2, markersize=3, label="Actual (test)")

    colors = {"XGBoost": "#4CAF50", "Ridge": "#FF9800", "Prophet_W": "#9C27B0"}
    for model_name, info in val_result["models"].items():
        pred = info["pred"]
        idx = test_idx[:len(pred)]
        star = " *" if info.get("is_best") else ""
        ax.plot(idx, pred, linewidth=1.5, linestyle="--", color=colors.get(model_name, "gray"),
                label=f"{model_name} (MAPE={info['mape']:.1f}%){star}", markersize=2, marker="s")

    ax.set_title(f"{series_name}: Weekly Validation (Jan-Jun 2019)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Week")
    ax.set_ylabel("Watch-Hours")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[weekly] Saved {filename}", flush=True)


def plot_feature_importance(val_result, filename):
    """Plot XGBoost feature importance and Ridge top coefficients."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    # XGBoost feature importance
    xgb_model = val_result["models"]["XGBoost"]["model"]
    feat_names = val_result["feat_names"]
    importances = xgb_model.feature_importances_
    sorted_idx = np.argsort(importances)[-15:]
    axes[0].barh([feat_names[i] for i in sorted_idx], importances[sorted_idx], color="#4CAF50")
    axes[0].set_title("XGBoost: Top 15 Features", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Importance")

    # Ridge coefficients
    ridge_coefs = val_result["models"]["Ridge"]["coefs"]
    top_pos = ridge_coefs.nlargest(8)
    top_neg = ridge_coefs.nsmallest(7)
    top_all = pd.concat([top_neg, top_pos])
    colors = ["#F44336" if v < 0 else "#4CAF50" for v in top_all.values]
    axes[1].barh(top_all.index, top_all.values, color=colors)
    axes[1].set_title("Ridge: Top 15 Coefficients", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Coefficient (standardised)")

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[weekly] Saved {filename}", flush=True)


# ============================================================================
# MAIN
# ============================================================================

def _run_validation(series_map, cluster_features, monthly_val,
                    sentiment_data=None, use_enriched=True, label=""):
    """Run walk-forward validation for all series. Returns (all_val, all_val_rows)."""
    all_val = {}
    all_val_rows = []

    for series_name, series in series_map.items():
        print(f"[weekly{label}] Validating: {series_name}", flush=True)
        val = validate_series(series_name, series, cluster_features,
                              sentiment_data=sentiment_data, use_enriched=use_enriched)
        if val is None:
            print("  Skipped", flush=True)
            continue
        all_val[series_name] = val

        for m, info in val["models"].items():
            star = " *BEST*" if info.get("is_best") else ""
            monthly_note = ""
            if "monthly_mape" in info:
                monthly_note = f"  (monthly MAPE={info['monthly_mape']:.1f}%)"
            print(f"  {m}: weekly MAPE={info['mape']:.1f}%  MAE={info['mae']:,.0f}{monthly_note}{star}", flush=True)

        best_monthly = monthly_val[(monthly_val["series"] == series_name) & (monthly_val["best"] == True)]
        if not best_monthly.empty:
            bm = best_monthly.iloc[0]
            print(f"  Monthly baseline ({bm['model']}): MAPE={bm['MAPE']:.1f}%", flush=True)

        for m, info in val["models"].items():
            all_val_rows.append({
                "series": series_name, "model": m,
                "weekly_MAE": round(info["mae"], 1),
                "weekly_MAPE": round(info["mape"], 2),
                "weekly_RMSE": round(info["rmse"], 1),
                "monthly_MAPE": round(info.get("monthly_mape", 0), 2),
                "monthly_MAE": round(info.get("monthly_mae", 0), 1),
                "best": info.get("is_best", False),
                "enriched": use_enriched,
            })

    return all_val, all_val_rows


def run():
    t0 = time.time()
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Step 1: Aggregate
    overall, genre_weekly, cluster_features, watched_df = load_and_aggregate_weekly()

    # Build sentiment features
    print("\n[weekly] Building sentiment features...", flush=True)
    sentiment_data = build_weekly_sentiment_features(watched_df)

    # load monthly baselines
    monthly_val = pd.read_csv(os.path.join(OUTPUT_DIR, "forecast_validation.csv"))

    series_map = {"Overall": overall}
    for g in TOP_GENRES:
        if g in genre_weekly.columns:
            series_map[g] = genre_weekly[g]

    # === RUN A: BASELINE (no enrichment) ===
    print("\n" + "=" * 60, flush=True)
    print("[weekly] === RUN A: BASELINE (no enrichment) ===", flush=True)
    print("=" * 60, flush=True)
    base_val, base_rows = _run_validation(
        series_map, cluster_features, monthly_val,
        sentiment_data=None, use_enriched=False, label=" BASE")

    # === RUN B: ENRICHED (decay + growth + sentiment) ===
    print("\n" + "=" * 60, flush=True)
    print("[weekly] === RUN B: ENRICHED (decay + growth + sentiment) ===", flush=True)
    print("=" * 60, flush=True)
    enr_val, enr_rows = _run_validation(
        series_map, cluster_features, monthly_val,
        sentiment_data=sentiment_data, use_enriched=True, label=" ENR")

    # === COMPARISON ===
    print("\n" + "=" * 60, flush=True)
    print("[weekly] === A/B COMPARISON: BASELINE vs ENRICHED ===", flush=True)
    print("=" * 60, flush=True)
    print(f"\n  {'Series':<12s} {'Base Best':>12s} {'Base MAPE':>10s} {'Enr Best':>12s} {'Enr MAPE':>10s} {'Delta':>8s} {'Winner':>8s}")
    print("  " + "-" * 72)

    comparison_rows = []
    for series_name in series_map:
        base_best_mape = None
        base_best_model = None
        enr_best_mape = None
        enr_best_model = None

        if series_name in base_val:
            for m, info in base_val[series_name]["models"].items():
                if info.get("is_best"):
                    base_best_model = m
                    base_best_mape = info.get("monthly_mape", info["mape"])
        if series_name in enr_val:
            for m, info in enr_val[series_name]["models"].items():
                if info.get("is_best"):
                    enr_best_model = m
                    enr_best_mape = info.get("monthly_mape", info["mape"])

        if base_best_mape is not None and enr_best_mape is not None:
            delta = enr_best_mape - base_best_mape
            winner = "Enriched" if delta < 0 else ("Baseline" if delta > 0 else "Tie")
            print(f"  {series_name:<12s} {base_best_model:>12s} {base_best_mape:>9.1f}% "
                  f"{enr_best_model:>12s} {enr_best_mape:>9.1f}% {delta:>+7.1f}pp {winner:>8s}")
            comparison_rows.append({
                "series": series_name,
                "baseline_model": base_best_model, "baseline_mape": round(base_best_mape, 2),
                "enriched_model": enr_best_model, "enriched_mape": round(enr_best_mape, 2),
                "delta_pp": round(delta, 2), "winner": winner,
            })

    comp_df = pd.DataFrame(comparison_rows)
    comp_df.to_csv(os.path.join(OUTPUT_DIR, "weekly_forecast_enrichment_comparison.csv"), index=False)

    # Count wins
    if len(comparison_rows) > 0:
        enr_wins = sum(1 for r in comparison_rows if r["winner"] == "Enriched")
        base_wins = sum(1 for r in comparison_rows if r["winner"] == "Baseline")
        ties = sum(1 for r in comparison_rows if r["winner"] == "Tie")
        avg_delta = np.mean([r["delta_pp"] for r in comparison_rows])
        print(f"\n  Summary: Enriched wins {enr_wins}, Baseline wins {base_wins}, Ties {ties}")
        print(f"  Average delta: {avg_delta:+.2f}pp MAPE")

    # Save combined validation
    all_rows = base_rows + enr_rows
    val_df = pd.DataFrame(all_rows)
    val_df.to_csv(os.path.join(OUTPUT_DIR, "weekly_forecast_validation.csv"), index=False)

    # Use enriched results for final forecast and outputs
    final_val = enr_val
    if "Overall" in final_val:
        plot_feature_importance(final_val["Overall"], "weekly_forecast_feature_importance.png")

    for series_name, val in final_val.items():
        plot_weekly_validation(series_name, val,
                              f"weekly_forecast_val_{series_name.lower().replace('-', '')}.png")

    # Step 4: Forecast Q3 2019 (using enriched)
    print("\n[weekly] === Q3 2019 FORECAST (Enriched) ===", flush=True)
    forecast_rows = []

    for series_name, val in final_val.items():
        best_model = [m for m, info in val["models"].items() if info.get("is_best")][0]
        series = series_map[series_name]

        fc_monthly, lower_monthly, upper_monthly = forecast_weekly_q3(
            series, cluster_features, best_model, val,
            series_name=series_name, sentiment_data=sentiment_data, use_enriched=True
        )

        print(f"[weekly] {series_name} ({best_model}):", flush=True)
        for date, value in fc_monthly.items():
            month_str = date.strftime("%Y-%m")
            lo = lower_monthly.get(date, value * 0.85)
            up = upper_monthly.get(date, value * 1.15)
            print(f"  {month_str}: {value:,.0f}  [{lo:,.0f} - {up:,.0f}]", flush=True)
            forecast_rows.append({
                "series": series_name, "month": month_str, "model": best_model,
                "forecast": round(value, 1),
                "lower_80": round(lo, 1),
                "upper_80": round(up, 1),
            })

    fc_df = pd.DataFrame(forecast_rows)
    fc_df.to_csv(os.path.join(OUTPUT_DIR, "weekly_forecast_q3.csv"), index=False)
    print(f"\n[weekly] Saved weekly_forecast_q3.csv ({len(forecast_rows)} rows)", flush=True)

    elapsed = time.time() - t0
    print(f"\n[weekly] COMPLETE in {elapsed:.1f}s", flush=True)
    return final_val, fc_df, comp_df


if __name__ == "__main__":
    run()
