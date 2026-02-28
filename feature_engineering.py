"""
Feature Engineering Module
--------------------------
Builds a per-user feature matrix from the cleaned clickstream data.

Feature groups:
  A. Genre affinity profile    — normalised share of clicks per genre
  B. Engagement metrics        — avg duration, watch ratio, bounce rate, total clicks
  C. Temporal behaviour        — preferred hour bucket, weekend ratio
  D. Content recency           — avg content age, share of "new release" clicks
  E. Viewing session patterns  — completion rate, duration category distribution
  F. Genre diversity           — entropy, unique count, exploration breadth
  G. Viewing frequency         — active days, inter-session gap, visit regularity
  H. Binge & loyalty signals   — multi-movie days, return-to-finish rate
  I. Lifecycle stage           — lifespan, recency of last activity, activity trend
"""

import pandas as pd
import numpy as np

ALL_GENRES = [
    "Drama", "Comedy", "Action", "Thriller", "Adventure",
    "Romance", "Sci-Fi", "Crime", "Fantasy", "Mystery",
    "Documentary", "Family", "Horror", "Biography", "Animation",
    "History", "Music", "War", "Musical", "Sport", "Western",
]

NEW_RELEASE_THRESHOLD_YEARS = 2  # content released within 2 years of click


def _genre_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Normalised genre share per user (each row sums to 1)."""
    exploded = df[["user_id", "genre_list"]].explode("genre_list")
    exploded = exploded[exploded["genre_list"].isin(ALL_GENRES)]

    genre_counts = (
        exploded.groupby(["user_id", "genre_list"])
        .size()
        .unstack(fill_value=0)
    )
    # ensure all genre columns exist
    for g in ALL_GENRES:
        if g not in genre_counts.columns:
            genre_counts[g] = 0
    genre_counts = genre_counts[ALL_GENRES]

    genre_share = genre_counts.div(genre_counts.sum(axis=1), axis=0).fillna(0)
    genre_share.columns = [f"genre_{g.lower().replace('-', '')}" for g in ALL_GENRES]
    return genre_share


def _engagement_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Per-user engagement statistics."""
    agg = df.groupby("user_id").agg(
        total_clicks=("duration", "size"),
        total_watched=("watched", "sum"),
        avg_duration_sec=("duration", "mean"),
        median_duration_sec=("duration", "median"),
        max_duration_sec=("duration", "max"),
        std_duration_sec=("duration", "std"),
    )
    agg["watch_ratio"] = agg["total_watched"] / agg["total_clicks"]
    agg["bounce_rate"] = 1 - agg["watch_ratio"]
    agg["std_duration_sec"] = agg["std_duration_sec"].fillna(0)
    return agg


def _temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Time-of-day and day-of-week preferences."""
    # hour buckets: night (0-5), morning (6-11), afternoon (12-17), evening (18-23)
    def hour_bucket(h):
        if h < 6:
            return "night"
        elif h < 12:
            return "morning"
        elif h < 18:
            return "afternoon"
        else:
            return "evening"

    df_temp = df[["user_id", "click_hour", "is_weekend"]].copy()
    df_temp["hour_bucket"] = df_temp["click_hour"].apply(hour_bucket)

    # hour-bucket share per user
    bucket_counts = (
        df_temp.groupby(["user_id", "hour_bucket"])
        .size()
        .unstack(fill_value=0)
    )
    for b in ["night", "morning", "afternoon", "evening"]:
        if b not in bucket_counts.columns:
            bucket_counts[b] = 0
    bucket_share = bucket_counts[["night", "morning", "afternoon", "evening"]]
    bucket_share = bucket_share.div(bucket_share.sum(axis=1), axis=0).fillna(0)
    bucket_share.columns = [f"time_{b}" for b in ["night", "morning", "afternoon", "evening"]]

    # weekend ratio
    weekend = df_temp.groupby("user_id")["is_weekend"].mean().rename("weekend_ratio")

    # avg click hour (circular mean approximation: use sin/cos)
    hour_rad = df_temp["click_hour"] * 2 * np.pi / 24
    sin_cos = pd.DataFrame({
        "user_id": df_temp["user_id"],
        "sin_h": np.sin(hour_rad),
        "cos_h": np.cos(hour_rad),
    })
    avg_sc = sin_cos.groupby("user_id")[["sin_h", "cos_h"]].mean()
    avg_sc["avg_hour_circular"] = (np.arctan2(avg_sc["sin_h"], avg_sc["cos_h"]) * 24 / (2 * np.pi)) % 24
    avg_hour = avg_sc[["avg_hour_circular"]]

    return bucket_share.join(weekend).join(avg_hour)


def _recency_features(df: pd.DataFrame) -> pd.DataFrame:
    """How much does the user favour new vs. catalogue content?"""
    df_r = df[["user_id", "content_age_years"]].dropna(subset=["content_age_years"])
    if df_r.empty:
        return pd.DataFrame()

    agg = df_r.groupby("user_id")["content_age_years"].agg(
        avg_content_age="mean",
        median_content_age="median",
    )

    # share of clicks on "new releases"
    df_r = df_r.copy()
    df_r["is_new"] = (df_r["content_age_years"] <= NEW_RELEASE_THRESHOLD_YEARS).astype(int)
    new_share = df_r.groupby("user_id")["is_new"].mean().rename("new_release_share")

    return agg.join(new_share)


def _session_pattern_features(df: pd.DataFrame) -> pd.DataFrame:
    """E. Viewing session patterns -- how users consume content."""
    # Duration categories (mirrors duration_analysis.py thresholds)
    bins = [-1, 60, 300, 1800, 3600, 5400, 14400]
    labels = ["bounce", "glimpse", "short", "medium", "full", "extended"]
    df_s = df[["user_id", "duration"]].copy()
    df_s["dur_cat"] = pd.cut(df_s["duration"], bins=bins, labels=labels, right=True)

    # Per-user share in each duration category
    cat_counts = df_s.groupby(["user_id", "dur_cat"], observed=False).size().unstack(fill_value=0)
    cat_share = cat_counts.div(cat_counts.sum(axis=1), axis=0).fillna(0)
    cat_share.columns = [f"dur_share_{c}" for c in labels]

    # Completion consistency: std of duration / mean (coefficient of variation)
    dur_stats = df.groupby("user_id")["duration"].agg(["mean", "std"]).fillna(0)
    dur_stats["completion_cv"] = (dur_stats["std"] / dur_stats["mean"].clip(lower=1))
    completion = dur_stats[["completion_cv"]]

    return cat_share.join(completion)


def _genre_diversity_features(df: pd.DataFrame) -> pd.DataFrame:
    """F. Genre diversity -- breadth of taste."""
    exploded = df[["user_id", "genre_list"]].explode("genre_list")
    exploded = exploded[exploded["genre_list"].isin(ALL_GENRES)]

    genre_unique = exploded.groupby("user_id")["genre_list"].nunique().rename("genre_unique_count")

    genre_counts = exploded.groupby(["user_id", "genre_list"]).size().unstack(fill_value=0)

    # Use numpy for numerical stability (pandas .div can misalign on sparse ints)
    vals = genre_counts.values.astype(float)
    row_sums = vals.sum(axis=1, keepdims=True)
    probs = vals / np.where(row_sums > 0, row_sums, 1)

    ent = -(probs * np.log2(np.clip(probs, 1e-10, None))).sum(axis=1)
    genre_entropy = pd.Series(ent, index=genre_counts.index, name="genre_entropy")

    top_share = probs.max(axis=1)
    top_genre_share = pd.Series(top_share, index=genre_counts.index, name="top_genre_concentration")

    return pd.DataFrame(genre_unique).join(genre_entropy).join(top_genre_share)


def _frequency_features(df: pd.DataFrame) -> pd.DataFrame:
    """G. Viewing frequency -- how regularly does the user visit."""
    df_f = df[["user_id", "datetime"]].copy()
    df_f["datetime"] = pd.to_datetime(df_f["datetime"])
    df_f["click_date"] = df_f["datetime"].dt.date

    # Active days and total unique movies
    user_dates = df_f.groupby("user_id")["click_date"].agg(
        active_days="nunique",
    )

    # Unique movies interacted with
    movie_counts = df.groupby("user_id")["movie_id"].nunique().rename("unique_movies")

    # Inter-session gap (median days between consecutive activity dates)
    def median_gap(dates):
        unique_dates = sorted(set(dates))
        if len(unique_dates) < 2:
            return 0
        gaps = [(unique_dates[i+1] - unique_dates[i]).days
                for i in range(len(unique_dates) - 1)]
        return np.median(gaps)

    gaps = df_f.groupby("user_id")["click_date"].apply(median_gap).rename("median_intersession_days")

    # Clicks per active day (intensity when active)
    total_clicks = df.groupby("user_id").size().rename("_total_clicks")
    freq = user_dates.join(movie_counts).join(gaps).join(total_clicks)
    freq["clicks_per_active_day"] = freq["_total_clicks"] / freq["active_days"].clip(lower=1)
    freq = freq.drop(columns=["_total_clicks"])

    return freq


def _binge_loyalty_features(df: pd.DataFrame) -> pd.DataFrame:
    """H. Binge & loyalty signals."""
    df_b = df[["user_id", "datetime", "movie_id", "duration", "watched"]].copy()
    df_b["datetime"] = pd.to_datetime(df_b["datetime"])
    df_b["click_date"] = df_b["datetime"].dt.date

    # Binge: unique movies watched (duration >= 60s) per day, then max and mean
    watched_events = df_b[df_b["watched"] == 1]
    movies_per_day = watched_events.groupby(["user_id", "click_date"])["movie_id"].nunique()
    binge_stats = movies_per_day.groupby("user_id").agg(
        max_movies_per_day="max",
        avg_movies_per_day="mean",
    )

    # Days with 2+ movies watched = binge days
    binge_days = (movies_per_day >= 2).groupby("user_id").sum().rename("binge_day_count")

    # Return-to-finish: users who watched a movie partially, then returned later
    partial = df_b[(df_b["duration"] >= 60) & (df_b["duration"] < 3600)].copy()
    user_movie_sessions = partial.groupby(["user_id", "movie_id"]).agg(
        session_count=("datetime", "nunique"),
        total_duration=("duration", "sum"),
    ).reset_index()
    multi_session = user_movie_sessions[user_movie_sessions["session_count"] > 1]
    partial_count = partial.groupby("user_id")["movie_id"].nunique().rename("_partial_movies")
    return_count = multi_session.groupby("user_id")["movie_id"].nunique().rename("_return_movies")
    return_rate = pd.DataFrame(partial_count).join(return_count, how="left").fillna(0)
    return_rate["return_to_finish_rate"] = (
        return_rate["_return_movies"] / return_rate["_partial_movies"].clip(lower=1)
    )
    return_rate = return_rate[["return_to_finish_rate"]]

    result = binge_stats.join(binge_days, how="outer").join(return_rate, how="outer").fillna(0)
    return result


def _lifecycle_features(df: pd.DataFrame) -> pd.DataFrame:
    """I. Lifecycle stage -- where is this user in their platform journey."""
    df_l = df[["user_id", "datetime", "watched"]].copy()
    df_l["datetime"] = pd.to_datetime(df_l["datetime"])

    user_lifecycle = df_l.groupby("user_id")["datetime"].agg(
        first_seen="min",
        last_seen="max",
    )
    dataset_end = df_l["datetime"].max()

    # Lifespan in days
    user_lifecycle["lifespan_days"] = (
        (user_lifecycle["last_seen"] - user_lifecycle["first_seen"]).dt.total_seconds() / 86400
    )

    # Recency: days since last activity (from dataset end)
    user_lifecycle["recency_days"] = (
        (dataset_end - user_lifecycle["last_seen"]).dt.total_seconds() / 86400
    )

    # Activity trend: compare watch rate in first half vs. second half of lifespan
    midpoint = user_lifecycle["first_seen"] + (user_lifecycle["last_seen"] - user_lifecycle["first_seen"]) / 2
    df_l = df_l.merge(
        midpoint.rename("midpoint").reset_index(), on="user_id"
    )
    df_l["is_second_half"] = (df_l["datetime"] >= df_l["midpoint"]).astype(int)

    half_watches = df_l.groupby(["user_id", "is_second_half"])["watched"].mean().unstack(fill_value=0)
    if 0 in half_watches.columns and 1 in half_watches.columns:
        half_watches["activity_trend"] = half_watches[1] - half_watches[0]
    else:
        half_watches["activity_trend"] = 0
    activity_trend = half_watches[["activity_trend"]]

    result = user_lifecycle[["lifespan_days", "recency_days"]].join(activity_trend)
    return result


def build_user_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Main entry point.
    Returns a DataFrame indexed by user_id with all feature columns.
    """
    print("[features] Building genre profiles (A)...")
    genre = _genre_profile(df)

    print("[features] Building engagement metrics (B)...")
    engagement = _engagement_metrics(df)

    print("[features] Building temporal features (C)...")
    temporal = _temporal_features(df)

    print("[features] Building recency features (D)...")
    recency = _recency_features(df)

    print("[features] Building session pattern features (E)...")
    session = _session_pattern_features(df)

    print("[features] Building genre diversity features (F)...")
    diversity = _genre_diversity_features(df)

    print("[features] Building frequency features (G)...")
    frequency = _frequency_features(df)

    print("[features] Building binge & loyalty features (H)...")
    binge = _binge_loyalty_features(df)

    print("[features] Building lifecycle features (I)...")
    lifecycle = _lifecycle_features(df)

    user_features = genre.join(engagement, how="outer").join(temporal, how="outer")
    if not recency.empty:
        user_features = user_features.join(recency, how="outer")
    for extra in [session, diversity, frequency, binge, lifecycle]:
        user_features = user_features.join(extra, how="outer")

    user_features = user_features.fillna(0)
    print(f"[features] Final user-feature matrix: {user_features.shape}")
    return user_features


if __name__ == "__main__":
    from data_cleaning import run as clean_data
    df = clean_data()
    uf = build_user_features(df)
    print("\nSample features (first 3 users):")
    print(uf.head(3).T.to_string())
