"""
Return-to-Finish Analysis
--------------------------
For users who watched a movie for 20-60 minutes (Medium / partial viewing),
do they return to the same movie later?

This reveals:
  - Content stickiness (does the movie pull users back?)
  - User intent patterns (was the partial view a pause-and-resume or an abandon?)
  - Genre-level completion rates (which genres hold attention?)

Outputs (all under outputs/):
  return_analysis_summary.png
  return_by_genre.png
  return_by_cluster.png
  return_analysis.csv
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

OUTPUT_DIR = "outputs"

MEDIUM_MIN = 20 * 60    # 20 min in seconds
MEDIUM_MAX = 60 * 60    # 60 min in seconds
WATCH_THRESHOLD = 60    # seconds -- same as in data_cleaning


def _load_data():
    df = pd.read_csv(os.path.join(OUTPUT_DIR, "cleaned_data.csv"))
    df["datetime"] = pd.to_datetime(df["datetime"])
    clusters = pd.read_csv(os.path.join(OUTPUT_DIR, "user_clusters.csv"))
    df = df.merge(clusters, on="user_id", how="left")
    df["cluster"] = df["cluster"].fillna(-1).astype(int)
    df["genre_list"] = df["genres"].str.split(", ")
    return df


def analyse_returns(df: pd.DataFrame) -> pd.DataFrame:
    medium = df[(df["duration"] >= MEDIUM_MIN) & (df["duration"] < MEDIUM_MAX)].copy()
    print(f"[return] Medium-duration clicks (20-60 min): {len(medium):,}")

    medium_pairs = medium[["user_id", "movie_id", "datetime", "duration"]].copy()
    medium_pairs = medium_pairs.rename(columns={
        "datetime": "partial_datetime",
        "duration": "partial_duration",
    })

    all_views = df[["user_id", "movie_id", "datetime", "duration"]].copy()

    merged = medium_pairs.merge(all_views, on=["user_id", "movie_id"], how="left")

    later = merged[merged["datetime"] > merged["partial_datetime"]].copy()

    if later.empty:
        print("[return] No return visits found.")
        return pd.DataFrame()

    later["gap_hours"] = (later["datetime"] - later["partial_datetime"]).dt.total_seconds() / 3600
    later["returned_and_watched"] = (later["duration"] >= WATCH_THRESHOLD).astype(int)

    first_return = (
        later.sort_values("datetime")
        .groupby(["user_id", "movie_id", "partial_datetime"])
        .first()
        .reset_index()
    )

    unique_partials = medium_pairs.drop_duplicates(subset=["user_id", "movie_id", "partial_datetime"])
    unique_partials["returned"] = unique_partials.set_index(
        ["user_id", "movie_id", "partial_datetime"]
    ).index.isin(
        first_return.set_index(["user_id", "movie_id", "partial_datetime"]).index
    ).astype(int)

    return_stats = {
        "total_partial_views": len(unique_partials),
        "returned": unique_partials["returned"].sum(),
        "not_returned": (unique_partials["returned"] == 0).sum(),
        "return_rate": unique_partials["returned"].mean(),
    }
    print(f"[return] Total partial viewing events: {return_stats['total_partial_views']:,}")
    print(f"[return] Returned to same movie:       {return_stats['returned']:,} ({return_stats['return_rate']:.1%})")
    print(f"[return] Did not return:               {return_stats['not_returned']:,} ({1 - return_stats['return_rate']:.1%})")

    return unique_partials, first_return, return_stats


def _analyse_by_genre(df: pd.DataFrame, unique_partials: pd.DataFrame):
    partial_with_genres = unique_partials.merge(
        df[["user_id", "movie_id", "genres", "genre_list"]].drop_duplicates(subset=["movie_id"]),
        on="movie_id", how="left"
    )

    exploded = partial_with_genres.explode("genre_list")
    genre_stats = exploded.groupby("genre_list").agg(
        partial_views=("returned", "size"),
        returns=("returned", "sum"),
    )
    genre_stats["return_rate"] = genre_stats["returns"] / genre_stats["partial_views"]
    genre_stats = genre_stats[genre_stats["partial_views"] >= 50].sort_values("return_rate", ascending=False)

    return genre_stats


def _analyse_by_cluster(df: pd.DataFrame, unique_partials: pd.DataFrame):
    partial_with_cluster = unique_partials.merge(
        df[["user_id", "cluster"]].drop_duplicates(subset=["user_id"]),
        on="user_id", how="left"
    )
    partial_with_cluster["cluster"] = partial_with_cluster["cluster"].fillna(-1).astype(int)

    cluster_stats = partial_with_cluster.groupby("cluster").agg(
        partial_views=("returned", "size"),
        returns=("returned", "sum"),
    )
    cluster_stats["return_rate"] = cluster_stats["returns"] / cluster_stats["partial_views"]
    return cluster_stats


def _analyse_return_timing(first_return: pd.DataFrame):
    stats = {
        "mean_gap_hours": first_return["gap_hours"].mean(),
        "median_gap_hours": first_return["gap_hours"].median(),
        "within_1h": (first_return["gap_hours"] <= 1).mean(),
        "within_24h": (first_return["gap_hours"] <= 24).mean(),
        "within_7d": (first_return["gap_hours"] <= 168).mean(),
    }
    return stats


CLUSTER_NAMES = {
    -1: "Casual/Bouncers",
    0: "Prestige Drama",
    1: "Doc & Niche",
    2: "Thriller/Crime",
    3: "Family/Anim",
    4: "Rom-Com/Light",
    5: "Action/Sci-Fi",
}


def _plot_summary(return_stats, timing_stats, genre_stats, cluster_stats):
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(18, 12))

    # 1. Overall return rate (donut)
    ax = axes[0, 0]
    sizes = [return_stats["returned"], return_stats["not_returned"]]
    labels = [f"Returned\n({return_stats['return_rate']:.1%})",
              f"Did not return\n({1-return_stats['return_rate']:.1%})"]
    colors = ["#42A5F5", "#ef5350"]
    ax.pie(sizes, labels=labels, colors=colors, autopct="%1.1f%%",
           startangle=90, pctdistance=0.75,
           wedgeprops={"edgecolor": "white", "linewidth": 2})
    circle = plt.Circle((0, 0), 0.5, fc="white")
    ax.add_artist(circle)
    ax.set_title(f"Do Partial Viewers Return?\n(n={return_stats['total_partial_views']:,} partial views)", fontsize=13)

    # 2. Return timing
    ax = axes[0, 1]
    timing_labels = ["Within 1h", "Within 24h", "Within 7 days"]
    timing_vals = [timing_stats["within_1h"] * 100,
                   timing_stats["within_24h"] * 100,
                   timing_stats["within_7d"] * 100]
    bars = ax.barh(timing_labels, timing_vals, color=["#66BB6A", "#42A5F5", "#7E57C2"],
                   edgecolor="white")
    ax.set_xlabel("% of Returners")
    ax.set_title(f"When Do They Return?\n(median: {timing_stats['median_gap_hours']:.1f}h, mean: {timing_stats['mean_gap_hours']:.1f}h)", fontsize=13)
    ax.set_xlim(0, 105)
    for bar, val in zip(bars, timing_vals):
        ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2,
                f"{val:.1f}%", va="center", fontsize=11, fontweight="bold")
    ax.grid(True, alpha=0.2, axis="x")

    # 3. By genre
    ax = axes[1, 0]
    top_genres = genre_stats.head(15)
    colors_genre = plt.cm.RdYlGn(np.linspace(0.8, 0.2, len(top_genres)))
    bars = ax.barh(top_genres.index, top_genres["return_rate"] * 100, color=colors_genre,
                   edgecolor="white")
    ax.set_xlabel("Return Rate (%)")
    ax.set_title("Return Rate by Genre (top 15, min 50 partials)", fontsize=13)
    ax.invert_yaxis()
    ax.set_xlim(0, max(top_genres["return_rate"] * 100) * 1.25)
    for bar, (_, row) in zip(bars, top_genres.iterrows()):
        ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2,
                f"{row['return_rate']:.1%} (n={int(row['partial_views'])})", va="center", fontsize=9)
    ax.grid(True, alpha=0.2, axis="x")

    # 4. By cluster
    ax = axes[1, 1]
    cluster_labels = [CLUSTER_NAMES.get(c, f"C{c}") for c in cluster_stats.index]
    cluster_colors = ["#ef5350", "#FF9800", "#4CAF50", "#2196F3", "#9C27B0", "#FF5722", "#607D8B"]
    bars = ax.barh(cluster_labels, cluster_stats["return_rate"] * 100,
                   color=cluster_colors[:len(cluster_stats)], edgecolor="white")
    ax.set_xlabel("Return Rate (%)")
    ax.set_title("Return Rate by User Cluster", fontsize=13)
    ax.invert_yaxis()
    ax.set_xlim(0, max(cluster_stats["return_rate"] * 100) * 1.3)
    for bar, (_, row) in zip(bars, cluster_stats.iterrows()):
        ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2,
                f"{row['return_rate']:.1%} (n={int(row['partial_views'])})", va="center", fontsize=9)
    ax.grid(True, alpha=0.2, axis="x")

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "return_analysis_summary.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[return] Saved summary plot -> {path}")


def run():
    print("[return] Loading data...")
    df = _load_data()

    unique_partials, first_return, return_stats = analyse_returns(df)

    timing_stats = _analyse_return_timing(first_return)
    print(f"\n[return] Return timing:")
    print(f"  Median gap:  {timing_stats['median_gap_hours']:.1f} hours")
    print(f"  Mean gap:    {timing_stats['mean_gap_hours']:.1f} hours")
    print(f"  Within 1h:   {timing_stats['within_1h']:.1%}")
    print(f"  Within 24h:  {timing_stats['within_24h']:.1%}")
    print(f"  Within 7d:   {timing_stats['within_7d']:.1%}")

    genre_stats = _analyse_by_genre(df, unique_partials)
    print(f"\n[return] Return rate by genre (top 10):")
    for genre, row in genre_stats.head(10).iterrows():
        print(f"  {genre:<20} {row['return_rate']:.1%}  (n={int(row['partial_views'])})")

    cluster_stats = _analyse_by_cluster(df, unique_partials)
    print(f"\n[return] Return rate by cluster:")
    for cid, row in cluster_stats.iterrows():
        label = CLUSTER_NAMES.get(cid, f"Cluster {cid}")
        print(f"  {label:<20} {row['return_rate']:.1%}  (n={int(row['partial_views'])})")

    _plot_summary(return_stats, timing_stats, genre_stats, cluster_stats)

    # save CSV
    summary_df = pd.DataFrame([{
        **return_stats,
        **{f"timing_{k}": v for k, v in timing_stats.items()},
    }])
    summary_df.to_csv(os.path.join(OUTPUT_DIR, "return_analysis.csv"), index=False)
    genre_stats.to_csv(os.path.join(OUTPUT_DIR, "return_by_genre.csv"))
    cluster_stats.to_csv(os.path.join(OUTPUT_DIR, "return_by_cluster.csv"))
    print(f"[return] Saved CSVs to {OUTPUT_DIR}/")

    return return_stats, timing_stats, genre_stats, cluster_stats


if __name__ == "__main__":
    run()
