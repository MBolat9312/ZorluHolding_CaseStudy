"""
Duration Analysis & Viewing Habit Categorisation
-------------------------------------------------
Produces:
  - Duration distribution histograms (overall + per cluster)
  - A categorical 'viewing_habit' label for every click event
  - Summary statistics per category

Outputs (all under outputs/):
  duration_histogram_overall.png
  duration_histogram_by_cluster.png
  duration_category_distribution.png
  duration_categories.csv
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

OUTPUT_DIR = "outputs"

DURATION_BINS = [0, 0.1, 60, 1200, 3600, 7200, 14400]
DURATION_LABELS = [
    "Bounce (0s)",
    "Glimpse (1-60s)",
    "Short (1-20min)",
    "Medium (20-60min)",
    "Full (1-2h)",
    "Extended (2-4h)",
]

CLUSTER_NAMES = {
    -1: "Casual / Bouncers",
    0: "Prestige Drama",
    1: "Documentary & Niche",
    2: "Thriller & Crime",
    3: "Family & Animation",
    4: "Rom-Com & Light",
    5: "Action & Sci-Fi",
}


def categorise_duration(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["viewing_habit"] = pd.cut(
        df["duration"],
        bins=DURATION_BINS,
        labels=DURATION_LABELS,
        include_lowest=True,
        right=True,
    )
    return df


def _plot_overall_histogram(df: pd.DataFrame):
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    positive = df[df["duration"] > 0]["duration"] / 60  # convert to minutes

    fig, axes = plt.subplots(1, 3, figsize=(20, 5))

    # full range (capped at 4h = 240 min)
    axes[0].hist(positive, bins=100, color="#2196F3", edgecolor="white", alpha=0.85)
    axes[0].set_xlabel("Duration (minutes)")
    axes[0].set_ylabel("Count")
    axes[0].set_title("All Positive Durations (0-240 min)")
    axes[0].axvline(x=positive.median(), color="red", linestyle="--", label=f"Median: {positive.median():.0f} min")
    axes[0].axvline(x=positive.mean(), color="orange", linestyle="--", label=f"Mean: {positive.mean():.0f} min")
    axes[0].legend()
    axes[0].grid(True, alpha=0.2)

    # zoomed: 0-30 min (short engagement)
    short = positive[positive <= 30]
    axes[1].hist(short, bins=60, color="#4CAF50", edgecolor="white", alpha=0.85)
    axes[1].set_xlabel("Duration (minutes)")
    axes[1].set_ylabel("Count")
    axes[1].set_title("Short Engagement (0-30 min)")
    axes[1].grid(True, alpha=0.2)

    # zoomed: 60-180 min (typical movie range)
    movie_range = positive[(positive >= 60) & (positive <= 180)]
    axes[2].hist(movie_range, bins=60, color="#FF9800", edgecolor="white", alpha=0.85)
    axes[2].set_xlabel("Duration (minutes)")
    axes[2].set_ylabel("Count")
    axes[2].set_title("Movie-Length Sessions (60-180 min)")
    axes[2].axvline(x=90, color="red", linestyle=":", alpha=0.7, label="90 min")
    axes[2].axvline(x=120, color="red", linestyle=":", alpha=0.7, label="120 min")
    axes[2].legend()
    axes[2].grid(True, alpha=0.2)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "duration_histogram_overall.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[duration] Saved overall histogram -> {path}")


def _plot_category_distribution(df: pd.DataFrame):
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    cat_counts = df["viewing_habit"].value_counts().reindex(DURATION_LABELS)
    cat_pct = cat_counts / len(df) * 100

    colors = ["#ef5350", "#FFB74D", "#FFF176", "#81C784", "#42A5F5", "#7E57C2"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    bars = ax1.barh(cat_counts.index, cat_counts.values, color=colors, edgecolor="white")
    ax1.set_xlabel("Number of Click Events")
    ax1.set_title("Viewing Habit Categories (Count)")
    ax1.invert_yaxis()
    for bar, pct in zip(bars, cat_pct.values):
        ax1.text(bar.get_width() + 1000, bar.get_y() + bar.get_height() / 2,
                 f"{pct:.1f}%", va="center", fontsize=10, fontweight="bold")
    ax1.grid(True, alpha=0.2, axis="x")

    ax2.pie(cat_counts.values, labels=cat_counts.index, colors=colors,
            autopct="%1.1f%%", startangle=140, pctdistance=0.8,
            wedgeprops={"edgecolor": "white", "linewidth": 1.5})
    ax2.set_title("Viewing Habit Distribution")

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "duration_category_distribution.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[duration] Saved category distribution -> {path}")


def _plot_by_cluster(df: pd.DataFrame):
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    clusters = sorted(df["cluster"].unique())
    n = len(clusters)
    fig, axes = plt.subplots(n, 1, figsize=(14, 3.5 * n), sharex=True)
    if n == 1:
        axes = [axes]

    colors = ["#ef5350", "#FFB74D", "#FFF176", "#81C784", "#42A5F5", "#7E57C2"]

    for ax, cid in zip(axes, clusters):
        subset = df[df["cluster"] == cid]
        cat_counts = subset["viewing_habit"].value_counts().reindex(DURATION_LABELS, fill_value=0)
        cat_pct = cat_counts / len(subset) * 100

        label = CLUSTER_NAMES.get(cid, f"Cluster {cid}")
        ax.barh(cat_counts.index, cat_pct.values, color=colors, edgecolor="white")
        ax.set_title(f"Cluster {int(cid)}: {label}  (n={len(subset):,})", fontsize=11, fontweight="bold")
        ax.set_xlim(0, 100)
        ax.invert_yaxis()
        ax.grid(True, alpha=0.2, axis="x")
        for i, (pct_val) in enumerate(cat_pct.values):
            if pct_val > 1:
                ax.text(pct_val + 0.8, i, f"{pct_val:.1f}%", va="center", fontsize=9)

    axes[-1].set_xlabel("% of Clicks in Cluster")
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "duration_histogram_by_cluster.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[duration] Saved per-cluster histogram -> {path}")


def _save_summary(df: pd.DataFrame):
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    summary_rows = []
    for label in DURATION_LABELS:
        subset = df[df["viewing_habit"] == label]
        summary_rows.append({
            "category": label,
            "count": len(subset),
            "pct_of_total": len(subset) / len(df) * 100,
            "avg_duration_min": subset["duration"].mean() / 60,
            "median_duration_min": subset["duration"].median() / 60,
        })

    summary = pd.DataFrame(summary_rows)
    path = os.path.join(OUTPUT_DIR, "duration_categories.csv")
    summary.to_csv(path, index=False)
    print(f"[duration] Saved category summary -> {path}")

    print("\n" + "=" * 70)
    print("VIEWING HABIT CATEGORIES")
    print("=" * 70)
    for _, row in summary.iterrows():
        print(f"  {row['category']:<22}  "
              f"n={int(row['count']):>7,}  "
              f"({row['pct_of_total']:5.1f}%)  "
              f"avg={row['avg_duration_min']:.1f} min  "
              f"median={row['median_duration_min']:.1f} min")
    print()
    return summary


def run(cleaned_csv: str = None, clusters_csv: str = None):
    if cleaned_csv is None:
        cleaned_csv = os.path.join(OUTPUT_DIR, "cleaned_data.csv")
    if clusters_csv is None:
        clusters_csv = os.path.join(OUTPUT_DIR, "user_clusters.csv")

    print("[duration] Loading cleaned data...")
    df = pd.read_csv(cleaned_csv)

    print("[duration] Loading cluster assignments...")
    clusters = pd.read_csv(clusters_csv)
    df = df.merge(clusters, on="user_id", how="left")
    df["cluster"] = df["cluster"].fillna(-1)

    print("[duration] Categorising durations...")
    df = categorise_duration(df)

    _plot_overall_histogram(df)
    _plot_category_distribution(df)
    _plot_by_cluster(df)
    summary = _save_summary(df)

    return df, summary


if __name__ == "__main__":
    run()
