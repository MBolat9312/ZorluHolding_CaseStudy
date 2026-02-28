"""
Enrich Cluster Profiles
-----------------------
Merges viewing-habit distributions and return-to-finish rates into the
existing cluster profiles to create a single comprehensive profile per segment.

Outputs:
  outputs/cluster_profiles_enriched.csv
  outputs/cluster_profiles_enriched_summary.png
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
DURATION_COL_NAMES = [
    "pct_bounce", "pct_glimpse", "pct_short",
    "pct_medium", "pct_full", "pct_extended",
]

CLUSTER_NAMES = {
    -1: "Casual / Bouncers",
    0:  "Prestige Drama",
    1:  "Documentary & Niche",
    2:  "Thriller & Crime",
    3:  "Family & Animation",
    4:  "Rom-Com & Light",
    5:  "Action & Sci-Fi",
}


def _compute_viewing_habits_by_cluster(cleaned_csv, clusters_csv):
    df = pd.read_csv(cleaned_csv)
    clusters = pd.read_csv(clusters_csv)
    df = df.merge(clusters, on="user_id", how="left")
    df["cluster"] = df["cluster"].fillna(-1).astype(int)

    df["viewing_habit"] = pd.cut(
        df["duration"], bins=DURATION_BINS, labels=DURATION_LABELS,
        include_lowest=True, right=True,
    )

    result = {}
    for cid in sorted(df["cluster"].unique()):
        subset = df[df["cluster"] == cid]
        counts = subset["viewing_habit"].value_counts().reindex(DURATION_LABELS, fill_value=0)
        pcts = counts / len(subset)
        result[cid] = dict(zip(DURATION_COL_NAMES, pcts.values))
        result[cid]["total_clicks_cluster"] = len(subset)
        result[cid]["avg_session_min"] = subset[subset["duration"] > 0]["duration"].mean() / 60
        result[cid]["median_session_min"] = subset[subset["duration"] > 0]["duration"].median() / 60
        result[cid]["completion_rate"] = (
            (counts["Full (1-2h)"] + counts["Extended (2-4h)"]) / len(subset)
        )

    return pd.DataFrame(result).T


def _load_return_rates(return_csv):
    ret = pd.read_csv(return_csv)
    ret = ret.set_index("cluster")
    ret = ret.rename(columns={
        "partial_views": "return_partial_views",
        "returns": "return_count",
        "return_rate": "return_rate",
    })
    return ret


def _plot_enriched_profiles(enriched: pd.DataFrame):
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    cluster_ids = enriched.index.tolist()
    labels = [f"C{c}: {CLUSTER_NAMES.get(c, '?')}" for c in cluster_ids]

    fig, axes = plt.subplots(2, 2, figsize=(20, 14))

    # 1. Viewing habit stacked bar
    ax = axes[0, 0]
    habit_cols = DURATION_COL_NAMES
    bottom = np.zeros(len(enriched))
    colors = ["#ef5350", "#FFB74D", "#FFF176", "#81C784", "#42A5F5", "#7E57C2"]
    for col, color, label in zip(habit_cols, colors, DURATION_LABELS):
        vals = enriched[col].values * 100
        ax.barh(labels, vals, left=bottom, color=color, edgecolor="white", label=label)
        for i, (v, b) in enumerate(zip(vals, bottom)):
            if v > 5:
                ax.text(b + v/2, i, f"{v:.0f}%", ha="center", va="center", fontsize=8)
        bottom += vals
    ax.set_xlabel("% of Click Events")
    ax.set_title("Viewing Habit Distribution by Cluster", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8)
    ax.set_xlim(0, 100)
    ax.invert_yaxis()
    ax.grid(True, alpha=0.15, axis="x")

    # 2. Completion rate (Full + Extended %)
    ax = axes[0, 1]
    comp_vals = enriched["completion_rate"].values * 100
    bar_colors = ["#ef5350" if c == -1 else "#42A5F5" for c in cluster_ids]
    bars = ax.barh(labels, comp_vals, color=bar_colors, edgecolor="white")
    ax.set_xlabel("Completion Rate (Full + Extended %)")
    ax.set_title("Content Completion Rate by Cluster", fontsize=13, fontweight="bold")
    ax.invert_yaxis()
    for bar, val in zip(bars, comp_vals):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                f"{val:.1f}%", va="center", fontsize=10, fontweight="bold")
    ax.grid(True, alpha=0.15, axis="x")

    # 3. Return rate
    ax = axes[1, 0]
    ret_vals = enriched["return_rate"].values * 100
    bar_colors2 = ["#FF9800" if c == -1 else "#4CAF50" for c in cluster_ids]
    bars = ax.barh(labels, ret_vals, color=bar_colors2, edgecolor="white")
    ax.set_xlabel("Return-to-Finish Rate (%)")
    ax.set_title("Partial Viewer Return Rate by Cluster", fontsize=13, fontweight="bold")
    ax.invert_yaxis()
    for bar, val, (_, row) in zip(bars, ret_vals, enriched.iterrows()):
        n = int(row.get("return_partial_views", 0))
        ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2,
                f"{val:.1f}% (n={n:,})", va="center", fontsize=10, fontweight="bold")
    ax.grid(True, alpha=0.15, axis="x")

    # 4. Session duration (median for positive-duration clicks)
    ax = axes[1, 1]
    med_vals = enriched["median_session_min"].values
    bars = ax.barh(labels, med_vals, color="#9C27B0", edgecolor="white", alpha=0.8)
    ax.set_xlabel("Median Session Duration (min, excluding bounces)")
    ax.set_title("Median Viewing Session by Cluster", fontsize=13, fontweight="bold")
    ax.invert_yaxis()
    for bar, val in zip(bars, med_vals):
        ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2,
                f"{val:.0f} min", va="center", fontsize=10, fontweight="bold")
    ax.grid(True, alpha=0.15, axis="x")

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "cluster_profiles_enriched_summary.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[enrich] Saved enriched profile summary -> {path}")


def run():
    cleaned_csv = os.path.join(OUTPUT_DIR, "cleaned_data.csv")
    clusters_csv = os.path.join(OUTPUT_DIR, "user_clusters.csv")
    return_csv = os.path.join(OUTPUT_DIR, "return_by_cluster.csv")
    profiles_csv = os.path.join(OUTPUT_DIR, "cluster_profiles.csv")

    print("[enrich] Computing viewing habit distributions per cluster...")
    habits = _compute_viewing_habits_by_cluster(cleaned_csv, clusters_csv)

    print("[enrich] Loading return-to-finish rates...")
    returns = _load_return_rates(return_csv)

    print("[enrich] Loading base cluster profiles...")
    profiles = pd.read_csv(profiles_csv, index_col="cluster")

    enriched = profiles.join(habits, how="left").join(returns, how="left")
    enriched = enriched.fillna(0)

    out_path = os.path.join(OUTPUT_DIR, "cluster_profiles_enriched.csv")
    enriched.to_csv(out_path)
    print(f"[enrich] Saved enriched profiles -> {out_path}")

    # print summary
    print("\n" + "=" * 90)
    print("ENRICHED CLUSTER PROFILES")
    print("=" * 90)
    for cid, row in enriched.iterrows():
        cid_int = int(cid)
        name = CLUSTER_NAMES.get(cid_int, f"Cluster {cid_int}")
        size = int(row.get("cluster_size", 0))
        print(f"\n  Cluster {cid_int}: {name}  (n={size:,})")

        genre_cols = [c for c in enriched.columns if c.startswith("genre_")]
        top3 = row[genre_cols].sort_values(ascending=False).head(3)
        top3_str = ", ".join(f"{g.replace('genre_','').title()} ({v:.0%})" for g, v in top3.items())
        print(f"    Genre profile:     {top3_str}")
        print(f"    Watch ratio:       {row.get('watch_ratio',0):.1%}")
        print(f"    Bounce rate:       {row.get('bounce_rate',0):.1%}")
        print(f"    ---- Viewing Habits ----")
        for col, label in zip(DURATION_COL_NAMES, DURATION_LABELS):
            print(f"      {label:<22} {row.get(col,0):.1%}")
        print(f"    Completion rate:   {row.get('completion_rate',0):.1%}  (Full + Extended)")
        print(f"    Median session:    {row.get('median_session_min',0):.0f} min  (excl. bounces)")
        print(f"    ---- Return Behaviour ----")
        print(f"      Partial views:   {int(row.get('return_partial_views',0)):,}")
        print(f"      Return rate:     {row.get('return_rate',0):.1%}")
        print(f"    ---- Content Preference ----")
        print(f"      Avg content age: {row.get('avg_content_age',0):.1f} years")
        print(f"      New release %:   {row.get('new_release_share',0):.1%}")
        print(f"      Weekend ratio:   {row.get('weekend_ratio',0):.1%}")
    print()

    _plot_enriched_profiles(enriched)

    return enriched


if __name__ == "__main__":
    run()
