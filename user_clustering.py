"""
User Clustering Module
----------------------
Two-tier segmentation approach:

  Tier 1 (Engagement): Split all users into Engaged vs. Casual/Bounce based
         on watch_ratio threshold.  This is a deterministic split, not KMeans,
         because the engagement gap is the single strongest axis in the data.

  Tier 2 (Preference): Within the Engaged segment, cluster users by their
         *preference profile* -- genre affinity, temporal habits, and content
         recency -- intentionally excluding raw engagement magnitudes so that
         the clusters capture *taste* rather than *volume*.

Outputs  (all under outputs/):
  cluster_elbow_silhouette.png   -- K selection diagnostics
  cluster_profile_heatmap.png    -- z-scored feature heatmap per cluster
  cluster_profiles.csv           -- mean feature values per cluster
  user_clusters.csv              -- final cluster label per user
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

OUTPUT_DIR = "outputs"
K_RANGE = range(3, 11)
RANDOM_STATE = 42

WATCH_RATIO_THRESHOLD = 0.30

CLUSTERING_FEATURES = [
    "genre_drama", "genre_comedy", "genre_action", "genre_thriller",
    "genre_adventure", "genre_romance", "genre_scifi", "genre_crime",
    "genre_fantasy", "genre_mystery", "genre_documentary", "genre_family",
    "genre_horror", "genre_biography", "genre_animation", "genre_history",
    "genre_music", "genre_war", "genre_musical", "genre_sport", "genre_western",
    "time_night", "time_morning", "time_afternoon", "time_evening",
    "weekend_ratio",
    "new_release_share",
    "genre_entropy", "top_genre_concentration",
    "dur_share_full", "dur_share_extended",
]

PROFILE_EXTRAS = [
    "total_clicks", "avg_duration_sec", "watch_ratio", "bounce_rate",
    "avg_content_age",
    "genre_unique_count",
    "active_days", "unique_movies", "median_intersession_days",
    "clicks_per_active_day", "max_movies_per_day", "binge_day_count",
    "return_to_finish_rate", "lifespan_days", "recency_days", "activity_trend",
    "completion_cv",
]


def _ensure_output_dir():
    os.makedirs(OUTPUT_DIR, exist_ok=True)


def _select_clustering_cols(user_features: pd.DataFrame) -> list:
    return [c for c in CLUSTERING_FEATURES if c in user_features.columns]


def scale_features(X: pd.DataFrame):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, scaler


def find_optimal_k(X_scaled: np.ndarray, k_range=K_RANGE) -> int:
    inertias = []
    silhouettes = []

    print("[cluster] Evaluating K from", k_range.start, "to", k_range.stop - 1)
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10, max_iter=300)
        labels = km.fit_predict(X_scaled)
        inertias.append(km.inertia_)
        sil = silhouette_score(X_scaled, labels, sample_size=min(10_000, len(X_scaled)))
        silhouettes.append(sil)
        print(f"  K={k:2d}  inertia={km.inertia_:,.0f}  silhouette={sil:.4f}")

    _ensure_output_dir()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(list(k_range), inertias, "bo-")
    ax1.set_xlabel("Number of Clusters (K)")
    ax1.set_ylabel("Inertia")
    ax1.set_title("Elbow Method")
    ax1.grid(True, alpha=0.3)

    ax2.plot(list(k_range), silhouettes, "rs-")
    ax2.set_xlabel("Number of Clusters (K)")
    ax2.set_ylabel("Silhouette Score")
    ax2.set_title("Silhouette Analysis")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "cluster_elbow_silhouette.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[cluster] Saved elbow/silhouette plot -> {path}")

    best_k = list(k_range)[np.argmax(silhouettes)]
    print(f"[cluster] Best K by silhouette: {best_k}")
    return best_k


def fit_clusters(X_scaled: np.ndarray, k: int):
    km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=20, max_iter=500)
    labels = km.fit_predict(X_scaled)
    print(f"[cluster] Fitted KMeans with K={k}")
    return labels, km


def profile_clusters(user_features: pd.DataFrame, labels: np.ndarray,
                     label_col: str = "cluster") -> pd.DataFrame:
    df = user_features.copy()
    df[label_col] = labels

    profile_cols = _select_clustering_cols(user_features) + [
        c for c in PROFILE_EXTRAS if c in user_features.columns
    ]
    profiles = df.groupby(label_col)[profile_cols].mean()
    sizes = df.groupby(label_col).size().rename("cluster_size")
    profiles = profiles.join(sizes)

    _ensure_output_dir()
    csv_path = os.path.join(OUTPUT_DIR, "cluster_profiles.csv")
    profiles.to_csv(csv_path)
    print(f"[cluster] Saved cluster profiles -> {csv_path}")

    # heatmap
    plot_cols = [c for c in profile_cols if c in profiles.columns]
    profile_z = profiles[plot_cols].copy()
    profile_z = (profile_z - profile_z.mean()) / (profile_z.std() + 1e-9)

    n_clusters = len(profiles)
    fig, ax = plt.subplots(figsize=(max(14, n_clusters * 3), max(12, len(plot_cols) * 0.55)))
    sns.heatmap(
        profile_z.T, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
        linewidths=0.5, ax=ax, cbar_kws={"label": "z-score"},
        annot_kws={"size": 10},
    )
    ax.set_title("Cluster Profiles (z-normalised across clusters)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Cluster", fontsize=12)
    ax.set_ylabel("")
    ax.tick_params(axis='x', labelsize=11)
    ax.tick_params(axis='y', labelsize=10)
    plt.tight_layout()
    heatmap_path = os.path.join(OUTPUT_DIR, "cluster_profile_heatmap.png")
    fig.savefig(heatmap_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[cluster] Saved heatmap -> {heatmap_path}")

    return profiles


def save_user_clusters(user_features: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    _ensure_output_dir()
    result = pd.DataFrame({
        "user_id": user_features.index,
        "cluster": labels,
    })
    path = os.path.join(OUTPUT_DIR, "user_clusters.csv")
    result.to_csv(path, index=False)
    print(f"[cluster] Saved user-cluster assignments -> {path}")
    return result


def print_cluster_summary(profiles: pd.DataFrame):
    genre_cols = [c for c in profiles.columns
                  if c.startswith("genre_") and c not in ("genre_entropy", "genre_unique_count")]
    print("\n" + "=" * 70)
    print("CLUSTER SUMMARY")
    print("=" * 70)
    for cluster_id, row in profiles.iterrows():
        size = int(row.get("cluster_size", 0))
        top_genres = row[genre_cols].sort_values(ascending=False).head(3)
        top_genre_str = ", ".join(
            f"{g.replace('genre_', '').title()} ({v:.0%})"
            for g, v in top_genres.items()
        )
        print(f"\n  Cluster {cluster_id}  (n={size:,})")
        print(f"    Top genres:      {top_genre_str}")
        print(f"    Avg duration:    {row.get('avg_duration_sec', 0)/60:.1f} min")
        print(f"    Watch ratio:     {row.get('watch_ratio', 0):.1%}")
        print(f"    Bounce rate:     {row.get('bounce_rate', 0):.1%}")
        print(f"    Weekend ratio:   {row.get('weekend_ratio', 0):.1%}")
        if "avg_content_age" in row.index:
            print(f"    Avg content age: {row['avg_content_age']:.1f} years")
        if "new_release_share" in row.index:
            print(f"    New release %:   {row['new_release_share']:.1%}")
        if "genre_entropy" in row.index:
            print(f"    Genre diversity: {row['genre_entropy']:.2f} bits")
        if "active_days" in row.index:
            print(f"    Active days:     {row['active_days']:.1f}")
        if "binge_day_count" in row.index:
            print(f"    Binge days:      {row['binge_day_count']:.1f}")
        if "lifespan_days" in row.index:
            print(f"    Lifespan:        {row['lifespan_days']:.1f} days")
    print()


def run_clustering(user_features: pd.DataFrame, k: int = None):
    """
    Two-tier clustering pipeline.

    Tier 1: deterministic engaged/casual split by watch_ratio.
    Tier 2: KMeans on preference features within engaged users.

    Casual users get cluster label = -1.
    Engaged users get cluster labels 0 .. K-1.
    """
    # --- Tier 1: engagement split ---
    engaged_mask = user_features["watch_ratio"] >= WATCH_RATIO_THRESHOLD
    n_engaged = engaged_mask.sum()
    n_casual = (~engaged_mask).sum()
    print(f"[cluster] Tier 1 split: {n_engaged:,} engaged / {n_casual:,} casual "
          f"(threshold: watch_ratio >= {WATCH_RATIO_THRESHOLD})")

    uf_engaged = user_features[engaged_mask]

    # --- Tier 2: preference-based clustering on engaged users ---
    clust_cols = _select_clustering_cols(uf_engaged)
    print(f"[cluster] Clustering on {len(clust_cols)} preference features")

    X = uf_engaged[clust_cols]
    X_scaled, scaler = scale_features(X)

    if k is None:
        k = find_optimal_k(X_scaled)

    labels_engaged, model = fit_clusters(X_scaled, k)

    # --- Combine labels ---
    all_labels = pd.Series(-1, index=user_features.index, dtype=int)
    all_labels[engaged_mask] = labels_engaged

    # --- Profile all clusters (including casual = -1) ---
    profiles = profile_clusters(user_features, all_labels.values, label_col="cluster")
    user_clusters = save_user_clusters(user_features, all_labels.values)
    print_cluster_summary(profiles)

    return all_labels.values, model, scaler, profiles, user_clusters


if __name__ == "__main__":
    from data_cleaning import run as clean_data
    from feature_engineering import build_user_features

    df = clean_data()
    uf = build_user_features(df)
    run_clustering(uf)
