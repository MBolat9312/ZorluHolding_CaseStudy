"""Regenerate only the heatmap PNGs with improved readability."""
import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

OUTPUT_DIR = "outputs"

ALL_GENRES = [
    "Drama", "Comedy", "Action", "Thriller", "Adventure", "Romance",
    "Sci-Fi", "Crime", "Fantasy", "Mystery", "Documentary", "Family",
    "Horror", "Biography", "Animation", "History", "Music", "War",
    "Musical", "Sport", "Western",
]

# ── 1. Cluster Profile Heatmap ──────────────────────────────────────────────
print("1. Cluster profile heatmap...")
profiles = pd.read_csv(os.path.join(OUTPUT_DIR, "cluster_profiles.csv"), index_col=0)

CLUSTERING_FEATURES = [
    "genre_drama", "genre_comedy", "genre_action", "genre_thriller",
    "genre_adventure", "genre_romance", "genre_scifi", "genre_crime",
    "genre_fantasy", "genre_mystery", "genre_documentary", "genre_family",
    "genre_horror", "genre_biography", "genre_animation", "genre_history",
    "genre_music", "genre_war", "genre_musical", "genre_sport", "genre_western",
    "time_night", "time_morning", "time_afternoon", "time_evening",
    "weekend_ratio", "new_release_share",
]
PROFILE_EXTRAS = [
    "total_clicks", "total_watched", "avg_duration_sec", "watch_ratio",
    "bounce_rate", "genre_entropy", "genre_unique_count",
]
plot_cols = [c for c in CLUSTERING_FEATURES + PROFILE_EXTRAS if c in profiles.columns]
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
fig.savefig(os.path.join(OUTPUT_DIR, "cluster_profile_heatmap.png"), dpi=200, bbox_inches="tight")
plt.close(fig)
print("   -> cluster_profile_heatmap.png saved")

# ── 2. Genre Co-occurrence Heatmap (vectorized) ────────────────────────────
print("2. Genre co-occurrence heatmap (vectorized)...")
cleaned = pd.read_csv(os.path.join(OUTPUT_DIR, "cleaned_data.csv"))
watched = cleaned[cleaned["watched"] == 1].copy()

genre_set = set(ALL_GENRES)
binary = pd.DataFrame(0, index=watched.index, columns=ALL_GENRES)
for g in ALL_GENRES:
    binary[g] = watched["genres"].str.contains(g, na=False).astype(int)

cooc = binary.T.dot(binary)

diag = np.diag(cooc.values)
union_matrix = diag[:, None] + diag[None, :] - cooc.values
with np.errstate(divide='ignore', invalid='ignore'):
    jaccard = np.where(union_matrix > 0, cooc.values / union_matrix, 0.0)
cooc_norm = pd.DataFrame(jaccard, index=ALL_GENRES, columns=ALL_GENRES)

mask = np.triu(np.ones_like(cooc_norm, dtype=bool), k=1)
fig, ax = plt.subplots(figsize=(16, 14))
sns.heatmap(
    cooc_norm, mask=mask, annot=True, fmt=".2f", cmap="YlOrRd",
    linewidths=0.5, ax=ax, vmin=0, vmax=0.5,
    annot_kws={"size": 9}, cbar_kws={"label": "Jaccard similarity"},
)
ax.set_title("Genre Co-occurrence on Watched Movies (Jaccard Similarity)",
             fontsize=15, fontweight="bold")
ax.tick_params(axis='x', labelsize=10, rotation=45)
ax.tick_params(axis='y', labelsize=10)
plt.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, "genre_cooccurrence_heatmap.png"), dpi=200, bbox_inches="tight")
plt.close(fig)
print("   -> genre_cooccurrence_heatmap.png saved")

# ── 3. Forecast Genre Heatmap ───────────────────────────────────────────────
print("3. Forecast genre heatmap...")

forecast_csv = os.path.join(OUTPUT_DIR, "genre_growth_analysis.csv")
if not os.path.isfile(forecast_csv):
    monthly_csv = os.path.join(OUTPUT_DIR, "content_forecast.csv")
    print(f"   genre_growth_analysis.csv not found, trying monthly data")

genre_monthly = pd.read_csv(forecast_csv)
idx_col = genre_monthly.columns[0]
genre_monthly.set_index(idx_col, inplace=True)

numeric_cols = genre_monthly.select_dtypes(include=[np.number]).columns
plot_data = genre_monthly[numeric_cols].copy()
plot_data.index = [str(p) for p in plot_data.index]

non_genre = {"total", "Total", "yoy_growth", "share"}
genre_cols = [c for c in plot_data.columns
              if c not in non_genre and not c.lower().startswith("yoy") and not c.lower().startswith("share")]
if genre_cols:
    plot_data = plot_data[genre_cols]

fig, ax = plt.subplots(figsize=(16, 10))
sns.heatmap(
    plot_data.T / 1000,
    cmap="YlOrRd", annot=True, fmt=".1f", linewidths=0.5, ax=ax,
    annot_kws={"size": 9},
    cbar_kws={"label": "Watch-hours (thousands)"},
)
ax.set_title("Monthly Watch-Hours by Genre (thousands)", fontsize=15, fontweight="bold")
ax.set_xlabel("Month", fontsize=12)
ax.set_ylabel("Genre", fontsize=12)
ax.tick_params(axis='x', labelsize=10, rotation=45)
ax.tick_params(axis='y', labelsize=11)
plt.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, "forecast_genre_heatmap.png"), dpi=200, bbox_inches="tight")
plt.close(fig)
print("   -> forecast_genre_heatmap.png saved")

print("\nAll heatmaps regenerated.")
