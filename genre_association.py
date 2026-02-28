"""
Genre Association & Co-occurrence Analysis
-------------------------------------------
Two complementary analyses:

  1. Genre Co-occurrence Matrix: How often genres appear together on the
     same movies that users actually watch. Reveals content-level pairings.

  2. User-level Apriori Analysis: Treats each user's watched genre set as
     a "basket" and mines frequent itemsets + association rules.
     Reveals cross-genre consumption patterns at the audience level.

  3. Per-cluster association rules: Discovers cluster-specific genre
     affinities that differ from the overall population.

Outputs (all under outputs/):
  genre_cooccurrence_heatmap.png
  genre_association_rules.csv
  genre_association_rules_by_cluster.csv
  genre_association_summary.png
"""

import os
import warnings
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from mlxtend.frequent_patterns import apriori, association_rules

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

OUTPUT_DIR = "outputs"
WATCH_THRESHOLD = 60  # seconds

ALL_GENRES = [
    "Drama", "Comedy", "Action", "Thriller", "Adventure",
    "Romance", "Sci-Fi", "Crime", "Fantasy", "Mystery",
    "Documentary", "Family", "Horror", "Biography", "Animation",
    "History", "Music", "War", "Musical", "Sport", "Western",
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


def _load_data():
    df = pd.read_csv(os.path.join(OUTPUT_DIR, "cleaned_data.csv"))
    clusters = pd.read_csv(os.path.join(OUTPUT_DIR, "user_clusters.csv"))
    df = df.merge(clusters, on="user_id", how="left")
    df["cluster"] = df["cluster"].fillna(-1).astype(int)
    df["genre_list"] = df["genres"].str.split(", ")
    return df


def _genre_cooccurrence(df: pd.DataFrame):
    """Movie-level genre co-occurrence (how often genres appear on the same title)."""
    watched = df[df["duration"] >= WATCH_THRESHOLD]
    exploded = watched[["movie_id", "genre_list"]].drop_duplicates(subset=["movie_id"]).explode("genre_list")
    exploded = exploded[exploded["genre_list"].isin(ALL_GENRES)]

    movies_per_genre = exploded.groupby("movie_id")["genre_list"].apply(list)
    n_genres = len(ALL_GENRES)
    cooc = pd.DataFrame(0, index=ALL_GENRES, columns=ALL_GENRES)

    for genres in movies_per_genre:
        for i, g1 in enumerate(genres):
            for g2 in genres[i:]:
                if g1 in ALL_GENRES and g2 in ALL_GENRES:
                    cooc.loc[g1, g2] += 1
                    if g1 != g2:
                        cooc.loc[g2, g1] += 1

    # normalise by diagonal (Jaccard-like: co-occurrence / union)
    cooc_norm = cooc.copy().astype(float)
    for g1 in ALL_GENRES:
        for g2 in ALL_GENRES:
            union = cooc.loc[g1, g1] + cooc.loc[g2, g2] - cooc.loc[g1, g2]
            cooc_norm.loc[g1, g2] = cooc.loc[g1, g2] / union if union > 0 else 0

    return cooc, cooc_norm


def _plot_cooccurrence(cooc_norm: pd.DataFrame):
    os.makedirs(OUTPUT_DIR, exist_ok=True)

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
    path = os.path.join(OUTPUT_DIR, "genre_cooccurrence_heatmap.png")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[assoc] Saved co-occurrence heatmap -> {path}")


def _build_user_baskets(df: pd.DataFrame, min_watches: int = 3) -> pd.DataFrame:
    """Build binary user x genre matrix (1 = user watched at least one movie in this genre)."""
    watched = df[df["duration"] >= WATCH_THRESHOLD]
    exploded = watched[["user_id", "genre_list"]].explode("genre_list")
    exploded = exploded[exploded["genre_list"].isin(ALL_GENRES)]

    # filter to users with enough activity
    user_genre_counts = exploded.groupby("user_id")["genre_list"].nunique()
    active_users = user_genre_counts[user_genre_counts >= min_watches].index

    exploded = exploded[exploded["user_id"].isin(active_users)]

    basket = exploded.groupby(["user_id", "genre_list"]).size().unstack(fill_value=0)
    basket = (basket > 0).astype(bool)

    for g in ALL_GENRES:
        if g not in basket.columns:
            basket[g] = False
    basket = basket[ALL_GENRES]

    print(f"[assoc] User baskets: {basket.shape[0]:,} users x {basket.shape[1]} genres "
          f"(min {min_watches} genres watched)")
    return basket


def _run_apriori(basket: pd.DataFrame, min_support: float = 0.05,
                 min_confidence: float = 0.4, label: str = "overall"):
    freq = apriori(basket, min_support=min_support, use_colnames=True)
    if freq.empty:
        print(f"[assoc] No frequent itemsets found for {label}")
        return pd.DataFrame()

    rules = association_rules(freq, metric="confidence", min_threshold=min_confidence)
    if rules.empty:
        print(f"[assoc] No association rules found for {label}")
        return pd.DataFrame()

    rules["antecedents_str"] = rules["antecedents"].apply(lambda x: ", ".join(sorted(x)))
    rules["consequents_str"] = rules["consequents"].apply(lambda x: ", ".join(sorted(x)))
    rules = rules.sort_values("lift", ascending=False)
    rules["segment"] = label

    print(f"[assoc] {label}: {len(freq)} frequent itemsets, {len(rules)} rules")
    return rules


def _plot_top_rules(all_rules: pd.DataFrame):
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    overall = all_rules[all_rules["segment"] == "overall"].head(20)
    if overall.empty:
        print("[assoc] No overall rules to plot")
        return

    # per-cluster top rules
    cluster_rules = all_rules[all_rules["segment"] != "overall"]
    unique_segments = cluster_rules["segment"].unique()

    n_panels = 1 + min(len(unique_segments), 6)
    fig, axes = plt.subplots(n_panels, 1, figsize=(16, 4.5 * n_panels))
    if n_panels == 1:
        axes = [axes]

    # overall rules
    ax = axes[0]
    top = overall.head(15)
    rule_labels = [f"{r['antecedents_str']}  ->  {r['consequents_str']}" for _, r in top.iterrows()]
    y_pos = range(len(top))

    bars = ax.barh(y_pos, top["lift"].values, color="#42A5F5", edgecolor="white")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(rule_labels, fontsize=8)
    ax.set_xlabel("Lift")
    ax.set_title("Top Association Rules -- Overall (by Lift)", fontsize=13, fontweight="bold")
    ax.invert_yaxis()
    for bar, (_, row) in zip(bars, top.iterrows()):
        ax.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height()/2,
                f"lift={row['lift']:.2f}  conf={row['confidence']:.0%}  sup={row['support']:.0%}",
                va="center", fontsize=8)
    ax.grid(True, alpha=0.15, axis="x")

    # per-cluster
    cluster_colors = ["#ef5350", "#FF9800", "#4CAF50", "#2196F3", "#9C27B0", "#FF5722", "#607D8B"]
    for i, seg in enumerate(sorted(unique_segments)):
        if i + 1 >= n_panels:
            break
        ax = axes[i + 1]
        seg_rules = cluster_rules[cluster_rules["segment"] == seg].head(10)
        if seg_rules.empty:
            ax.set_visible(False)
            continue
        rule_labels = [f"{r['antecedents_str']}  ->  {r['consequents_str']}" for _, r in seg_rules.iterrows()]
        y_pos = range(len(seg_rules))
        bars = ax.barh(y_pos, seg_rules["lift"].values,
                       color=cluster_colors[i % len(cluster_colors)], edgecolor="white")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(rule_labels, fontsize=8)
        ax.set_xlabel("Lift")
        ax.set_title(f"Top Rules -- {seg}", fontsize=11, fontweight="bold")
        ax.invert_yaxis()
        for bar, (_, row) in zip(bars, seg_rules.iterrows()):
            ax.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height()/2,
                    f"lift={row['lift']:.2f}  conf={row['confidence']:.0%}",
                    va="center", fontsize=8)
        ax.grid(True, alpha=0.15, axis="x")

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "genre_association_summary.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[assoc] Saved association summary -> {path}")


def run():
    print("[assoc] Loading data...")
    df = _load_data()

    # 1. Co-occurrence
    print("\n[assoc] Computing genre co-occurrence matrix...")
    cooc, cooc_norm = _genre_cooccurrence(df)
    _plot_cooccurrence(cooc_norm)

    # 2. Overall Apriori
    print("\n[assoc] Building user baskets (overall)...")
    basket = _build_user_baskets(df, min_watches=3)

    print("[assoc] Running Apriori (overall)...")
    overall_rules = _run_apriori(basket, min_support=0.05, min_confidence=0.4, label="overall")

    # 3. Per-cluster Apriori
    all_rules = [overall_rules] if not overall_rules.empty else []
    engaged_df = df[df["cluster"] != -1]

    for cid in sorted(engaged_df["cluster"].unique()):
        cname = CLUSTER_NAMES.get(cid, f"Cluster {cid}")
        cluster_df = engaged_df[engaged_df["cluster"] == cid]
        print(f"\n[assoc] Building baskets for {cname}...")
        try:
            cb = _build_user_baskets(cluster_df, min_watches=2)
            if len(cb) < 50:
                print(f"[assoc] Skipping {cname} -- too few users with 2+ genres")
                continue
            rules = _run_apriori(cb, min_support=0.08, min_confidence=0.5, label=cname)
            if not rules.empty:
                all_rules.append(rules)
        except Exception as e:
            print(f"[assoc] Error for {cname}: {e}")

    if all_rules:
        combined = pd.concat(all_rules, ignore_index=True)
        csv_path = os.path.join(OUTPUT_DIR, "genre_association_rules.csv")
        export_cols = ["segment", "antecedents_str", "consequents_str",
                       "support", "confidence", "lift", "leverage", "conviction"]
        combined[export_cols].to_csv(csv_path, index=False)
        print(f"\n[assoc] Saved {len(combined)} rules -> {csv_path}")

        _plot_top_rules(combined)

        # print top rules
        print("\n" + "=" * 80)
        print("TOP ASSOCIATION RULES (overall, by lift)")
        print("=" * 80)
        if not overall_rules.empty:
            for _, r in overall_rules.head(15).iterrows():
                print(f"  {r['antecedents_str']:<35} => {r['consequents_str']:<20} "
                      f"lift={r['lift']:.2f}  conf={r['confidence']:.0%}  sup={r['support']:.0%}")
    else:
        print("[assoc] No rules generated.")

    return combined if all_rules else pd.DataFrame()


if __name__ == "__main__":
    run()
