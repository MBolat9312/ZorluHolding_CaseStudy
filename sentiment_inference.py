"""
Implicit Sentiment Inference from Browsing Behavior (Section 11.21)
===================================================================
Classifies each (user, movie) interaction as LIKED / NEUTRAL / DISLIKED
using behavioral signals: duration, completion ratio, return-to-finish,
repeat viewing, and bounce patterns.

No explicit ratings exist in the dataset -- all sentiment is inferred
from implicit behavioral proxies.

Usage:
    python sentiment_inference.py
"""

import os
import warnings
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

warnings.filterwarnings("ignore", category=FutureWarning)

OUTPUT_DIR = "outputs"
WATCH_THRESHOLD = 60
MEDIAN_MOVIE_DURATION = 6300
BOUNCE_CEIL = 0          # duration == 0 is a bounce
GLIMPSE_CEIL = 60        # duration < 60s is a glimpse
PARTIAL_LO = 1200        # 20 minutes
PARTIAL_HI = 3600        # 60 minutes
FULL_VIEW_FLOOR = 3600   # 1 hour = "full session"
RETURN_WINDOW_H = 24     # hours within which a return counts as "intent to finish"

LIKED_THRESHOLD = 0.3
DISLIKED_THRESHOLD = -0.2


# ============================================================================
# PHASE 1: ESTIMATE MOVIE RUNTIME
# ============================================================================

def estimate_movie_duration(df):
    """Estimate each movie's actual runtime from observed viewing data.

    Uses the 90th percentile of positive-duration sessions per movie.
    Movies with fewer than 3 positive-duration views fall back to the
    global median (105 min = 6300s).  The P90 approach filters out
    extended/idle sessions while capturing committed viewers.
    """
    pos = df[df["duration"] > 0].copy()
    movie_p90 = pos.groupby("movie_id")["duration"].agg(
        p90=lambda x: np.percentile(x, 90) if len(x) >= 3 else np.nan,
        n_pos=("count"),
    ).reset_index()

    movie_p90["estimated_runtime"] = movie_p90["p90"].fillna(MEDIAN_MOVIE_DURATION)
    movie_p90["estimated_runtime"] = movie_p90["estimated_runtime"].clip(
        lower=600, upper=14400
    )

    return dict(zip(movie_p90["movie_id"], movie_p90["estimated_runtime"]))


# ============================================================================
# PHASE 2: BUILD PER-(USER, MOVIE) INTERACTION FEATURES
# ============================================================================

def build_user_movie_interactions(df, runtime_map):
    """Aggregate all sessions for each (user, movie) pair into features."""
    df = df.sort_values(["user_id", "movie_id", "datetime"]).copy()
    df["dt"] = pd.to_datetime(df["datetime"], errors="coerce")

    agg = df.groupby(["user_id", "movie_id"]).agg(
        total_duration=("duration", "sum"),
        n_sessions=("duration", "count"),
        n_bounces=("duration", lambda x: (x == 0).sum()),
        n_glimpses=("duration", lambda x: ((x > 0) & (x < GLIMPSE_CEIL)).sum()),
        n_full_sessions=("duration", lambda x: (x >= FULL_VIEW_FLOOR).sum()),
        max_single_duration=("duration", "max"),
        first_click=("dt", "min"),
        last_click=("dt", "max"),
        title=("title", "first"),
        genres=("genres", "first"),
    ).reset_index()

    agg["estimated_runtime"] = agg["movie_id"].map(runtime_map).fillna(MEDIAN_MOVIE_DURATION)
    agg["completion_ratio"] = (agg["total_duration"] / agg["estimated_runtime"]).clip(upper=2.0)

    # Return-to-finish detection: did a partial view (20-60 min) get followed
    # by a later session on the same movie?
    partial_mask = (
        (agg["n_sessions"] >= 2) &
        (agg["max_single_duration"] < agg["estimated_runtime"] * 0.8)
    )
    agg["has_partial_then_return"] = False
    agg.loc[partial_mask & (agg["total_duration"] > agg["max_single_duration"]), "has_partial_then_return"] = True

    # Return gap (hours between first and last click)
    agg["return_gap_hours"] = (
        (agg["last_click"] - agg["first_click"]).dt.total_seconds() / 3600
    ).fillna(0)
    agg["returned_within_24h"] = (
        agg["has_partial_then_return"] & (agg["return_gap_hours"] <= RETURN_WINDOW_H)
    )

    # Repeat viewing: watched the full movie and came back again
    agg["is_repeat_viewer"] = (
        (agg["n_full_sessions"] >= 2) |
        (agg["completion_ratio"] >= 1.5)
    )

    return agg


# ============================================================================
# PHASE 3: SENTIMENT SCORING
# ============================================================================

def compute_sentiment_scores(interactions_df):
    """Multi-signal sentiment scoring: [-1, +1] per (user, movie).

    Scoring rules:
      Completion ratio >= 0.8       -> +0.50
      Completion ratio  0.3 - 0.8   -> +0.10
      Completion ratio < 0.05       -> -0.40
      Returned within 24h           -> +0.20
      Repeat viewer (2+ full)       -> +0.30
      Abandoned partial (20-60m, no return) -> -0.20
      Multi-bounce (2+ zero-dur)    -> -0.30
    """
    df = interactions_df.copy()
    score = np.zeros(len(df))

    # Signal 1: Completion ratio
    score = np.where(df["completion_ratio"] >= 0.8, score + 0.50, score)
    score = np.where(
        (df["completion_ratio"] >= 0.3) & (df["completion_ratio"] < 0.8),
        score + 0.10, score
    )
    score = np.where(df["completion_ratio"] < 0.05, score - 0.40, score)

    # Signal 2: Return-to-finish within 24h
    score = np.where(df["returned_within_24h"], score + 0.20, score)

    # Signal 3: Repeat viewing
    score = np.where(df["is_repeat_viewer"], score + 0.30, score)

    # Signal 4: Abandoned partial (watched 20-60 min max, never returned)
    abandoned = (
        (df["max_single_duration"] >= PARTIAL_LO) &
        (df["max_single_duration"] <= PARTIAL_HI) &
        (df["n_sessions"] == 1)
    )
    score = np.where(abandoned, score - 0.20, score)

    # Signal 5: Multi-bounce (clicked 2+ times with 0 duration)
    score = np.where(df["n_bounces"] >= 2, score - 0.30, score)

    df["sentiment_score"] = np.clip(score, -1.0, 1.0)
    df["sentiment_label"] = pd.cut(
        df["sentiment_score"],
        bins=[-1.01, DISLIKED_THRESHOLD, LIKED_THRESHOLD, 1.01],
        labels=["DISLIKED", "NEUTRAL", "LIKED"],
    )

    return df


# ============================================================================
# PHASE 4: DISTRIBUTION ANALYSIS
# ============================================================================

def analyze_distributions(sent_df, clusters_df=None):
    """Compute sentiment distributions overall, by genre, and by cluster."""
    results = {}

    # Overall distribution
    overall = sent_df["sentiment_label"].value_counts()
    overall_pct = sent_df["sentiment_label"].value_counts(normalize=True) * 100
    results["overall"] = pd.DataFrame({
        "count": overall, "pct": overall_pct.round(1)
    })
    print("\n" + "=" * 60)
    print("IMPLICIT SENTIMENT DISTRIBUTION")
    print("=" * 60)
    for label in ["LIKED", "NEUTRAL", "DISLIKED"]:
        n = overall.get(label, 0)
        p = overall_pct.get(label, 0)
        print(f"  {label:10s}: {n:>8,} ({p:5.1f}%)")
    print(f"  {'TOTAL':10s}: {len(sent_df):>8,}")

    # Score statistics
    print(f"\n  Score stats: mean={sent_df['sentiment_score'].mean():.3f}, "
          f"median={sent_df['sentiment_score'].median():.3f}, "
          f"std={sent_df['sentiment_score'].std():.3f}")

    # By genre (explode multi-genre movies)
    genre_rows = []
    for _, row in sent_df.iterrows():
        if pd.isna(row["genres"]):
            continue
        for g in str(row["genres"]).split(", "):
            g = g.strip()
            if g:
                genre_rows.append({"genre": g, "sentiment_label": row["sentiment_label"],
                                   "sentiment_score": row["sentiment_score"]})
    genre_df = pd.DataFrame(genre_rows)
    genre_dist = genre_df.groupby("genre").agg(
        n=("sentiment_score", "count"),
        mean_score=("sentiment_score", "mean"),
        liked_pct=("sentiment_label", lambda x: (x == "LIKED").mean() * 100),
        disliked_pct=("sentiment_label", lambda x: (x == "DISLIKED").mean() * 100),
    ).sort_values("mean_score", ascending=False)
    genre_dist = genre_dist[genre_dist["n"] >= 100]
    results["by_genre"] = genre_dist

    print("\n  By Genre (top 15 by mean sentiment):")
    print(f"  {'Genre':<16s} {'N':>8s} {'Mean Score':>10s} {'Liked%':>8s} {'Disliked%':>10s}")
    print("  " + "-" * 56)
    for genre, row in genre_dist.head(15).iterrows():
        print(f"  {genre:<16s} {row['n']:>8,.0f} {row['mean_score']:>10.3f} "
              f"{row['liked_pct']:>7.1f}% {row['disliked_pct']:>9.1f}%")

    # By cluster
    if clusters_df is not None:
        cluster_map = dict(zip(clusters_df["user_id"], clusters_df["cluster"].astype(int)))
        CLUSTER_NAMES = {
            -1: "Casual / Bouncers", 0: "Thriller & Crime", 1: "Action & Sci-Fi",
            2: "Family & Animation", 3: "Rom-Com & Light", 4: "Drama & Biography",
            5: "Documentary & Niche",
        }
        sent_df = sent_df.copy()
        sent_df["cluster"] = sent_df["user_id"].map(cluster_map)
        cluster_dist = sent_df.dropna(subset=["cluster"]).groupby("cluster").agg(
            n=("sentiment_score", "count"),
            mean_score=("sentiment_score", "mean"),
            liked_pct=("sentiment_label", lambda x: (x == "LIKED").mean() * 100),
            disliked_pct=("sentiment_label", lambda x: (x == "DISLIKED").mean() * 100),
        ).sort_values("mean_score", ascending=False)
        results["by_cluster"] = cluster_dist

        print("\n  By Cluster:")
        print(f"  {'Cluster':<25s} {'N':>8s} {'Mean Score':>10s} {'Liked%':>8s} {'Disliked%':>10s}")
        print("  " + "-" * 65)
        for cid, row in cluster_dist.iterrows():
            name = CLUSTER_NAMES.get(int(cid), f"Cluster {int(cid)}")
            print(f"  {name:<25s} {row['n']:>8,.0f} {row['mean_score']:>10.3f} "
                  f"{row['liked_pct']:>7.1f}% {row['disliked_pct']:>9.1f}%")

    return results


# ============================================================================
# PHASE 5: VALIDATION
# ============================================================================

def validate_sentiment(sent_df):
    """Validate inferred sentiment against independent behavioral signals."""
    results = {}

    # V1: Do LIKED movies have higher return-to-finish rates?
    has_partial = sent_df[
        (sent_df["max_single_duration"] >= PARTIAL_LO) &
        (sent_df["max_single_duration"] <= PARTIAL_HI)
    ].copy()
    if len(has_partial) > 0:
        rtf_by_sent = has_partial.groupby("sentiment_label").agg(
            n=("has_partial_then_return", "count"),
            return_rate=("has_partial_then_return", "mean"),
        )
        results["rtf_by_sentiment"] = rtf_by_sent
        print("\n  Validation 1: Return-to-finish rate by sentiment (partial viewers only):")
        for label, row in rtf_by_sent.iterrows():
            print(f"    {label:10s}: {row['return_rate']*100:.1f}% return rate (n={row['n']:,.0f})")

    # V2: Do LIKED movies have more repeat sessions?
    repeat_by_sent = sent_df.groupby("sentiment_label").agg(
        mean_sessions=("n_sessions", "mean"),
        repeat_pct=("is_repeat_viewer", "mean"),
    )
    results["repeat_by_sentiment"] = repeat_by_sent
    print("\n  Validation 2: Repeat viewing by sentiment:")
    for label, row in repeat_by_sent.iterrows():
        print(f"    {label:10s}: {row['mean_sessions']:.2f} avg sessions, "
              f"{row['repeat_pct']*100:.1f}% repeat viewers")

    # V3: Do users who DISLIKE a genre stop watching it?
    genre_rows = []
    for _, row in sent_df.iterrows():
        if pd.isna(row["genres"]):
            continue
        for g in str(row["genres"]).split(", "):
            g = g.strip()
            if g:
                genre_rows.append({
                    "user_id": row["user_id"],
                    "genre": g,
                    "sentiment_label": row["sentiment_label"],
                    "first_click": row["first_click"],
                })
    genre_ts = pd.DataFrame(genre_rows)
    genre_ts["first_click"] = pd.to_datetime(genre_ts["first_click"], errors="coerce")
    genre_ts = genre_ts.sort_values(["user_id", "genre", "first_click"])

    # For users with 3+ interactions in a genre: is the last one more negative?
    user_genre_counts = genre_ts.groupby(["user_id", "genre"]).size()
    active_pairs = user_genre_counts[user_genre_counts >= 3].reset_index()[["user_id", "genre"]]
    if len(active_pairs) > 0:
        merged = genre_ts.merge(active_pairs, on=["user_id", "genre"])
        sent_map = {"LIKED": 1, "NEUTRAL": 0, "DISLIKED": -1}
        merged["sent_num"] = merged["sentiment_label"].map(sent_map)

        first_last = merged.groupby(["user_id", "genre"]).agg(
            first_sent=("sent_num", "first"),
            last_sent=("sent_num", "last"),
            n_interactions=("sent_num", "count"),
        ).reset_index()
        first_last["trajectory"] = first_last["last_sent"] - first_last["first_sent"]
        mean_traj = first_last["trajectory"].mean()
        declining = (first_last["trajectory"] < 0).mean() * 100
        improving = (first_last["trajectory"] > 0).mean() * 100
        stable = (first_last["trajectory"] == 0).mean() * 100
        results["genre_trajectory"] = {
            "mean_trajectory": mean_traj,
            "declining_pct": declining,
            "improving_pct": improving,
            "stable_pct": stable,
            "n_pairs": len(first_last),
        }
        print(f"\n  Validation 3: Genre sentiment trajectory (users with 3+ genre interactions):")
        print(f"    {len(first_last):,} (user, genre) pairs analyzed")
        print(f"    Declining (last < first): {declining:.1f}%")
        print(f"    Stable (last == first):   {stable:.1f}%")
        print(f"    Improving (last > first): {improving:.1f}%")
        print(f"    Mean trajectory:          {mean_traj:+.3f}")

    # V4: Completion ratio vs sentiment score correlation
    corr = sent_df[["completion_ratio", "sentiment_score"]].corr().iloc[0, 1]
    results["completion_sentiment_corr"] = corr
    print(f"\n  Validation 4: Completion ratio <-> sentiment score correlation: {corr:.3f}")

    return results


# ============================================================================
# PHASE 6: VISUALIZATION
# ============================================================================

def plot_sentiment_distribution(sent_df, dist_results, output_path=None):
    """Four-panel visualization of sentiment inference results."""
    if output_path is None:
        output_path = os.path.join(OUTPUT_DIR, "sentiment_distribution.png")

    fig = plt.figure(figsize=(16, 12))
    gs = gridspec.GridSpec(2, 2, hspace=0.35, wspace=0.30)

    colors = {"LIKED": "#2ecc71", "NEUTRAL": "#f39c12", "DISLIKED": "#e74c3c"}

    # Panel 1: Overall pie
    ax1 = fig.add_subplot(gs[0, 0])
    overall = dist_results["overall"]
    labels = ["LIKED", "NEUTRAL", "DISLIKED"]
    sizes = [overall.loc[l, "count"] if l in overall.index else 0 for l in labels]
    cols = [colors[l] for l in labels]
    wedges, texts, autotexts = ax1.pie(
        sizes, labels=labels, colors=cols, autopct="%1.1f%%",
        startangle=90, pctdistance=0.75, textprops={"fontsize": 10}
    )
    for t in autotexts:
        t.set_fontweight("bold")
    ax1.set_title("Overall Sentiment Distribution\n"
                   f"(n={sum(sizes):,} user-movie pairs)", fontsize=12, fontweight="bold")

    # Panel 2: Score histogram
    ax2 = fig.add_subplot(gs[0, 1])
    scores = sent_df["sentiment_score"].values
    bins = np.arange(-1.05, 1.15, 0.1)
    n_vals, bin_edges, patches = ax2.hist(scores, bins=bins, edgecolor="white", alpha=0.85)
    for patch, left in zip(patches, bin_edges[:-1]):
        center = left + 0.05
        if center >= LIKED_THRESHOLD:
            patch.set_facecolor(colors["LIKED"])
        elif center <= DISLIKED_THRESHOLD:
            patch.set_facecolor(colors["DISLIKED"])
        else:
            patch.set_facecolor(colors["NEUTRAL"])
    ax2.axvline(LIKED_THRESHOLD, color="green", linestyle="--", alpha=0.7, label=f"LIKED >= {LIKED_THRESHOLD}")
    ax2.axvline(DISLIKED_THRESHOLD, color="red", linestyle="--", alpha=0.7, label=f"DISLIKED <= {DISLIKED_THRESHOLD}")
    ax2.set_xlabel("Sentiment Score", fontsize=11)
    ax2.set_ylabel("Count", fontsize=11)
    ax2.set_title("Sentiment Score Distribution", fontsize=12, fontweight="bold")
    ax2.legend(fontsize=9)

    # Panel 3: By genre (horizontal bar)
    ax3 = fig.add_subplot(gs[1, 0])
    if "by_genre" in dist_results:
        gd = dist_results["by_genre"].head(15).sort_values("mean_score")
        bar_colors = [colors["LIKED"] if s >= 0 else colors["DISLIKED"] if s < -0.1
                      else colors["NEUTRAL"] for s in gd["mean_score"]]
        ax3.barh(gd.index, gd["mean_score"], color=bar_colors, edgecolor="white")
        ax3.axvline(0, color="gray", linestyle="-", alpha=0.5)
        ax3.set_xlabel("Mean Sentiment Score", fontsize=11)
        ax3.set_title("Mean Sentiment by Genre (top 15)", fontsize=12, fontweight="bold")

    # Panel 4: By cluster
    ax4 = fig.add_subplot(gs[1, 1])
    if "by_cluster" in dist_results:
        cd = dist_results["by_cluster"].copy()
        CLUSTER_NAMES = {
            -1: "Casual", 0: "Thriller", 1: "Action/SciFi",
            2: "Family/Anim", 3: "RomCom", 4: "Drama/Bio",
            5: "Doc/Niche",
        }
        cd["name"] = [CLUSTER_NAMES.get(int(c), f"C{int(c)}") for c in cd.index]
        cd = cd.sort_values("mean_score")

        x = np.arange(len(cd))
        w = 0.35
        ax4.bar(x - w / 2, cd["liked_pct"], w, label="Liked %", color=colors["LIKED"])
        ax4.bar(x + w / 2, cd["disliked_pct"], w, label="Disliked %", color=colors["DISLIKED"])
        ax4.set_xticks(x)
        ax4.set_xticklabels(cd["name"], rotation=30, ha="right", fontsize=9)
        ax4.set_ylabel("Percentage", fontsize=11)
        ax4.set_title("Liked vs Disliked by Cluster", fontsize=12, fontweight="bold")
        ax4.legend(fontsize=9)

    fig.suptitle("Implicit Sentiment Inference from Browsing Behavior",
                 fontsize=14, fontweight="bold", y=0.98)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n[sentiment] Saved visualization -> {output_path}")


# ============================================================================
# PHASE 7: ENGINE INTEGRATION -- SENTIMENT-WEIGHTED IMPLICIT RATINGS
# ============================================================================

def build_sentiment_ratings(sent_df):
    """Convert sentiment scores to implicit ratings for the recommendation engine.

    LIKED:    rating = 0.7 + 0.3 * normalized_score  (range 0.7-1.0)
    NEUTRAL:  rating = 0.3 + 0.2 * normalized_score  (range 0.3-0.5)
    DISLIKED: rating = 0.0 (excluded from positive signal)
    """
    df = sent_df[["user_id", "movie_id", "sentiment_score", "sentiment_label",
                   "total_duration", "n_sessions"]].copy()

    ratings = []
    for _, row in df.iterrows():
        if row["sentiment_label"] == "LIKED":
            norm = (row["sentiment_score"] - LIKED_THRESHOLD) / (1.0 - LIKED_THRESHOLD)
            r = 0.7 + 0.3 * max(0, min(1, norm))
        elif row["sentiment_label"] == "NEUTRAL":
            norm = (row["sentiment_score"] - DISLIKED_THRESHOLD) / (LIKED_THRESHOLD - DISLIKED_THRESHOLD)
            r = 0.3 + 0.2 * max(0, min(1, norm))
        else:
            r = 0.0
        ratings.append(r)

    df["sentiment_implicit_rating"] = ratings

    pos = df[df["sentiment_implicit_rating"] > 0].copy()
    pos = pos.rename(columns={"sentiment_implicit_rating": "implicit_rating"})
    print(f"[sentiment] Sentiment-based ratings: {len(pos):,} positive / "
          f"{len(df):,} total ({len(pos)/len(df)*100:.1f}%)")
    return pos[["user_id", "movie_id", "implicit_rating", "n_sessions"]]


# ============================================================================
# MAIN
# ============================================================================

def run():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("[sentiment] Loading data...", flush=True)
    df = pd.read_csv(os.path.join(OUTPUT_DIR, "cleaned_data.csv"),
                     usecols=["user_id", "movie_id", "title", "genres",
                              "duration", "datetime"])
    print(f"[sentiment] Loaded {len(df):,} events, "
          f"{df['user_id'].nunique():,} users, {df['movie_id'].nunique():,} movies")

    # Phase 1: Estimate movie durations
    print("\n[sentiment] Phase 1: Estimating movie runtimes (P90 method)...", flush=True)
    runtime_map = estimate_movie_duration(df)
    runtimes = list(runtime_map.values())
    print(f"[sentiment] Estimated runtimes: median={np.median(runtimes)/60:.0f}m, "
          f"mean={np.mean(runtimes)/60:.0f}m, "
          f"P10={np.percentile(runtimes, 10)/60:.0f}m, "
          f"P90={np.percentile(runtimes, 90)/60:.0f}m")

    # Phase 2: Build interaction features
    print("\n[sentiment] Phase 2: Building per-(user,movie) interaction features...", flush=True)
    interactions = build_user_movie_interactions(df, runtime_map)
    print(f"[sentiment] {len(interactions):,} unique (user, movie) pairs")
    print(f"  Return-to-finish detected: {interactions['has_partial_then_return'].sum():,}")
    print(f"  Returned within 24h: {interactions['returned_within_24h'].sum():,}")
    print(f"  Repeat viewers: {interactions['is_repeat_viewer'].sum():,}")

    # Phase 3: Score sentiment
    print("\n[sentiment] Phase 3: Computing sentiment scores...", flush=True)
    sent_df = compute_sentiment_scores(interactions)

    # Phase 4: Distribution analysis
    clusters_df = None
    clusters_path = os.path.join(OUTPUT_DIR, "user_clusters.csv")
    if os.path.isfile(clusters_path):
        clusters_df = pd.read_csv(clusters_path)
    dist_results = analyze_distributions(sent_df, clusters_df)

    # Phase 5: Validation
    print("\n" + "=" * 60)
    print("SENTIMENT VALIDATION")
    print("=" * 60)
    val_results = validate_sentiment(sent_df)

    # Phase 6: Visualization
    print("\n[sentiment] Phase 6: Generating visualization...", flush=True)
    plot_sentiment_distribution(sent_df, dist_results)

    # Save results
    save_cols = ["user_id", "movie_id", "title", "genres", "total_duration",
                 "n_sessions", "n_bounces", "completion_ratio",
                 "has_partial_then_return", "returned_within_24h",
                 "is_repeat_viewer", "sentiment_score", "sentiment_label"]
    sent_df[save_cols].to_csv(
        os.path.join(OUTPUT_DIR, "user_movie_sentiment.csv"), index=False
    )
    print(f"[sentiment] Saved -> outputs/user_movie_sentiment.csv ({len(sent_df):,} rows)")

    # Phase 7: Build sentiment-weighted ratings for engine comparison
    print("\n[sentiment] Phase 7: Building sentiment-weighted implicit ratings...", flush=True)
    sent_ratings = build_sentiment_ratings(sent_df)
    sent_ratings.to_csv(
        os.path.join(OUTPUT_DIR, "sentiment_implicit_ratings.csv"), index=False
    )
    print(f"[sentiment] Saved -> outputs/sentiment_implicit_ratings.csv")

    # Summary
    print("\n" + "=" * 60)
    print("SENTIMENT INFERENCE COMPLETE")
    print("=" * 60)
    print(f"  Total (user, movie) pairs: {len(sent_df):,}")
    for label in ["LIKED", "NEUTRAL", "DISLIKED"]:
        n = (sent_df["sentiment_label"] == label).sum()
        pct = n / len(sent_df) * 100
        print(f"  {label:10s}: {n:>8,} ({pct:5.1f}%)")

    return sent_df, dist_results, val_results


if __name__ == "__main__":
    run()
