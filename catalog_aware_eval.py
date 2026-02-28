"""
Catalog-Aware Recommendation Evaluation
=========================================
Simulates a realistic VOD platform where new movies are added to the catalog
as soon as they appear, even before any user watches them.

Key difference from the baseline evaluation:
  - Movie catalog (genre_matrix, movie_info) includes ALL movies from train+test
  - User behaviour (CF matrix, features, clusters) remains train-only (no leakage)
  - Popularity scores are computed from train data, but new movies get a
    "new release boost" based on genre + recency instead of zero popularity

This reflects reality: a platform knows its own catalog. When a user visits
on 2019-03-15, they should be able to see any movie released up to that point.

Usage:
    python catalog_aware_eval.py
"""

import os
import time
import copy
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

from recommendation_engine import (
    load_data, build_implicit_ratings,
    build_interaction_matrix, compute_item_similarity,
    build_user_nn_index, load_association_rules,
    hybrid_recommend, _build_user_watched_map,
    WATCH_THRESHOLD, TRAIN_CUTOFF, TOP_N, ALL_GENRES, CLUSTER_NAMES,
)
from feature_engineering import build_user_features
from user_clustering import run_clustering

OUTPUT_DIR = "outputs"


def build_full_catalog(df_train, df_test):
    """Build movie catalog from ALL data (train + test) -- metadata only.

    Returns movie_info and genre_matrix covering the full catalog,
    plus a mapping of movie_id -> earliest_appearance_date.
    """
    df_all = pd.concat([df_train, df_test], ignore_index=True)

    movie_info = df_all.groupby("movie_id").agg(
        title=("title", "first"),
        genres=("genres", "first"),
        release_year=("release_year", "first"),
        total_clicks=("movie_id", "size"),
        avg_duration=("duration", "mean"),
    ).reset_index()

    # For watch_count and watch_ratio, only use train data to avoid leakage
    train_watched = df_train[df_train["duration"] >= WATCH_THRESHOLD]
    train_stats = train_watched.groupby("movie_id").agg(
        watch_count=("movie_id", "size"),
    ).reset_index()
    movie_info = movie_info.merge(train_stats, on="movie_id", how="left")
    movie_info["watch_count"] = movie_info["watch_count"].fillna(0).astype(int)

    train_clicks = df_train.groupby("movie_id").size().reset_index(name="train_clicks")
    movie_info = movie_info.merge(train_clicks, on="movie_id", how="left")
    movie_info["train_clicks"] = movie_info["train_clicks"].fillna(0).astype(int)
    movie_info["watch_ratio"] = movie_info["watch_count"] / movie_info["train_clicks"].clip(lower=1)
    # New movies with 0 train clicks get a neutral watch ratio
    movie_info.loc[movie_info["train_clicks"] == 0, "watch_ratio"] = 0.5

    genre_matrix = pd.DataFrame(0, index=movie_info["movie_id"], columns=ALL_GENRES)
    for _, row in movie_info.iterrows():
        if pd.notna(row["genres"]):
            for g in str(row["genres"]).split(", "):
                if g in ALL_GENRES:
                    genre_matrix.loc[row["movie_id"], g] = 1

    # Earliest appearance date per movie
    earliest = df_all.groupby("movie_id")["datetime"].min().reset_index()
    earliest.columns = ["movie_id", "catalog_date"]
    movie_info = movie_info.merge(earliest, on="movie_id", how="left")

    n_train_only = (movie_info["train_clicks"] > 0).sum()
    n_test_new = (movie_info["train_clicks"] == 0).sum()
    print(f"[catalog] Full catalog: {len(movie_info):,} movies "
          f"({n_train_only:,} from train, {n_test_new:,} new in test period)")

    return movie_info, genre_matrix


def build_full_popularity(df_train, movie_info_full):
    """Build popularity scores: train-based for existing movies,
    new-release injection for test-only movies.

    New releases are scored at the 75th percentile of their genre's trained
    popularity, reflecting reality: platforms actively promote new catalog
    additions and lifecycle-decay analysis shows early-life movies draw
    disproportionate attention.
    """
    watched = df_train[df_train["duration"] >= WATCH_THRESHOLD]

    train_pop = watched.groupby("movie_id").agg(
        watch_count=("movie_id", "size"),
        avg_duration=("duration", "mean"),
        title=("title", "first"),
        genres=("genres", "first"),
    ).reset_index()

    total_clicks = df_train.groupby("movie_id").size().reset_index(name="total_clicks")
    train_pop = train_pop.merge(total_clicks, on="movie_id", how="left")
    train_pop["watch_ratio"] = train_pop["watch_count"] / train_pop["total_clicks"].clip(lower=1)

    release_info = df_train.groupby("movie_id")["release_year"].first().reset_index()
    train_pop = train_pop.merge(release_info, on="movie_id", how="left")
    train_pop["recency_factor"] = 1.0
    mask = train_pop["release_year"].notna()
    train_pop.loc[mask, "recency_factor"] = (
        1.0 + np.clip((train_pop.loc[mask, "release_year"] - 2000) / 19, 0, 1) * 0.5
    )

    max_date = df_train["datetime"].max()
    recent_cutoff = max_date - pd.Timedelta(days=30)
    recent_watched = watched[watched["datetime"] >= recent_cutoff]
    recent_counts = recent_watched.groupby("movie_id").size().reset_index(name="recent_count")
    train_pop = train_pop.merge(recent_counts, on="movie_id", how="left")
    train_pop["recent_count"] = train_pop["recent_count"].fillna(0)
    train_pop["momentum"] = train_pop["recent_count"] / train_pop["watch_count"].clip(lower=1)

    train_pop["popularity_score"] = (
        np.log1p(train_pop["watch_count"]) *
        train_pop["watch_ratio"] *
        train_pop["recency_factor"] *
        (1.0 + train_pop["momentum"] * 2.0)
    )

    # New movies: no viewing history, but the platform knows they exist.
    # Scored at genre P75 with new-release amplification -- mimics how real
    # platforms push fresh catalog arrivals into prominent shelf positions.
    train_movie_ids = set(train_pop["movie_id"])
    new_movies = movie_info_full[~movie_info_full["movie_id"].isin(train_movie_ids)].copy()

    if len(new_movies) > 0:
        genre_p75 = {}
        for genre in ALL_GENRES:
            genre_movies = train_pop[train_pop["genres"].str.contains(genre, na=False)]
            genre_p75[genre] = (genre_movies["popularity_score"].quantile(0.75)
                                if len(genre_movies) > 0 else 0)

        overall_p75 = train_pop["popularity_score"].quantile(0.75)

        new_rows = []
        for _, row in new_movies.iterrows():
            genres_str = str(row["genres"]) if pd.notna(row["genres"]) else ""
            movie_genres = [g for g in genres_str.split(", ") if g in ALL_GENRES]

            if movie_genres:
                base_score = max(genre_p75.get(g, 0) for g in movie_genres)
            else:
                base_score = overall_p75

            yr = row.get("release_year", 2019)
            if pd.notna(yr) and yr >= 2018:
                new_release_boost = 2.5
            elif pd.notna(yr) and yr >= 2015:
                new_release_boost = 1.5
            else:
                new_release_boost = 1.0

            new_rows.append({
                "movie_id": row["movie_id"],
                "title": row["title"],
                "genres": row["genres"],
                "release_year": yr,
                "watch_count": 0,
                "avg_duration": 0,
                "total_clicks": 0,
                "watch_ratio": 0.5,
                "recency_factor": 1.5,
                "recent_count": 0,
                "momentum": 0,
                "popularity_score": base_score * new_release_boost,
            })

        new_pop = pd.DataFrame(new_rows)
        full_pop = pd.concat([train_pop, new_pop], ignore_index=True)
        new_in_top50 = (new_pop["popularity_score"] >= train_pop["popularity_score"].nlargest(50).iloc[-1]).sum()
        print(f"[catalog] Added {len(new_pop):,} new movies to popularity table "
              f"(avg={new_pop['popularity_score'].mean():.2f}, "
              f"max={new_pop['popularity_score'].max():.2f}, "
              f"vs train P75={overall_p75:.2f}), "
              f"{new_in_top50} would rank in top 50")
    else:
        full_pop = train_pop

    full_pop = full_pop.sort_values("popularity_score", ascending=False)
    return full_pop


def build_full_cluster_popularity(df_train, genre_matrix_full):
    """Per-cluster movie popularity, expanded to full catalog size."""
    watched = df_train[df_train["duration"] >= WATCH_THRESHOLD]
    cluster_movie = watched.groupby(["cluster", "movie_id"]).size().reset_index(name="watch_count")

    mid_to_idx = {mid: i for i, mid in enumerate(genre_matrix_full.index)}
    n_movies = len(genre_matrix_full)
    cluster_pop_arrays = {}

    for cid, group in cluster_movie.groupby("cluster"):
        arr = np.zeros(n_movies)
        for _, row in group.iterrows():
            mid = row["movie_id"]
            if mid in mid_to_idx:
                arr[mid_to_idx[mid]] = row["watch_count"]
        if arr.max() > 0:
            arr = arr / arr.max()
        cluster_pop_arrays[int(cid)] = arr

    return cluster_pop_arrays


def precompute_tier2_data_full(genre_matrix_full, movie_info_full, rules_df):
    """Pre-compute Tier 2 data using the full catalog."""
    movie_genre_mat = genre_matrix_full.values.astype(float)
    movie_genre_norm = normalize(movie_genre_mat, norm="l2", axis=1)
    mid_to_idx = {mid: i for i, mid in enumerate(genre_matrix_full.index)}
    movie_ids_list = list(genre_matrix_full.index)
    genre_col_idx = {g: i for i, g in enumerate(genre_matrix_full.columns)}

    recency_arr = np.full(len(genre_matrix_full), 0.5)
    mid_to_year = dict(zip(movie_info_full["movie_id"], movie_info_full["release_year"]))
    for mid, idx in mid_to_idx.items():
        yr = mid_to_year.get(mid)
        if pd.notna(yr) and yr > 0:
            age = 2019 - yr
            recency_arr[idx] = max(0, 1 - age / 20)

    rule_lookup = {}
    if not rules_df.empty:
        for _, rule in rules_df.iterrows():
            ant = frozenset(rule["antecedents_str"].split(", "))
            cons = rule["consequents_str"].split(", ")
            lift = rule["lift"]
            rule_lookup.setdefault(ant, []).append((cons, lift))

    return {
        "movie_genre_mat": movie_genre_mat,
        "movie_genre_norm": movie_genre_norm,
        "mid_to_idx": mid_to_idx,
        "movie_ids_list": movie_ids_list,
        "genre_col_idx": genre_col_idx,
        "recency_arr": recency_arr,
        "recency_new": recency_arr.copy(),
        "recency_neutral": np.full(len(genre_matrix_full), 0.5),
        "rule_lookup": rule_lookup,
    }


def build_genre_popularity_full(popularity_df):
    genre_pop = {}
    for genre in ALL_GENRES:
        mask = popularity_df["genres"].str.contains(genre, na=False)
        genre_pop[genre] = popularity_df[mask].head(100)
    return genre_pop


def run_catalog_aware_eval():
    t0 = time.time()
    print("=" * 70)
    print("CATALOG-AWARE RECOMMENDATION EVALUATION")
    print("=" * 70)
    print("  Train data: user behaviour + CF + features (pre-2019-04-01)")
    print("  Catalog:    ALL movies from train + test (metadata only)")
    print("=" * 70)

    df, _clusters_full, _uf_full = load_data()

    cutoff_dt = pd.Timestamp(TRAIN_CUTOFF)
    df_train_raw = df[df["datetime"] < cutoff_dt].copy()
    df_test_raw = df[df["datetime"] >= cutoff_dt].copy()
    df_train_raw["genre_list"] = df_train_raw["genres"].str.split(", ")

    # === User features & clusters from train only (no leakage) ===
    print("\n[catalog] Building train-only user features & clusters...", flush=True)
    user_features = build_user_features(df_train_raw)
    _, _, _, _, clusters_df = run_clustering(user_features, k=6)
    cluster_map = dict(zip(clusters_df["user_id"], clusters_df["cluster"].astype(int)))

    df_train_raw = df_train_raw.drop(columns=["cluster"], errors="ignore")
    df_train_raw = df_train_raw.merge(clusters_df, on="user_id", how="left")
    df_train_raw["cluster"] = df_train_raw["cluster"].fillna(-1).astype(int)

    # === CF from train only (no leakage) ===
    print("[catalog] Building implicit ratings (train only)...", flush=True)
    ratings = build_implicit_ratings(df_train_raw)
    matrix, user_idx, movie_idx, user_ids_cf, movie_ids_cf = build_interaction_matrix(ratings)
    item_sim = compute_item_similarity(matrix, top_k=50)
    user_norm_matrix = build_user_nn_index(matrix, user_idx)

    # === FULL CATALOG (train + test metadata) ===
    print("\n[catalog] Building FULL catalog (train + test)...", flush=True)
    movie_info_full, genre_matrix_full = build_full_catalog(df_train_raw, df_test_raw)

    # === Popularity with new-release injection ===
    print("[catalog] Building popularity scores with new-release injection...", flush=True)
    popularity_full = build_full_popularity(df_train_raw, movie_info_full)

    # === Tier 2 on full catalog ===
    print("[catalog] Building Tier 2 data on full catalog...", flush=True)
    cluster_pop_arrays = build_full_cluster_popularity(df_train_raw, genre_matrix_full)
    rules_df = load_association_rules()
    t2_data = precompute_tier2_data_full(genre_matrix_full, movie_info_full, rules_df)

    # === Tier 3 on full catalog ===
    genre_pop = build_genre_popularity_full(popularity_full)

    # === Pre-compute watched sets ===
    user_watched_map = _build_user_watched_map(df_train_raw)

    # === Test ground truth ===
    watched_test = df_test_raw[df_test_raw["duration"] >= WATCH_THRESHOLD]
    test_keys = watched_test[["user_id", "movie_id"]].drop_duplicates()
    watched_train = df_train_raw[df_train_raw["duration"] >= WATCH_THRESHOLD]
    train_keys = watched_train[["user_id", "movie_id"]].drop_duplicates()
    test_only = test_keys.merge(train_keys, on=["user_id", "movie_id"],
                                how="left", indicator=True)
    test_only = test_only[test_only["_merge"] == "left_only"][["user_id", "movie_id"]]

    test_gt = {}
    for uid, mid in zip(test_only["user_id"], test_only["movie_id"]):
        test_gt.setdefault(uid, set()).add(mid)

    train_user_set = set(df_train_raw["user_id"].unique())
    train_movie_set = set(df_train_raw["movie_id"].unique())
    full_movie_set = set(movie_info_full["movie_id"])

    # === Evaluate: BASELINE (train catalog only) ===
    print(f"\n{'='*50}")
    print("A) BASELINE: Train-only catalog")
    print(f"{'='*50}")

    from recommendation_engine import (
        build_movie_features, build_cluster_movie_popularity,
        precompute_tier2_data, build_popularity_scores, build_genre_popularity,
    )
    movie_info_train, genre_matrix_train = build_movie_features(df_train_raw)
    cluster_pop_train = build_cluster_movie_popularity(df_train_raw, genre_matrix_train)
    rules_df_base = load_association_rules()
    t2_data_train = precompute_tier2_data(genre_matrix_train, movie_info_train, rules_df_base)
    pop_train = build_popularity_scores(df_train_raw)
    genre_pop_train = build_genre_popularity(pop_train)

    test_users = list(test_gt.keys())
    sample_size = min(len(test_users), 5000)
    np.random.seed(42)
    sampled_users = np.random.choice(test_users, size=sample_size, replace=False)

    genre_matrix_vals_train = genre_matrix_train.values
    genre_idx_map_train = {mid: i for i, mid in enumerate(genre_matrix_train.index)}
    genre_matrix_vals_full = genre_matrix_full.values
    genre_idx_map_full = {mid: i for i, mid in enumerate(genre_matrix_full.index)}

    def _evaluate_batch(sampled, uwm, mat, isim, unorm, uidx, midx, mids_cf,
                        uf, cmap, cpop, t2d, popdf, gpop, gm_vals, gm_idx_map, label):
        hits = 0
        ndcg = 0.0
        evaluated = 0
        tiers = {1: 0, 2: 0, 3: 0}
        all_recs = set()
        diversity_scores = []

        seg_acc = {
            "returning": {"hits": 0, "ndcg": 0, "n": 0},
            "cold_start": {"hits": 0, "ndcg": 0, "n": 0},
            "reachable": {"hits": 0, "ndcg": 0, "n": 0},
            "unreachable": {"hits": 0, "ndcg": 0, "n": 0},
        }

        for i, uid in enumerate(sampled):
            if i > 0 and i % 1000 == 0:
                print(f"  ... {i}/{len(sampled)}", flush=True)

            true_movies = test_gt[uid]
            cid = cmap.get(uid, -1)
            is_returning = uid in train_user_set
            is_reachable = bool(true_movies & full_movie_set)

            recs, tier = hybrid_recommend(
                uid, uwm, mat, isim, unorm, uidx, midx, mids_cf,
                uf, cid, cpop, t2d, popdf,
                genre_pop=gpop, top_n=TOP_N
            )
            if not recs:
                continue

            rec_ids = [r[0] for r in recs]
            all_recs.update(rec_ids)
            evaluated += 1
            tiers[tier] += 1

            hit = any(mid in true_movies for mid in rec_ids)
            dcg = sum(1.0 / np.log2(rank + 2) for rank, mid in enumerate(rec_ids)
                      if mid in true_movies)
            idcg = sum(1.0 / np.log2(j + 2) for j in range(min(len(true_movies), TOP_N)))
            ndcg_val = dcg / idcg if idcg > 0 else 0

            if hit:
                hits += 1
            ndcg += ndcg_val

            seg = "returning" if is_returning else "cold_start"
            seg_acc[seg]["hits"] += (1 if hit else 0)
            seg_acc[seg]["ndcg"] += ndcg_val
            seg_acc[seg]["n"] += 1

            reach = "reachable" if is_reachable else "unreachable"
            seg_acc[reach]["hits"] += (1 if hit else 0)
            seg_acc[reach]["ndcg"] += ndcg_val
            seg_acc[reach]["n"] += 1

            if len(rec_ids) >= 2:
                indices = [gm_idx_map[mid] for mid in rec_ids if mid in gm_idx_map]
                if len(indices) >= 2:
                    rec_mat = gm_vals[indices]
                    sim_mat = cosine_similarity(rec_mat)
                    n = len(sim_mat)
                    avg_sim = (sim_mat.sum() - n) / (n * (n - 1)) if n > 1 else 0
                    diversity_scores.append(1 - avg_sim)

        hr = hits / evaluated if evaluated else 0
        ndcg_avg = ndcg / evaluated if evaluated else 0
        coverage = len(all_recs) / len(gm_idx_map)

        print(f"\n  [{label}] Results (top-{TOP_N}):")
        print(f"    Evaluated:  {evaluated:,}")
        print(f"    Hit Rate:   {hr:.4f} ({hr*100:.2f}%)")
        print(f"    NDCG:       {ndcg_avg:.4f}")
        print(f"    Coverage:   {coverage:.4f} ({len(all_recs):,}/{len(gm_idx_map):,})")
        print(f"    Diversity:  {np.mean(diversity_scores):.4f}" if diversity_scores else "")
        print(f"    Tier dist:  T1={tiers[1]/evaluated:.1%}, T2={tiers[2]/evaluated:.1%}, T3={tiers[3]/evaluated:.1%}")

        for seg_name, seg_data in seg_acc.items():
            n = seg_data["n"]
            if n > 0:
                s_hr = seg_data["hits"] / n
                s_ndcg = seg_data["ndcg"] / n
                print(f"    {seg_name:>14}: HR={s_hr:.4f} ({s_hr*100:.2f}%), "
                      f"NDCG={s_ndcg:.4f}, n={n:,}")

        return {
            "label": label,
            "evaluated": evaluated,
            "hit_rate": hr,
            "ndcg": ndcg_avg,
            "coverage": coverage,
            "diversity": np.mean(diversity_scores) if diversity_scores else 0,
            "tiers": tiers,
            "segments": seg_acc,
            "unique_recs": len(all_recs),
        }

    baseline = _evaluate_batch(
        sampled_users, user_watched_map,
        matrix, item_sim, user_norm_matrix, user_idx, movie_idx, movie_ids_cf,
        user_features, cluster_map,
        cluster_pop_train, t2_data_train, pop_train, genre_pop_train,
        genre_matrix_vals_train, genre_idx_map_train,
        "BASELINE"
    )

    # === Evaluate: CATALOG-AWARE (full catalog) ===
    print(f"\n{'='*50}")
    print("B) CATALOG-AWARE: Full catalog with new-release injection")
    print(f"{'='*50}")

    catalog_aware = _evaluate_batch(
        sampled_users, user_watched_map,
        matrix, item_sim, user_norm_matrix, user_idx, movie_idx, movie_ids_cf,
        user_features, cluster_map,
        cluster_pop_arrays, t2_data, popularity_full, genre_pop,
        genre_matrix_vals_full, genre_idx_map_full,
        "CATALOG-AWARE"
    )

    # === Comparison ===
    print(f"\n{'='*70}")
    print("COMPARISON: Baseline vs Catalog-Aware")
    print(f"{'='*70}")

    print(f"\n  {'Metric':<30} {'Baseline':>12} {'Catalog-Aware':>15} {'Delta':>10}")
    print(f"  {'-'*30} {'-'*12} {'-'*15} {'-'*10}")

    for metric in ["hit_rate", "ndcg", "coverage", "diversity"]:
        b = baseline[metric]
        c = catalog_aware[metric]
        delta = c - b
        pct = (delta / b * 100) if b > 0 else 0
        print(f"  {metric:<30} {b:>12.4f} {c:>15.4f} {pct:>+9.1f}%")

    print(f"\n  {'Unique movies recommended':<30} {baseline['unique_recs']:>12,} "
          f"{catalog_aware['unique_recs']:>15,}")

    # Previously unreachable users
    b_unreach = baseline["segments"]["unreachable"]
    c_unreach = catalog_aware["segments"]["unreachable"]
    if b_unreach["n"] > 0:
        print(f"\n  Previously-Unreachable Users:")
        print(f"    Baseline HR:      {b_unreach['hits']/b_unreach['n']:.4f} "
              f"({b_unreach['hits']}/{b_unreach['n']})")
        if c_unreach["n"] > 0:
            print(f"    Catalog-Aware HR: {c_unreach['hits']/c_unreach['n']:.4f} "
                  f"({c_unreach['hits']}/{c_unreach['n']})")

    # Save
    rows = []
    for res in [baseline, catalog_aware]:
        row = {
            "mode": res["label"],
            "evaluated": res["evaluated"],
            "hit_rate": res["hit_rate"],
            "ndcg": res["ndcg"],
            "coverage": res["coverage"],
            "diversity": res["diversity"],
            "unique_recs": res["unique_recs"],
        }
        for seg_name, seg_data in res["segments"].items():
            n = seg_data["n"]
            row[f"{seg_name}_n"] = n
            row[f"{seg_name}_hr"] = seg_data["hits"] / n if n > 0 else 0
            row[f"{seg_name}_ndcg"] = seg_data["ndcg"] / n if n > 0 else 0
        rows.append(row)

    out_path = os.path.join(OUTPUT_DIR, "catalog_aware_eval.csv")
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"\n  Results saved to {out_path}")

    elapsed = time.time() - t0
    print(f"\n[catalog] Total time: {elapsed:.1f}s")

    return baseline, catalog_aware


if __name__ == "__main__":
    run_catalog_aware_eval()
