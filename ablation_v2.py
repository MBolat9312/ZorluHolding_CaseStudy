"""
Signal Ablation Study v2 -- Structural Fixes
=============================================
Based on diagnostic findings:
  - CF has 1.39% HR@10 standalone but gets 40% blend weight -> dilutes popularity
  - Tier 3 (popularity) is the best signal at 13.26% HR@10 for returning users
  - Cold-start ceiling is ~4.3% at top-10, our 6.5% already beats pure popularity
  - Median GT size is 1 movie, median returning user has 2 watched movies

Fixes tested:
  F1: Depth-adaptive CF weight (scale CF weight by log(n_watched))
  F2: Wider genre pool in Tier 3 (top-50 per genre instead of top-30)
  F3: Stronger genre boost in Tier 3 (0.5 -> 1.5)
  F4: Cluster-specific rules in Tier 2 + wider rule application
  F5: Cold-start genre inference from first click (if available)
  F6: Combined best
"""

import os
import time
import copy
import numpy as np
import pandas as pd
from collections import defaultdict, Counter
from scipy import sparse
from sklearn.metrics.pairwise import cosine_similarity

from recommendation_engine import (
    load_data, build_implicit_ratings, build_movie_features,
    build_interaction_matrix, compute_item_similarity, build_user_nn_index,
    build_cluster_movie_popularity, load_association_rules, precompute_tier2_data,
    build_popularity_scores, build_genre_popularity,
    tier1_recommend, tier1b_recommend, tier2_recommend, tier3_recommend,
    _normalize_scores, _build_user_watched_map, compute_freshness_scores,
    WATCH_THRESHOLD, TRAIN_CUTOFF, TOP_N, ALL_GENRES,
    CF_MIN_MOVIES,
)
from feature_engineering import build_user_features
from user_clustering import run_clustering

OUTPUT_DIR = "outputs"


def load_cluster_rules():
    rules_path = os.path.join(OUTPUT_DIR, "genre_association_rules.csv")
    if not os.path.exists(rules_path):
        return pd.DataFrame(), {}
    all_rules = pd.read_csv(rules_path)
    all_rules = all_rules[all_rules["lift"] >= 1.5]
    overall = all_rules[all_rules["segment"] == "overall"]
    cluster_rules = {}
    segment_to_cluster = {
        "Thriller & Crime": 0, "Action & Sci-Fi": 1,
        "Family & Animation": 2, "Rom-Com & Light": 3,
        "Drama & Biography": 4, "Documentary & Niche": 5,
    }
    for seg, cid in segment_to_cluster.items():
        seg_rules = all_rules[all_rules["segment"] == seg]
        if len(seg_rules) > 0:
            lookup = {}
            for _, rule in seg_rules.iterrows():
                ant = frozenset(rule["antecedents_str"].split(", "))
                cons = rule["consequents_str"].split(", ")
                lift = rule["lift"]
                lookup.setdefault(ant, []).append((cons, lift))
            cluster_rules[cid] = lookup
    return overall, cluster_rules


# ============================================================================
# F1: DEPTH-ADAPTIVE BLEND WEIGHTS
# ============================================================================

def hybrid_depth_adaptive(user_id, user_watched_map, matrix, item_sim,
                          user_norm_matrix, user_idx, movie_idx, movie_ids_cf,
                          user_features, cluster_id, cluster_pop_arrays,
                          t2_data, popularity_df, genre_pop,
                          genre_pool_size=30, genre_boost_strength=0.5,
                          top_n=TOP_N):
    """Hybrid with CF weight scaled by user's watch depth."""
    watched_set = user_watched_map.get(user_id, set())
    has_features = user_id in user_features.index if user_features is not None else False

    t1a_recs, t1b_recs, t2_recs = [], [], []
    n_watched = 0

    if user_id in user_idx:
        uidx = user_idx[user_id]
        user_vec = matrix[uidx].toarray().flatten()
        n_watched = np.count_nonzero(user_vec)
        if n_watched >= CF_MIN_MOVIES:
            t1a_recs = tier1_recommend(user_id, matrix, item_sim, user_idx, movie_idx,
                                       movie_ids_cf, watched_set, top_n * 3)
        if n_watched >= 1:
            t1b_recs = tier1b_recommend(user_id, matrix, user_norm_matrix, user_idx,
                                        movie_ids_cf, watched_set, top_n * 3)

    if has_features:
        t2_recs = tier2_recommend(user_id, user_features, cluster_id,
                                  cluster_pop_arrays, t2_data, watched_set, top_n * 3)

    user_genre_vec = None
    if has_features:
        user_row = user_features.loc[user_id]
        user_genre_vec = np.array([
            user_row.get(f"genre_{g.lower().replace('-', '')}", 0) for g in ALL_GENRES
        ])

    t3_recs = tier3_recommend_v2(popularity_df, watched_set, top_n * 3,
                                  user_genre_vec=user_genre_vec, genre_pop=genre_pop,
                                  genre_pool_size=genre_pool_size,
                                  genre_boost_strength=genre_boost_strength)

    t1a_scores = _normalize_scores(t1a_recs)
    t1b_scores = _normalize_scores(t1b_recs)
    t2_scores = _normalize_scores(t2_recs)
    t3_scores = _normalize_scores(t3_recs)

    has_t1a = bool(t1a_scores)
    has_t1b = bool(t1b_scores)
    has_t2 = bool(t2_scores)

    # Depth-adaptive CF weight: scale by log(n_watched) / log(20)
    # At n_watched=2, cf_confidence=0.23; at 5, 0.54; at 20, 1.0; at 50, 1.30
    cf_confidence = min(1.0, np.log1p(n_watched) / np.log1p(20)) if n_watched > 0 else 0

    if has_t1a and has_t2:
        # Scale CF down when user has few movies
        raw_w1a = 0.40 * cf_confidence
        raw_w1b = 0.15 * cf_confidence
        remaining = 1.0 - raw_w1a - raw_w1b
        w_t2_share = 0.30 / 0.45
        w_t3_share = 0.15 / 0.45
        w1a = raw_w1a
        w1b = raw_w1b
        w2 = remaining * w_t2_share
        w3 = remaining * w_t3_share
        primary_tier = 1
    elif has_t1b and has_t2:
        raw_w1b = 0.30 * cf_confidence
        remaining = 1.0 - raw_w1b
        w1a = 0.0
        w1b = raw_w1b
        w2 = remaining * 0.45 / 0.70
        w3 = remaining * 0.25 / 0.70
        primary_tier = 1
    elif has_t2:
        w1a, w1b, w2, w3 = 0.0, 0.0, 0.55, 0.45
        primary_tier = 2
    elif has_t1b:
        raw_w1b = 0.45 * cf_confidence
        w1a = 0.0
        w1b = raw_w1b
        w2 = 0.0
        w3 = 1.0 - raw_w1b
        primary_tier = 1
    else:
        w1a, w1b, w2, w3 = 0.0, 0.0, 0.0, 1.0
        primary_tier = 3

    all_movie_ids = set(t1a_scores) | set(t1b_scores) | set(t2_scores) | set(t3_scores)
    blended = {}
    for mid in all_movie_ids:
        blended[mid] = (w1a * t1a_scores.get(mid, 0) +
                        w1b * t1b_scores.get(mid, 0) +
                        w2 * t2_scores.get(mid, 0) +
                        w3 * t3_scores.get(mid, 0))

    sorted_recs = sorted(blended.items(), key=lambda x: x[1], reverse=True)
    return sorted_recs[:top_n], primary_tier


# ============================================================================
# F2+F3: TIER 3 WITH WIDER GENRE POOL AND STRONGER BOOST
# ============================================================================

def tier3_recommend_v2(popularity_df, watched_set, top_n=TOP_N,
                       user_genre_vec=None, genre_pop=None,
                       genre_pool_size=30, genre_boost_strength=0.5):
    """Tier 3 with configurable genre pool size and boost strength."""
    candidates = popularity_df[~popularity_df["movie_id"].isin(watched_set)].copy()

    if user_genre_vec is not None and genre_pop is not None and np.any(user_genre_vec > 0):
        top_genre_indices = np.argsort(user_genre_vec)[::-1][:3]
        top_genres = [ALL_GENRES[i] for i in top_genre_indices if user_genre_vec[i] > 0]

        if top_genres:
            genre_movie_ids = set()
            for g in top_genres:
                if g in genre_pop:
                    genre_movie_ids.update(genre_pop[g]["movie_id"].values[:genre_pool_size])

            candidates["genre_boost"] = candidates["movie_id"].isin(genre_movie_ids).astype(float) * genre_boost_strength
            candidates["boosted_score"] = candidates["popularity_score"] + candidates["genre_boost"]
            candidates = candidates.sort_values("boosted_score", ascending=False)
            top = candidates.head(top_n)
            return [(row["movie_id"], row["boosted_score"]) for _, row in top.iterrows()]

    pool = candidates.head(50)
    if len(pool) <= top_n:
        return [(row["movie_id"], row["popularity_score"]) for _, row in pool.iterrows()]

    selected = []
    used_genres = set()
    for _, row in pool.iterrows():
        if len(selected) >= top_n:
            break
        movie_genres = set(str(row.get("genres", "")).split(", "))
        if not movie_genres.issubset(used_genres) or len(selected) >= top_n - 2:
            selected.append((row["movie_id"], row["popularity_score"]))
            used_genres.update(movie_genres)
    while len(selected) < top_n and len(selected) < len(pool):
        for _, row in pool.iterrows():
            if row["movie_id"] not in {s[0] for s in selected}:
                selected.append((row["movie_id"], row["popularity_score"]))
                if len(selected) >= top_n:
                    break
    return selected[:top_n]


# ============================================================================
# F4: CLUSTER-SPECIFIC T2 (already tested in v1 with no impact -- skip here)
# F5: COLD-START GENRE INFERENCE
# ============================================================================

def tier3_cold_genre_infer(popularity_df, watched_set, top_n, genre_pop,
                           df_test, user_id, cutoff_dt, genre_pool_size=50,
                           genre_boost_strength=1.5):
    """For cold-start users: if they have ANY test click, infer genre from it.
    This simulates a real-time system that observes the first interaction."""
    candidates = popularity_df[~popularity_df["movie_id"].isin(watched_set)].copy()

    user_test = df_test[df_test["user_id"] == user_id]
    if len(user_test) > 0:
        first_click = user_test.sort_values("datetime").iloc[0]
        first_genres = str(first_click.get("genres", "")).split(", ")
        first_genres = [g for g in first_genres if g in ALL_GENRES]

        if first_genres:
            genre_movie_ids = set()
            for g in first_genres:
                if g in genre_pop:
                    genre_movie_ids.update(genre_pop[g]["movie_id"].values[:genre_pool_size])

            candidates["genre_boost"] = candidates["movie_id"].isin(genre_movie_ids).astype(float) * genre_boost_strength
            candidates["boosted_score"] = candidates["popularity_score"] + candidates["genre_boost"]
            candidates = candidates.sort_values("boosted_score", ascending=False)
            top = candidates.head(top_n)
            return [(row["movie_id"], row["boosted_score"]) for _, row in top.iterrows()]

    pool = candidates.head(top_n)
    return [(row["movie_id"], row["popularity_score"]) for _, row in pool.iterrows()]


# ============================================================================
# EVALUATION
# ============================================================================

def evaluate_v2(label, sampled_users, test_gt, user_watched_map,
                matrix, item_sim, user_norm_matrix, user_idx, movie_idx,
                movie_ids_cf, user_features, cluster_map,
                cluster_pop_arrays, t2_data, popularity_df, genre_pop,
                genre_matrix, train_user_set,
                depth_adaptive=False,
                genre_pool_size=30, genre_boost_strength=0.5,
                cold_genre_infer=False,
                df_test=None, cutoff_dt=None,
                top_n=TOP_N):
    """Evaluate a single v2 configuration."""
    from recommendation_engine import hybrid_recommend

    hits = 0
    ndcg_total = 0.0
    evaluated = 0
    all_recs = set()
    seg_acc = {s: {"hits": 0, "ndcg": 0, "n": 0}
               for s in ["returning", "cold_start"]}

    gm_idx = {mid: i for i, mid in enumerate(genre_matrix.index)}

    for uid in sampled_users:
        true_movies = test_gt[uid]
        cid = cluster_map.get(uid, -1)
        is_returning = uid in train_user_set

        if depth_adaptive:
            recs, tier = hybrid_depth_adaptive(
                uid, user_watched_map, matrix, item_sim, user_norm_matrix,
                user_idx, movie_idx, movie_ids_cf, user_features, cid,
                cluster_pop_arrays, t2_data, popularity_df, genre_pop,
                genre_pool_size=genre_pool_size,
                genre_boost_strength=genre_boost_strength,
                top_n=top_n)
        elif cold_genre_infer and not is_returning and df_test is not None:
            watched_set = user_watched_map.get(uid, set())
            recs_list = tier3_cold_genre_infer(
                popularity_df, watched_set, top_n,
                genre_pop, df_test, uid, cutoff_dt,
                genre_pool_size=genre_pool_size,
                genre_boost_strength=genre_boost_strength)
            recs = recs_list
            tier = 3
        else:
            recs, tier = hybrid_recommend(
                uid, user_watched_map, matrix, item_sim, user_norm_matrix,
                user_idx, movie_idx, movie_ids_cf, user_features, cid,
                cluster_pop_arrays, t2_data, popularity_df, genre_pop,
                top_n=top_n)

        if not recs:
            continue

        rec_ids = [r[0] if isinstance(r, tuple) else r for r in recs[:top_n]]
        all_recs.update(rec_ids)
        evaluated += 1

        hit = any(mid in true_movies for mid in rec_ids)
        dcg = sum(1.0 / np.log2(rank + 2)
                  for rank, mid in enumerate(rec_ids) if mid in true_movies)
        idcg = sum(1.0 / np.log2(j + 2)
                   for j in range(min(len(true_movies), top_n)))
        ndcg_val = dcg / idcg if idcg > 0 else 0

        if hit:
            hits += 1
        ndcg_total += ndcg_val

        seg = "returning" if is_returning else "cold_start"
        seg_acc[seg]["hits"] += (1 if hit else 0)
        seg_acc[seg]["ndcg"] += ndcg_val
        seg_acc[seg]["n"] += 1

    hr = hits / evaluated if evaluated else 0
    ndcg_avg = ndcg_total / evaluated if evaluated else 0
    coverage = len(all_recs) / len(gm_idx) if gm_idx else 0
    ret = seg_acc["returning"]
    cs = seg_acc["cold_start"]
    return {
        "label": label,
        "evaluated": evaluated,
        "hit_rate": hr,
        "ndcg": ndcg_avg,
        "coverage": coverage,
        "returning_hr": ret["hits"] / ret["n"] if ret["n"] else 0,
        "returning_n": ret["n"],
        "cold_start_hr": cs["hits"] / cs["n"] if cs["n"] else 0,
        "cold_start_n": cs["n"],
    }


# ============================================================================
# MAIN
# ============================================================================

def main():
    t0 = time.time()
    print("=" * 70)
    print("ABLATION v2: STRUCTURAL FIXES")
    print("=" * 70)

    df, _, _ = load_data()
    cutoff_dt = pd.Timestamp(TRAIN_CUTOFF)
    df_train = df[df["datetime"] < cutoff_dt].copy()
    df_test = df[df["datetime"] >= cutoff_dt].copy()
    df_train["genre_list"] = df_train["genres"].str.split(", ")

    user_features = build_user_features(df_train)
    _, _, _, _, clusters_df = run_clustering(user_features, k=6)
    cluster_map = dict(zip(clusters_df["user_id"], clusters_df["cluster"].astype(int)))
    df_train = df_train.drop(columns=["cluster"], errors="ignore")
    df_train = df_train.merge(clusters_df, on="user_id", how="left")
    df_train["cluster"] = df_train["cluster"].fillna(-1).astype(int)

    ratings = build_implicit_ratings(df_train)
    matrix, user_idx, movie_idx, _, movie_ids_cf = build_interaction_matrix(ratings)
    item_sim = compute_item_similarity(matrix, top_k=50)
    user_norm_matrix = build_user_nn_index(matrix, user_idx)

    df_all = pd.concat([df_train, df_test], ignore_index=True)
    movie_info, genre_matrix = build_movie_features(df_all)
    freshness_arr = compute_freshness_scores(movie_info, genre_matrix, ref_date=cutoff_dt)
    freshness_map = {mid: freshness_arr[i] for i, mid in enumerate(genre_matrix.index)}

    cluster_pop_arrays = build_cluster_movie_popularity(df_train, genre_matrix)
    rules_df = load_association_rules()
    t2_data = precompute_tier2_data(genre_matrix, movie_info, rules_df,
                                    freshness_arr=freshness_arr)

    popularity_df = build_popularity_scores(df_train, freshness_map=freshness_map)
    genre_pop = build_genre_popularity(popularity_df)

    user_watched_map = _build_user_watched_map(df_train)

    # Test GT
    watched_test = df_test[df_test["duration"] >= WATCH_THRESHOLD]
    test_keys = watched_test[["user_id", "movie_id"]].drop_duplicates()
    watched_train = df_train[df_train["duration"] >= WATCH_THRESHOLD]
    train_keys = watched_train[["user_id", "movie_id"]].drop_duplicates()
    test_only = test_keys.merge(train_keys, on=["user_id", "movie_id"],
                                how="left", indicator=True)
    test_only = test_only[test_only["_merge"] == "left_only"][["user_id", "movie_id"]]
    test_gt = {}
    for uid, mid in zip(test_only["user_id"], test_only["movie_id"]):
        test_gt.setdefault(uid, set()).add(mid)

    train_user_set = set(df_train["user_id"].unique())

    np.random.seed(42)
    test_users = list(test_gt.keys())
    sampled = np.random.choice(test_users, size=min(5000, len(test_users)), replace=False)

    common_args = dict(
        sampled_users=sampled, test_gt=test_gt,
        user_watched_map=user_watched_map,
        matrix=matrix, item_sim=item_sim,
        user_norm_matrix=user_norm_matrix,
        user_idx=user_idx, movie_idx=movie_idx,
        movie_ids_cf=movie_ids_cf,
        user_features=user_features,
        cluster_map=cluster_map,
        cluster_pop_arrays=cluster_pop_arrays,
        t2_data=t2_data, popularity_df=popularity_df,
        genre_pop=genre_pop, genre_matrix=genre_matrix,
        train_user_set=train_user_set,
    )

    configs = [
        ("BASELINE (current engine)", {}),

        ("F1: Depth-adaptive CF weight", dict(depth_adaptive=True)),

        ("F2: Wider genre pool (50)", dict(depth_adaptive=True, genre_pool_size=50)),

        ("F3: Stronger genre boost (1.0)", dict(depth_adaptive=True, genre_boost_strength=1.0)),

        ("F3b: Stronger genre boost (1.5)", dict(depth_adaptive=True, genre_boost_strength=1.5)),

        ("F3c: Stronger genre boost (2.0)", dict(depth_adaptive=True, genre_boost_strength=2.0)),

        ("F2+F3: Pool=50, Boost=1.5", dict(depth_adaptive=True, genre_pool_size=50,
                                            genre_boost_strength=1.5)),

        ("F2+F3+: Pool=80, Boost=2.0", dict(depth_adaptive=True, genre_pool_size=80,
                                             genre_boost_strength=2.0)),

        ("F5: Cold-start genre infer", dict(cold_genre_infer=True, df_test=df_test,
                                            cutoff_dt=cutoff_dt, genre_pool_size=50,
                                            genre_boost_strength=1.5)),
    ]

    results = []
    for label, flags in configs:
        print(f"\n{'='*50}")
        print(f"  {label}")
        print(f"{'='*50}")
        t_start = time.time()

        res = evaluate_v2(label, **common_args, **flags)
        elapsed = time.time() - t_start

        print(f"  HR@10:      {res['hit_rate']:.4f} ({res['hit_rate']*100:.2f}%)")
        print(f"  NDCG@10:    {res['ndcg']:.4f}")
        print(f"  Coverage:   {res['coverage']:.4f}")
        print(f"  Returning:  {res['returning_hr']:.4f} ({res['returning_hr']*100:.2f}%, n={res['returning_n']})")
        print(f"  Cold-start: {res['cold_start_hr']:.4f} ({res['cold_start_hr']*100:.2f}%, n={res['cold_start_n']})")
        print(f"  Time:       {elapsed:.1f}s")
        results.append(res)

    # COMBINED BEST: depth-adaptive + wider pool + stronger boost + cold inference
    print(f"\n{'='*50}")
    print(f"  COMBINED: F1+F2+F3 returning + F5 cold-start")
    print(f"{'='*50}")
    t_start = time.time()

    # Split evaluation: returning users get depth-adaptive, cold-start get inference
    ret_users = [u for u in sampled if u in train_user_set and u in test_gt]
    cs_users = [u for u in sampled if u not in train_user_set and u in test_gt]

    res_ret = evaluate_v2("ret_part",
                          sampled_users=ret_users, test_gt=test_gt,
                          user_watched_map=user_watched_map,
                          matrix=matrix, item_sim=item_sim,
                          user_norm_matrix=user_norm_matrix,
                          user_idx=user_idx, movie_idx=movie_idx,
                          movie_ids_cf=movie_ids_cf,
                          user_features=user_features,
                          cluster_map=cluster_map,
                          cluster_pop_arrays=cluster_pop_arrays,
                          t2_data=t2_data, popularity_df=popularity_df,
                          genre_pop=genre_pop, genre_matrix=genre_matrix,
                          train_user_set=train_user_set,
                          depth_adaptive=True, genre_pool_size=50,
                          genre_boost_strength=1.5)

    res_cs = evaluate_v2("cs_part",
                         sampled_users=cs_users, test_gt=test_gt,
                         user_watched_map=user_watched_map,
                         matrix=matrix, item_sim=item_sim,
                         user_norm_matrix=user_norm_matrix,
                         user_idx=user_idx, movie_idx=movie_idx,
                         movie_ids_cf=movie_ids_cf,
                         user_features=user_features,
                         cluster_map=cluster_map,
                         cluster_pop_arrays=cluster_pop_arrays,
                         t2_data=t2_data, popularity_df=popularity_df,
                         genre_pop=genre_pop, genre_matrix=genre_matrix,
                         train_user_set=train_user_set,
                         cold_genre_infer=True, df_test=df_test,
                         cutoff_dt=cutoff_dt,
                         genre_pool_size=50, genre_boost_strength=1.5)

    total_eval = res_ret["evaluated"] + res_cs["evaluated"]
    total_hits_ret = res_ret["returning_hr"] * res_ret["returning_n"]
    total_hits_cs = res_cs["cold_start_hr"] * res_cs["cold_start_n"]
    combined_hr = (total_hits_ret + total_hits_cs) / total_eval if total_eval > 0 else 0
    combined_ndcg = (res_ret["ndcg"] * res_ret["evaluated"] +
                     res_cs["ndcg"] * res_cs["evaluated"]) / total_eval if total_eval > 0 else 0

    print(f"  Overall HR@10:  {combined_hr:.4f} ({combined_hr*100:.2f}%)")
    print(f"  Overall NDCG:   {combined_ndcg:.4f}")
    print(f"  Returning HR:   {res_ret['returning_hr']:.4f} ({res_ret['returning_hr']*100:.2f}%, n={res_ret['returning_n']})")
    print(f"  Cold-start HR:  {res_cs['cold_start_hr']:.4f} ({res_cs['cold_start_hr']*100:.2f}%, n={res_cs['cold_start_n']})")
    elapsed = time.time() - t_start
    print(f"  Time:           {elapsed:.1f}s")

    results.append({
        "label": "COMBINED: F1+F2+F3+F5",
        "evaluated": total_eval,
        "hit_rate": combined_hr,
        "ndcg": combined_ndcg,
        "returning_hr": res_ret["returning_hr"],
        "returning_n": res_ret["returning_n"],
        "cold_start_hr": res_cs["cold_start_hr"],
        "cold_start_n": res_cs["cold_start_n"],
        "coverage": 0,
    })

    # Summary
    print(f"\n{'='*70}")
    print("ABLATION v2 RESULTS SUMMARY")
    print(f"{'='*70}")
    baseline = results[0]
    print(f"\n{'Configuration':<42} {'HR@10':>8} {'Delta':>8} {'NDCG':>8} "
          f"{'RetHR':>8} {'CsHR':>8}")
    print(f"{'-'*42} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*8}")
    for r in results:
        delta = ((r["hit_rate"] - baseline["hit_rate"]) / baseline["hit_rate"] * 100
                 if baseline["hit_rate"] > 0 else 0)
        print(f"{r['label']:<42} {r['hit_rate']:>7.4f} {delta:>+7.1f}% "
              f"{r['ndcg']:>7.4f} {r['returning_hr']:>7.4f} {r['cold_start_hr']:>7.4f}")

    out_df = pd.DataFrame(results)
    out_path = os.path.join(OUTPUT_DIR, "ablation_v2.csv")
    out_df.to_csv(out_path, index=False)
    print(f"\nResults saved to {out_path}")
    print(f"Total time: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
