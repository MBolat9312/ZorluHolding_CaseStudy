"""
Bottom-Up Recommendation Analysis
===================================
For every test user: what did they actually watch, what did we recommend,
where did their actual choice rank in our list (if at all), and what
patterns emerge from the misses?

Outputs:
  - Per-user detail CSV
  - Aggregate diagnostics printed to console
"""

import os
import sys
import time
import numpy as np
import pandas as pd
from collections import Counter, defaultdict

from recommendation_engine import (
    load_data, build_implicit_ratings, build_movie_features,
    build_interaction_matrix, compute_item_similarity, build_user_nn_index,
    build_cluster_movie_popularity, load_association_rules, precompute_tier2_data,
    build_popularity_scores, build_genre_popularity, learn_genre_carry_ratios,
    hybrid_recommend, _build_user_watched_map, compute_freshness_scores,
    WATCH_THRESHOLD, TRAIN_CUTOFF, TOP_N, ALL_GENRES,
)
from feature_engineering import build_user_features
from user_clustering import run_clustering

OUTPUT_DIR = "outputs"


def main():
    t0 = time.time()
    print("=" * 70)
    print("BOTTOM-UP ANALYSIS: What do users actually watch vs what we recommend?")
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

    cluster_pop_arrays = build_cluster_movie_popularity(df_train, genre_matrix,
                                                        freshness_arr=freshness_arr)
    rules_df = load_association_rules()
    t2_data = precompute_tier2_data(genre_matrix, movie_info, rules_df,
                                    freshness_arr=freshness_arr)
    genre_carry = learn_genre_carry_ratios(df_train, lookback_days=90)
    popularity_df = build_popularity_scores(df_train, freshness_map=freshness_map,
                                            catalog_movie_info=movie_info,
                                            genre_carry_ratios=genre_carry)
    genre_pop = build_genre_popularity(popularity_df)
    user_watched_map = _build_user_watched_map(df_train)

    # Build movie lookup
    movie_title = dict(zip(movie_info["movie_id"], movie_info["title"]))
    movie_genres = dict(zip(movie_info["movie_id"], movie_info["genres"]))
    movie_genre_lookup = movie_genres.copy()

    # Popularity rank lookup
    pop_rank = {}
    for rank_i, mid in enumerate(popularity_df["movie_id"].values):
        pop_rank[mid] = rank_i + 1

    # Train watch counts
    train_watched = df_train[df_train["duration"] >= WATCH_THRESHOLD]
    train_movie_counts = train_watched.groupby("movie_id").size()
    train_movie_set = set(df_train["movie_id"].unique())
    train_user_set = set(df_train["user_id"].unique())

    # Test GT
    watched_test = df_test[df_test["duration"] >= WATCH_THRESHOLD]
    test_keys = watched_test[["user_id", "movie_id"]].drop_duplicates()
    train_keys = train_watched[["user_id", "movie_id"]].drop_duplicates()
    test_only = test_keys.merge(train_keys, on=["user_id", "movie_id"],
                                how="left", indicator=True)
    test_only = test_only[test_only["_merge"] == "left_only"][["user_id", "movie_id"]]
    test_gt = {}
    for uid, mid in zip(test_only["user_id"], test_only["movie_id"]):
        test_gt.setdefault(uid, set()).add(mid)

    # Generate extended recommendations (top-50) to see where GT ranks
    EXTENDED_N = 50

    np.random.seed(42)
    test_users = list(test_gt.keys())
    sampled = np.random.choice(test_users, size=min(5000, len(test_users)), replace=False)

    print(f"\n[analysis] Generating top-{EXTENDED_N} recs for {len(sampled)} users...", flush=True)

    rows = []
    # Aggregate counters
    gt_in_top10 = 0
    gt_in_top20 = 0
    gt_in_top50 = 0
    gt_not_in_recs = 0
    gt_total = 0
    gt_rank_positions = []
    miss_reasons = Counter()

    # Genre overlap analysis
    genre_overlap_scores = []
    genre_miss_counter = Counter()

    for i, uid in enumerate(sampled):
        if i > 0 and i % 1000 == 0:
            print(f"  ... {i}/{len(sampled)}", flush=True)

        true_movies = test_gt[uid]
        cid = cluster_map.get(uid, -1)
        is_returning = uid in train_user_set

        user_seed = hash(uid) % (2**31)
        rng = np.random.RandomState(user_seed)

        recs, tier = hybrid_recommend(
            uid, user_watched_map, matrix, item_sim, user_norm_matrix,
            user_idx, movie_idx, movie_ids_cf, user_features, cid,
            cluster_pop_arrays, t2_data, popularity_df, genre_pop,
            rng=rng, movie_genre_lookup=movie_genre_lookup,
            freshness_map=freshness_map,
            top_n=EXTENDED_N
        )

        rec_ids = [r[0] for r in recs]
        rec_scores = {r[0]: r[1] for r in recs}
        rec_id_set = set(rec_ids)

        # User's genre preference
        user_top_genres = set()
        if uid in user_features.index:
            urow = user_features.loc[uid]
            genre_vals = [(g, urow.get(f"genre_{g.lower().replace('-', '')}", 0)) for g in ALL_GENRES]
            genre_vals.sort(key=lambda x: x[1], reverse=True)
            user_top_genres = {g for g, v in genre_vals[:3] if v > 0}

        # Recommended genres (top-10)
        rec_genres_top10 = set()
        for mid in rec_ids[:10]:
            for g in str(movie_genres.get(mid, "")).split(", "):
                if g and g != "nan":
                    rec_genres_top10.add(g)

        for gt_mid in true_movies:
            gt_total += 1
            gt_title = movie_title.get(gt_mid, "Unknown")
            gt_genre = movie_genres.get(gt_mid, "Unknown")
            gt_pop_rank = pop_rank.get(gt_mid, -1)
            gt_train_watches = int(train_movie_counts.get(gt_mid, 0))
            in_train = gt_mid in train_movie_set
            gt_movie_genres = set(str(gt_genre).split(", ")) - {"", "nan"}

            # Where does this GT movie rank in our recommendations?
            if gt_mid in rec_id_set:
                rank_pos = rec_ids.index(gt_mid) + 1
                rec_score = rec_scores.get(gt_mid, 0)
            else:
                rank_pos = -1
                rec_score = 0

            if rank_pos > 0 and rank_pos <= 10:
                gt_in_top10 += 1
                hit_bucket = "top-10"
            elif rank_pos > 0 and rank_pos <= 20:
                gt_in_top20 += 1
                hit_bucket = "top-20"
            elif rank_pos > 0 and rank_pos <= 50:
                gt_in_top50 += 1
                hit_bucket = "top-50"
            else:
                gt_not_in_recs += 1
                hit_bucket = "miss"

            if rank_pos > 0:
                gt_rank_positions.append(rank_pos)

            # Genre overlap between GT movie and recommendations
            genre_overlap = len(gt_movie_genres & rec_genres_top10) / max(1, len(gt_movie_genres))
            genre_overlap_scores.append(genre_overlap)

            # Miss reason classification
            if rank_pos <= 0:
                if not in_train:
                    miss_reasons["not_in_training_catalog"] += 1
                elif gt_pop_rank > 1000:
                    miss_reasons["niche_movie (pop rank > 1000)"] += 1
                elif gt_pop_rank > 100:
                    miss_reasons["mid_pop (rank 101-1000)"] += 1
                elif len(gt_movie_genres & rec_genres_top10) == 0:
                    miss_reasons["genre_mismatch"] += 1
                else:
                    miss_reasons["displaced_by_higher_scored"] += 1

                # Track which genres we miss
                for g in gt_movie_genres:
                    if g and g != "nan":
                        genre_miss_counter[g] += 1

            rows.append({
                "user_id": uid,
                "is_returning": is_returning,
                "cluster": cid,
                "tier": tier,
                "gt_movie_id": gt_mid,
                "gt_title": gt_title,
                "gt_genres": gt_genre,
                "gt_pop_rank": gt_pop_rank,
                "gt_train_watches": gt_train_watches,
                "gt_in_train_catalog": in_train,
                "rec_rank": rank_pos,
                "rec_score": round(rec_score, 4),
                "hit_bucket": hit_bucket,
                "genre_overlap_with_recs": round(genre_overlap, 2),
                "n_gt_movies": len(true_movies),
            })

    # ====================================================================
    # AGGREGATE RESULTS
    # ====================================================================
    print(f"\n{'='*70}")
    print("BOTTOM-UP ANALYSIS RESULTS")
    print(f"{'='*70}")

    df_rows = pd.DataFrame(rows)

    print(f"\nTotal ground-truth (user, movie) pairs analysed: {gt_total}")
    print(f"  - Unique users: {len(sampled)}")
    print(f"  - Unique GT movies: {len(set(r['gt_movie_id'] for r in rows))}")

    # ====================================================================
    # OVERALL SUMMARY
    # ====================================================================
    print(f"\n--- WHERE DO USERS' ACTUAL CHOICES RANK IN OUR RECOMMENDATIONS? ---")
    print(f"  In top-10 (hit):  {gt_in_top10:>5} ({gt_in_top10/gt_total*100:.2f}%)")
    print(f"  In top-20:        {gt_in_top20:>5} ({gt_in_top20/gt_total*100:.2f}%)")
    print(f"  In top-50:        {gt_in_top50:>5} ({gt_in_top50/gt_total*100:.2f}%)")
    print(f"  Not in top-50:    {gt_not_in_recs:>5} ({gt_not_in_recs/gt_total*100:.2f}%)")

    if gt_rank_positions:
        gt_ranks = np.array(gt_rank_positions)
        print(f"\n  When GT is found in recs (n={len(gt_ranks)}):")
        print(f"    Mean rank:   {gt_ranks.mean():.1f}")
        print(f"    Median rank: {np.median(gt_ranks):.0f}")
        print(f"    P25:         {np.percentile(gt_ranks, 25):.0f}")
        print(f"    P75:         {np.percentile(gt_ranks, 75):.0f}")

    print(f"\n--- WHY DO WE MISS? (for {gt_not_in_recs} misses) ---")
    for reason, count in miss_reasons.most_common():
        print(f"  {reason:<40} {count:>5} ({count/gt_not_in_recs*100:.1f}%)")

    # ====================================================================
    # PER-TIER BREAKDOWN
    # ====================================================================
    tier_names = {1: "Tier 1 (CF)", 2: "Tier 2 (Content-Based)", 3: "Tier 3 (Popularity)"}
    tier_order = sorted(df_rows["tier"].unique())

    print(f"\n{'='*70}")
    print("PER-TIER BREAKDOWN")
    print(f"{'='*70}")

    print(f"\n--- TIER DISTRIBUTION ---")
    tier_user_counts = df_rows.groupby("tier")["user_id"].nunique()
    tier_gt_counts = df_rows.groupby("tier").size()
    for t in tier_order:
        n_users = tier_user_counts.get(t, 0)
        n_gt = tier_gt_counts.get(t, 0)
        print(f"  {tier_names.get(t, f'Tier {t}'):<30} {n_users:>6} users, {n_gt:>6} GT pairs")

    for t in tier_order:
        tdf = df_rows[df_rows["tier"] == t]
        n_total = len(tdf)
        if n_total == 0:
            continue
        n_users = tdf["user_id"].nunique()

        in_10 = (tdf["hit_bucket"] == "top-10").sum()
        in_20 = (tdf["hit_bucket"] == "top-20").sum()
        in_50 = (tdf["hit_bucket"] == "top-50").sum()
        miss = (tdf["hit_bucket"] == "miss").sum()

        # Per-user HR (hit = at least one GT movie in top-10)
        user_hits = tdf[tdf["hit_bucket"] == "top-10"]["user_id"].nunique()
        user_hr = user_hits / n_users if n_users > 0 else 0

        print(f"\n{'='*70}")
        print(f"  {tier_names.get(t, f'Tier {t}')} -- {n_users} users, {n_total} GT pairs")
        print(f"{'='*70}")

        print(f"\n  Hit Rate @10 (per user): {user_hr:.2%} ({user_hits}/{n_users})")
        print(f"\n  GT rank distribution:")
        print(f"    top-10:  {in_10:>5} ({in_10/n_total*100:.1f}%)")
        print(f"    top-20:  {in_20:>5} ({in_20/n_total*100:.1f}%)")
        print(f"    top-50:  {in_50:>5} ({in_50/n_total*100:.1f}%)")
        print(f"    miss:    {miss:>5} ({miss/n_total*100:.1f}%)")

        found = tdf[tdf["rec_rank"] > 0]
        if len(found) > 0:
            print(f"\n  When GT is found (n={len(found)}): median rank = {found['rec_rank'].median():.0f}")

        # Miss reasons for this tier
        tier_misses = tdf[tdf["hit_bucket"] == "miss"]
        if len(tier_misses) > 0:
            tier_miss_reasons = Counter()
            for _, r in tier_misses.iterrows():
                mid = r["gt_movie_id"]
                in_tr = mid in train_movie_set
                pr = pop_rank.get(mid, -1)
                gt_g = set(str(r["gt_genres"]).split(", ")) - {"", "nan"}
                rec_g_set = set()
                # Get this user's top-10 rec genres
                user_rows = tdf[tdf["user_id"] == r["user_id"]]
                # We already have genre_overlap in the data
                if not in_tr:
                    tier_miss_reasons["not_in_training_catalog"] += 1
                elif pr > 1000:
                    tier_miss_reasons["niche (rank > 1000)"] += 1
                elif pr > 100:
                    tier_miss_reasons["mid_pop (rank 101-1000)"] += 1
                elif r["genre_overlap_with_recs"] == 0:
                    tier_miss_reasons["genre_mismatch"] += 1
                else:
                    tier_miss_reasons["displaced_by_higher_scored"] += 1

            print(f"\n  Miss reasons ({len(tier_misses)} misses):")
            for reason, count in tier_miss_reasons.most_common():
                print(f"    {reason:<40} {count:>5} ({count/len(tier_misses)*100:.1f}%)")

        # GT popularity for this tier
        tier_valid_pop = tdf[tdf["gt_pop_rank"] > 0]["gt_pop_rank"]
        if len(tier_valid_pop) > 0:
            print(f"\n  GT popularity: median rank = {tier_valid_pop.median():.0f}, "
                  f"mean = {tier_valid_pop.mean():.0f}")
            niche_pct = (tier_valid_pop > 1000).sum() / len(tier_valid_pop) * 100
            top100_pct = (tier_valid_pop <= 100).sum() / len(tier_valid_pop) * 100
            print(f"    Top-100: {top100_pct:.1f}%  |  Niche (1000+): {niche_pct:.1f}%")

        # Genre blind spots for this tier
        tier_miss_genres = Counter()
        tier_hit_genres = Counter()
        for _, r in tdf.iterrows():
            genres = set(str(r["gt_genres"]).split(", ")) - {"", "nan"}
            if r["hit_bucket"] == "miss":
                for g in genres:
                    tier_miss_genres[g] += 1
            elif r["hit_bucket"] == "top-10":
                for g in genres:
                    tier_hit_genres[g] += 1

        total_mg = sum(tier_miss_genres.values())
        total_hg = sum(tier_hit_genres.values())
        if total_mg > 0 and total_hg > 0:
            print(f"\n  Genre analysis (miss share vs hit share):")
            print(f"    {'Genre':<20} {'Miss%':>7} {'Hit%':>7} {'Ratio':>7} {'Status'}")
            print(f"    {'-'*20} {'-'*7} {'-'*7} {'-'*7} {'-'*18}")
            for g, mc in tier_miss_genres.most_common(10):
                ms = mc / total_mg
                hs = tier_hit_genres.get(g, 0) / total_hg
                ratio = ms / hs if hs > 0 else float('inf')
                status = ""
                if hs == 0:
                    status = "BLIND SPOT"
                elif ratio > 2:
                    status = "Under-served"
                elif ratio < 0.5:
                    status = "Over-served"
                print(f"    {g:<20} {ms:>6.1%} {hs:>6.1%} {ratio:>6.1f}x {status}")

        # Top missed movies for this tier
        if len(tier_misses) > 0:
            top_missed = tier_misses["gt_movie_id"].value_counts().head(10)
            print(f"\n  Top missed GT movies:")
            print(f"    {'Title':<45} {'Miss':>5} {'PopRk':>6} {'InTr':>5} {'Genres'}")
            for mid, cnt in top_missed.items():
                t_name = str(movie_title.get(mid, "?"))[:45]
                pr = pop_rank.get(mid, -1)
                in_tr = "Y" if mid in train_movie_set else "N"
                g = str(movie_genres.get(mid, ""))[:35]
                print(f"    {t_name:<45} {cnt:>5} {pr:>6} {in_tr:>5} {g}")

    # ====================================================================
    # GENRE OVERLAP
    # ====================================================================
    print(f"\n{'='*70}")
    print("GENRE ANALYSIS (OVERALL)")
    print(f"{'='*70}")

    go = np.array(genre_overlap_scores)
    print(f"\n  Mean genre overlap:   {go.mean():.2f}")
    print(f"  Overlap = 0 (no match): {(go == 0).sum()} ({(go == 0).mean()*100:.1f}%)")
    print(f"  Overlap >= 0.5:         {(go >= 0.5).sum()} ({(go >= 0.5).mean()*100:.1f}%)")
    print(f"  Overlap = 1.0 (full):   {(go == 1.0).sum()} ({(go == 1.0).mean()*100:.1f}%)")

    rec_genre_counter = Counter()
    for r in rows:
        if r["rec_rank"] > 0 and r["rec_rank"] <= 10:
            for g in str(r["gt_genres"]).split(", "):
                if g and g != "nan":
                    rec_genre_counter[g] += 1

    total_miss_g = sum(genre_miss_counter.values())
    total_hit_g = sum(rec_genre_counter.values())
    print(f"\n  {'Genre':<20} {'Miss Share':>11} {'Hit Share':>11} {'Miss/Hit Ratio':>15}")
    print(f"  {'-'*20} {'-'*11} {'-'*11} {'-'*15}")
    for g, count in genre_miss_counter.most_common(15):
        miss_share = count / total_miss_g
        hit_share = rec_genre_counter.get(g, 0) / total_hit_g if total_hit_g else 0
        ratio = miss_share / hit_share if hit_share > 0 else float('inf')
        print(f"  {g:<20} {miss_share:>10.1%} {hit_share:>10.1%} {ratio:>14.2f}x")

    # ====================================================================
    # NEAR-MISS & TOP MISSED (kept for continuity)
    # ====================================================================
    print(f"\n--- NEAR-MISS ANALYSIS (GT ranked 11-50 in our recs) ---")
    near_miss = df_rows[(df_rows["rec_rank"] > 10) & (df_rows["rec_rank"] <= 50)]
    if len(near_miss) > 0:
        print(f"  {len(near_miss)} GT movies ranked 11-50")
        print(f"  If we recommended top-20: +{len(near_miss[near_miss['rec_rank'] <= 20])} more hits")
        print(f"  If we recommended top-50: +{len(near_miss)} more hits")

    print(f"\n--- TOP GT MOVIES WE CONSISTENTLY MISS ---")
    miss_df = df_rows[df_rows["hit_bucket"] == "miss"]
    missed_movie_counts = miss_df["gt_movie_id"].value_counts().head(20)
    print(f"\n  {'Movie':<50} {'Users Miss':>11} {'Pop Rank':>9} {'In Train':>9} {'Genres'}")
    print(f"  {'-'*50} {'-'*11} {'-'*9} {'-'*9} {'-'*30}")
    for mid, count in missed_movie_counts.items():
        title = movie_title.get(mid, "?")
        pr = pop_rank.get(mid, -1)
        in_tr = mid in train_movie_set
        genres = movie_genres.get(mid, "?")
        print(f"  {title[:50]:<50} {count:>11} {pr:>9} {'Yes' if in_tr else 'No':>9} {genres}")

    # Save detail CSV
    out_df = pd.DataFrame(rows)
    out_path = os.path.join(OUTPUT_DIR, "bottom_up_analysis.csv")
    out_df.to_csv(out_path, index=False)
    print(f"\n[analysis] Detail CSV saved to {out_path}")
    print(f"[analysis] Total time: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
