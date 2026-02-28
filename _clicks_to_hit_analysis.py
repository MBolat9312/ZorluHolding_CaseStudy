"""
Clicks-to-Hit Analysis
=======================
For users who get a "hit" from our recommendations, how many
clicks/events do they go through in the test period before
they land on the recommended movie?

Also analyzes:
- Clicks-to-hit by segment (returning vs cold-start)
- Time-to-hit (how many days into the test period)
- Whether hits come from the user's first session or later
- Click distribution for non-hit users (do they click more/less?)
"""
import os, sys, time
sys.stdout.reconfigure(line_buffering=True)

import pandas as pd
import numpy as np
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from recommendation_engine import (
    load_data, build_user_features, run_clustering,
    build_implicit_ratings, build_movie_features,
    compute_freshness_scores, build_candidate_pool,
    build_interaction_matrix, compute_item_similarity,
    build_user_nn_index, build_implicitmf_model,
    build_cluster_movie_popularity, load_association_rules,
    precompute_tier2_data, learn_genre_carry_ratios,
    build_popularity_scores, build_genre_popularity,
    _build_user_watched_map, hybrid_recommend, infer_genre_vector,
    TRAIN_CUTOFF, WATCH_THRESHOLD, TOP_N, ALL_GENRES,
    CF_MIN_MOVIES, NEW_RELEASE_SLOTS,
)

OUTPUT_DIR = "outputs"

def run():
    t0 = time.time()
    print("=" * 70)
    print("CLICKS-TO-HIT ANALYSIS")
    print("=" * 70)

    # --- Load & split (same as recommendation_engine.run()) ---
    print("\n[c2h] Loading data...", flush=True)
    df, _, _ = load_data()
    cutoff_dt = pd.Timestamp(TRAIN_CUTOFF)
    df_train_raw = df[df["datetime"] < cutoff_dt].copy()
    df_test_raw = df[df["datetime"] >= cutoff_dt].copy()
    df_train_raw["genre_list"] = df_train_raw["genres"].str.split(", ")

    print(f"[c2h] Train: {len(df_train_raw):,} events, Test: {len(df_test_raw):,} events")

    # Build features & clusters
    print("[c2h] Building features & clusters...", flush=True)
    user_features = build_user_features(df_train_raw)
    _, _, _, _, clusters_df = run_clustering(user_features, k=6)
    df = df.drop(columns=["cluster"], errors="ignore")
    df = df.merge(clusters_df, on="user_id", how="left")
    df["cluster"] = df["cluster"].fillna(-1).astype(int)

    # Ratings & test GT
    ratings_train = build_implicit_ratings(df_train_raw)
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

    # Full catalog
    df_all = pd.concat([df_train_raw, df_test_raw], ignore_index=True)
    movie_info, genre_matrix = build_movie_features(df_all)
    freshness_arr = compute_freshness_scores(movie_info, genre_matrix, ref_date=cutoff_dt)
    freshness_map = {}
    mid_to_idx_tmp = {mid: i for i, mid in enumerate(genre_matrix.index)}
    for mid, idx in mid_to_idx_tmp.items():
        freshness_map[mid] = freshness_arr[idx]

    train_movie_ids = set(df_train_raw["movie_id"].unique())
    catalog_movie_ids = set(movie_info["movie_id"])
    new_release_mids = catalog_movie_ids - train_movie_ids
    candidate_pool, _ = build_candidate_pool(df_train_raw, movie_info,
                                              new_release_mids=new_release_mids)

    # Tiers
    matrix, user_idx, movie_idx, user_ids_cf, movie_ids_cf = build_interaction_matrix(ratings_train)
    item_sim = compute_item_similarity(matrix, top_k=50)
    user_norm_matrix = build_user_nn_index(matrix, user_idx)
    mf_pipeline = build_implicitmf_model(ratings_train)

    cluster_pop_arrays = build_cluster_movie_popularity(df_train_raw, genre_matrix,
                                                        freshness_arr=freshness_arr)
    rules_df = load_association_rules()
    t2_data = precompute_tier2_data(genre_matrix, movie_info, rules_df,
                                    freshness_arr=freshness_arr)

    genre_carry = learn_genre_carry_ratios(df_train_raw, lookback_days=90)
    popularity_df = build_popularity_scores(df_train_raw, freshness_map=freshness_map,
                                            catalog_movie_info=movie_info,
                                            genre_carry_ratios=genre_carry)
    genre_pop = build_genre_popularity(popularity_df)
    user_watched_map = _build_user_watched_map(df_train_raw)
    train_user_set = set(df_train_raw["user_id"].unique())
    train_movie_set = set(df_train_raw["movie_id"].unique())
    movie_genre_lookup = dict(zip(movie_info["movie_id"], movie_info["genres"]))
    cluster_map = dict(zip(clusters_df["user_id"], clusters_df["cluster"].astype(int)))

    # First-click map
    first_click_map = {}
    df_fc = df_test_raw[~df_test_raw["user_id"].isin(train_user_set)].copy()
    if "datetime" in df_fc.columns:
        df_fc["dt"] = pd.to_datetime(df_fc["datetime"], errors="coerce")
        first_clicks = df_fc.sort_values("dt").groupby("user_id").first()
        first_click_map = dict(zip(first_clicks.index, first_clicks["movie_id"]))

    # First week users
    first_activity = df_train_raw.groupby("user_id")["datetime"].min()
    first_activity = pd.to_datetime(first_activity, errors="coerce")
    week_before_cutoff = cutoff_dt - pd.Timedelta(days=7)
    first_week_users = set(first_activity[first_activity >= week_before_cutoff].index)

    # === Generate recommendations for sampled users ===
    print("\n[c2h] Generating recommendations...", flush=True)
    test_users = list(test_gt.keys())
    sample_size = min(len(test_users), 5000)
    np.random.seed(42)
    sampled_users = np.random.choice(test_users, size=sample_size, replace=False)

    user_recs = {}
    for i, uid in enumerate(sampled_users):
        if i > 0 and i % 1000 == 0:
            print(f"  ... {i}/{sample_size}", flush=True)

        cid = cluster_map.get(uid, -1)
        is_returning = uid in train_user_set

        real_time_clicks = None
        if not is_returning and uid in first_click_map:
            real_time_clicks = [first_click_map[uid]]

        is_fw = uid in first_week_users
        user_seed = hash(uid) % (2**31)
        rng = np.random.RandomState(user_seed)

        recs, tier = hybrid_recommend(
            uid, user_watched_map, matrix, item_sim, user_norm_matrix, user_idx, movie_idx,
            movie_ids_cf, user_features, cid,
            cluster_pop_arrays, t2_data, popularity_df,
            genre_pop=genre_pop, top_n=TOP_N,
            rng=rng, movie_genre_lookup=movie_genre_lookup,
            freshness_map=freshness_map,
            candidate_pool=candidate_pool,
            mf_pipeline=mf_pipeline,
            real_time_clicks=real_time_clicks,
            is_first_week=is_fw,
        )
        if recs:
            user_recs[uid] = {
                "rec_ids": set(r[0] for r in recs),
                "tier": tier,
                "is_returning": is_returning,
            }

    print(f"[c2h] Generated recs for {len(user_recs):,} users")

    # === Analyze clicks-to-hit ===
    print("\n[c2h] Analyzing clicks-to-hit...", flush=True)

    df_test_sorted = df_test_raw.sort_values(["user_id", "datetime"])

    hit_users_clicks = []      # clicks before first hit
    hit_users_events = []      # all events before first hit (including bounces)
    hit_users_days = []         # days into test period before first hit
    hit_users_segment = []      # returning or cold_start
    hit_users_duration = []     # duration of the hit event
    nohit_users_clicks = []    # total clicks for non-hit users
    nohit_users_segment = []

    for uid, rec_info in user_recs.items():
        rec_ids = rec_info["rec_ids"]
        is_returning = rec_info["is_returning"]
        segment = "returning" if is_returning else "cold_start"

        user_events = df_test_sorted[df_test_sorted["user_id"] == uid]
        if len(user_events) == 0:
            continue

        first_test_dt = user_events["datetime"].iloc[0]
        found_hit = False
        click_count = 0
        event_count = 0

        for _, row in user_events.iterrows():
            event_count += 1
            mid = row["movie_id"]
            dur = row["duration"]

            if dur >= 10:
                click_count += 1

            if mid in rec_ids and dur >= WATCH_THRESHOLD:
                days_to_hit = (pd.to_datetime(row["datetime"]) -
                               pd.to_datetime(first_test_dt)).days
                hit_users_clicks.append(click_count)
                hit_users_events.append(event_count)
                hit_users_days.append(days_to_hit)
                hit_users_segment.append(segment)
                hit_users_duration.append(dur)
                found_hit = True
                break

        if not found_hit:
            total_clicks = len(user_events[user_events["duration"] >= 10])
            nohit_users_clicks.append(total_clicks)
            nohit_users_segment.append(segment)

    # === Results ===
    print(f"\n{'='*70}")
    print("PART 1: Overall Clicks-to-Hit")
    print(f"{'='*70}")

    n_hit = len(hit_users_clicks)
    n_nohit = len(nohit_users_clicks)
    n_total = n_hit + n_nohit
    print(f"\n  Users with a hit:     {n_hit:,} ({n_hit/n_total*100:.1f}%)")
    print(f"  Users without a hit:  {n_nohit:,} ({n_nohit/n_total*100:.1f}%)")

    if n_hit > 0:
        clicks_arr = np.array(hit_users_clicks)
        events_arr = np.array(hit_users_events)
        days_arr = np.array(hit_users_days)

        print(f"\n  Clicks before first hit (duration >= 10s):")
        print(f"    Mean:     {clicks_arr.mean():.1f}")
        print(f"    Median:   {np.median(clicks_arr):.0f}")
        print(f"    Std Dev:  {clicks_arr.std():.1f}")
        print(f"    Min:      {clicks_arr.min()}")
        print(f"    Max:      {clicks_arr.max()}")
        print(f"    P25:      {np.percentile(clicks_arr, 25):.0f}")
        print(f"    P75:      {np.percentile(clicks_arr, 75):.0f}")
        print(f"    P90:      {np.percentile(clicks_arr, 90):.0f}")

        print(f"\n  Total events before first hit (including bounces < 10s):")
        print(f"    Mean:     {events_arr.mean():.1f}")
        print(f"    Median:   {np.median(events_arr):.0f}")

        print(f"\n  Days into test period before first hit:")
        print(f"    Mean:     {days_arr.mean():.1f} days")
        print(f"    Median:   {np.median(days_arr):.0f} days")
        print(f"    P25:      {np.percentile(days_arr, 25):.0f} days")
        print(f"    P75:      {np.percentile(days_arr, 75):.0f} days")

        # Distribution
        click_bins = [1, 2, 3, 5, 10, 20, 50, 1000]
        click_labels = ["1st click", "2nd click", "3rd click", "4-5", "6-10", "11-20", "21-50", "50+"]
        print(f"\n  Distribution of click position of first hit:")
        print(f"  {'Click #':<12} {'Count':>8} {'Share':>8} {'Cumulative':>12}")
        print(f"  {'-'*45}")
        cumul = 0
        for i in range(len(click_bins)):
            if i == 0:
                mask = clicks_arr == 1
                label = "1st click"
            elif i < len(click_bins) - 1:
                lo = click_bins[i-1] + 1 if i > 1 else click_bins[i]
                hi = click_bins[i]
                mask = (clicks_arr >= lo) & (clicks_arr <= hi)
                label = click_labels[i]
            else:
                mask = clicks_arr > click_bins[-2]
                label = click_labels[-1]
            cnt = mask.sum()
            pct = cnt / n_hit * 100
            cumul += pct
            if cnt > 0:
                print(f"  {label:<12} {cnt:>8,} {pct:>7.1f}% {cumul:>11.1f}%")

    # === By segment ===
    print(f"\n{'='*70}")
    print("PART 2: Clicks-to-Hit by Segment")
    print(f"{'='*70}")

    for seg in ["returning", "cold_start"]:
        seg_mask = [s == seg for s in hit_users_segment]
        seg_clicks = np.array(hit_users_clicks)[seg_mask]
        seg_days = np.array(hit_users_days)[seg_mask]

        noseg_mask = [s == seg for s in nohit_users_segment]
        noseg_clicks = np.array(nohit_users_clicks)[noseg_mask]

        n_seg_hit = len(seg_clicks)
        n_seg_nohit = len(noseg_clicks)
        n_seg = n_seg_hit + n_seg_nohit

        print(f"\n  --- {seg.upper()} ({n_seg:,} users) ---")
        print(f"    Hit rate: {n_seg_hit/n_seg*100:.1f}%")
        if n_seg_hit > 0:
            print(f"    Clicks before hit: mean={seg_clicks.mean():.1f}, "
                  f"median={np.median(seg_clicks):.0f}, std={seg_clicks.std():.1f}")
            print(f"    Days before hit:   mean={seg_days.mean():.1f}, "
                  f"median={np.median(seg_days):.0f}")
            print(f"    Hit on 1st click:  {(seg_clicks == 1).sum():,} "
                  f"({(seg_clicks == 1).sum()/n_seg_hit*100:.1f}%)")
            print(f"    Hit in first 3:    {(seg_clicks <= 3).sum():,} "
                  f"({(seg_clicks <= 3).sum()/n_seg_hit*100:.1f}%)")
        if n_seg_nohit > 0:
            print(f"    Non-hit users avg clicks: {noseg_clicks.mean():.1f}")

    # === Hit vs non-hit activity comparison ===
    print(f"\n{'='*70}")
    print("PART 3: Activity Level -- Hit vs Non-Hit Users")
    print(f"{'='*70}")

    if n_hit > 0 and n_nohit > 0:
        # Total test clicks for hit users
        hit_uids = set()
        for uid, rec_info in user_recs.items():
            seg = "returning" if rec_info["is_returning"] else "cold_start"
            idx = list(user_recs.keys()).index(uid)
            if idx < len(hit_users_clicks) + len(nohit_users_clicks):
                pass

        hit_total_clicks = []
        nohit_total_clicks_arr = np.array(nohit_users_clicks)

        for uid, rec_info in user_recs.items():
            rec_ids = rec_info["rec_ids"]
            user_events = df_test_sorted[df_test_sorted["user_id"] == uid]
            total = len(user_events[user_events["duration"] >= 10])
            is_hit = any(
                (row["movie_id"] in rec_ids and row["duration"] >= WATCH_THRESHOLD)
                for _, row in user_events.iterrows()
            )
            if is_hit:
                hit_total_clicks.append(total)

        hit_total_arr = np.array(hit_total_clicks) if hit_total_clicks else np.array([0])

        print(f"\n  Total test-period clicks (duration >= 10s):")
        print(f"    Hit users:     mean={hit_total_arr.mean():.1f}, "
              f"median={np.median(hit_total_arr):.0f}")
        print(f"    Non-hit users: mean={nohit_total_clicks_arr.mean():.1f}, "
              f"median={np.median(nohit_total_clicks_arr):.0f}")
        ratio = hit_total_arr.mean() / max(nohit_total_clicks_arr.mean(), 0.01)
        print(f"    Ratio (hit/nohit): {ratio:.2f}x")

    # === Summary ===
    print(f"\n{'='*70}")
    print("SUMMARY")
    print(f"{'='*70}")
    if n_hit > 0:
        print(f"  Hit users:           {n_hit:,} / {n_total:,} ({n_hit/n_total*100:.1f}%)")
        print(f"  Mean clicks to hit:  {np.mean(hit_users_clicks):.1f}")
        print(f"  Median clicks to hit:{np.median(hit_users_clicks):.0f}")
        print(f"  Std dev:             {np.std(hit_users_clicks):.1f}")
        print(f"  Hit on 1st click:    {(np.array(hit_users_clicks)==1).sum()} "
              f"({(np.array(hit_users_clicks)==1).sum()/n_hit*100:.1f}%)")
        print(f"  Mean days to hit:    {np.mean(hit_users_days):.1f}")

    elapsed = time.time() - t0
    print(f"\n[c2h] COMPLETE in {elapsed:.1f}s")

if __name__ == "__main__":
    run()
