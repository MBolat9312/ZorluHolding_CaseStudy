"""
Sequential Browsing Patterns Analysis
======================================
Profiles browsing habits by cluster x segment (returning/cold-start) within
the sequential evaluation framework.

Dimensions:
  A. Genre drift     -- do users narrow or broaden interests across clicks?
  B. Bounce-watch    -- how many bounces precede a watch, by group?
  C. Session depth   -- how deep do users browse, does depth predict hits?
  D. Rec-list churn  -- how much does the list change round-to-round?

Usage:
    python _sequential_browsing_analysis.py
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
    _build_user_watched_map, hybrid_recommend, apply_rule_boosts,
    TRAIN_CUTOFF, WATCH_THRESHOLD, TOP_N, ALL_GENRES,
    CLUSTER_NAMES, NEW_RELEASE_SLOTS,
)

MAX_ROUNDS = 10


def _jaccard(set_a, set_b):
    if not set_a and not set_b:
        return 1.0
    union = set_a | set_b
    if not union:
        return 1.0
    return len(set_a & set_b) / len(union)


def _genres_of(mid, lookup):
    raw = str(lookup.get(mid, ""))
    return set(g for g in raw.split(", ") if g in ALL_GENRES)


def run():
    t0 = time.time()
    print("=" * 70)
    print("SEQUENTIAL BROWSING PATTERNS ANALYSIS")
    print("=" * 70)

    # ── Data setup (mirrors recommendation_engine.run()) ──────────────
    print("\n[sbp] Loading data...", flush=True)
    df, _, _ = load_data()
    cutoff_dt = pd.Timestamp(TRAIN_CUTOFF)
    df_train_raw = df[df["datetime"] < cutoff_dt].copy()
    df_test_raw = df[df["datetime"] >= cutoff_dt].copy()
    df_train_raw["genre_list"] = df_train_raw["genres"].str.split(", ")

    user_features = build_user_features(df_train_raw)
    _, _, _, _, clusters_df = run_clustering(user_features, k=6)
    df = df.drop(columns=["cluster"], errors="ignore")
    df = df.merge(clusters_df, on="user_id", how="left")
    df["cluster"] = df["cluster"].fillna(-1).astype(int)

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

    df_all = pd.concat([df_train_raw, df_test_raw], ignore_index=True)
    movie_info, genre_matrix = build_movie_features(df_all)
    freshness_arr = compute_freshness_scores(movie_info, genre_matrix, ref_date=cutoff_dt)
    freshness_map = {mid: freshness_arr[i]
                     for i, mid in enumerate(genre_matrix.index)}

    train_movie_ids = set(df_train_raw["movie_id"].unique())
    catalog_movie_ids = set(movie_info["movie_id"])
    new_release_mids = catalog_movie_ids - train_movie_ids
    candidate_pool, _ = build_candidate_pool(df_train_raw, movie_info,
                                              new_release_mids=new_release_mids)

    matrix, user_idx, movie_idx, _, movie_ids_cf = build_interaction_matrix(ratings_train)
    item_sim = compute_item_similarity(matrix, top_k=50)
    user_norm_matrix = build_user_nn_index(matrix, user_idx)
    mf_pipeline = build_implicitmf_model(ratings_train)

    cluster_pop_arrays = build_cluster_movie_popularity(df_train_raw, genre_matrix,
                                                        freshness_arr=freshness_arr)
    rules_df = load_association_rules()
    t2_data = precompute_tier2_data(genre_matrix, movie_info, rules_df,
                                    freshness_arr=freshness_arr)
    rule_lookup = t2_data.get("rule_lookup", {})

    genre_carry = learn_genre_carry_ratios(df_train_raw, lookback_days=90)
    popularity_df = build_popularity_scores(df_train_raw, freshness_map=freshness_map,
                                            catalog_movie_info=movie_info,
                                            genre_carry_ratios=genre_carry)
    genre_pop = build_genre_popularity(popularity_df)
    user_watched_map = _build_user_watched_map(df_train_raw)
    train_user_set = set(df_train_raw["user_id"].unique())
    movie_genre_lookup = dict(zip(movie_info["movie_id"], movie_info["genres"]))
    cluster_map = dict(zip(clusters_df["user_id"], clusters_df["cluster"].astype(int)))

    nr_movie_set = set()
    if "is_new_release" in popularity_df.columns:
        nr_movie_set = set(popularity_df[popularity_df["is_new_release"] == True]["movie_id"])

    first_activity = df_train_raw.groupby("user_id")["datetime"].min()
    first_activity = pd.to_datetime(first_activity, errors="coerce")
    week_before_cutoff = cutoff_dt - pd.Timedelta(days=7)
    first_week_users = set(first_activity[first_activity >= week_before_cutoff].index)

    print(f"[sbp] Setup complete ({time.time()-t0:.0f}s). "
          f"Test users: {len(test_gt):,}", flush=True)

    # ── Instrumented sequential loop ──────────────────────────────────
    test_users = list(test_gt.keys())
    sample_size = min(len(test_users), 5000)
    np.random.seed(42)
    sampled_users = np.random.choice(test_users, size=sample_size, replace=False)

    df_test_sorted = df_test_raw.sort_values(["user_id", "datetime"])
    user_groups = df_test_sorted.groupby("user_id")

    # Per-event telemetry rows
    event_rows = []
    # Per-user summary rows
    user_rows = []

    print(f"\n[sbp] Running instrumented sequential loop "
          f"({sample_size} users, max {MAX_ROUNDS} rounds)...", flush=True)

    for i, uid in enumerate(sampled_users):
        if i > 0 and i % 500 == 0:
            print(f"  ... {i}/{sample_size}", flush=True)

        if uid not in user_groups.groups:
            continue

        true_movies = test_gt[uid]
        cid = cluster_map.get(uid, -1)
        is_returning = uid in train_user_set
        seg = "returning" if is_returning else "cold_start"
        is_fw = uid in first_week_users

        user_events = user_groups.get_group(uid).sort_values("datetime")

        watched_set = user_watched_map.get(uid, set()).copy()
        clicked_movies = []
        session_genre_set = set()
        clicked_nr = False
        user_seed = hash(uid) % (2**31)

        prev_rec_ids = set()
        prev_click_genres = set()
        bounces_since_last_watch = 0
        genre_set_sizes = []
        jaccard_overlaps = []
        round_num = 0
        had_hit = False
        hit_round = None
        bounce_counts_before_watches = []

        for _, event in user_events.iterrows():
            if event["duration"] < 10:
                continue
            round_num += 1
            if round_num > MAX_ROUNDS:
                break

            rng = np.random.RandomState(user_seed + round_num)
            mid = event["movie_id"]
            dur = event["duration"]
            click_genres = _genres_of(mid, movie_genre_lookup)

            session_boost = None
            if session_genre_set and rule_lookup:
                base_vec = np.zeros(len(ALL_GENRES))
                session_boost = apply_rule_boosts(base_vec, session_genre_set,
                                                  rule_lookup, scale=0.15)
            nr_override = 4 if clicked_nr else None

            recs, tier = hybrid_recommend(
                uid, user_watched_map, matrix, item_sim, user_norm_matrix,
                user_idx, movie_idx, movie_ids_cf, user_features, cid,
                cluster_pop_arrays, t2_data, popularity_df,
                genre_pop=genre_pop, top_n=TOP_N, rng=rng,
                movie_genre_lookup=movie_genre_lookup,
                freshness_map=freshness_map,
                candidate_pool=candidate_pool,
                mf_pipeline=mf_pipeline,
                real_time_clicks=clicked_movies if clicked_movies else None,
                is_first_week=is_fw,
                watched_set_override=watched_set,
                session_genre_boost=session_boost,
                nr_slots_override=nr_override,
            )
            if not recs:
                continue

            rec_ids = set(r[0] for r in recs)
            is_bounce = dur < WATCH_THRESHOLD
            is_watch = dur >= WATCH_THRESHOLD
            is_hit = (mid in rec_ids and is_watch and mid in true_movies)

            # Genre drift metrics
            jaccard = _jaccard(click_genres, prev_click_genres) if round_num > 1 else np.nan
            session_genre_set_snapshot = session_genre_set | click_genres
            genre_set_size = len(session_genre_set_snapshot)

            # Rec-list churn
            if prev_rec_ids:
                churn = 1.0 - len(rec_ids & prev_rec_ids) / max(len(rec_ids), 1)
            else:
                churn = np.nan

            event_rows.append({
                "user_id": uid,
                "cluster": cid,
                "cluster_name": CLUSTER_NAMES.get(cid, "Unknown"),
                "segment": seg,
                "round": round_num,
                "movie_id": mid,
                "duration": dur,
                "is_bounce": is_bounce,
                "is_watch": is_watch,
                "is_hit": is_hit,
                "genre_set_size": genre_set_size,
                "jaccard_with_prev": jaccard,
                "rec_list_churn": churn,
                "bounces_since_last_watch": bounces_since_last_watch,
                "clicked_genres": ", ".join(sorted(click_genres)),
                "is_new_release": mid in nr_movie_set,
            })

            if is_bounce:
                bounces_since_last_watch += 1
            else:
                bounce_counts_before_watches.append(bounces_since_last_watch)
                bounces_since_last_watch = 0

            if is_hit and not had_hit:
                had_hit = True
                hit_round = round_num

            genre_set_sizes.append(genre_set_size)
            if not np.isnan(jaccard):
                jaccard_overlaps.append(jaccard)

            # Update state for next round
            clicked_movies.append(mid)
            for g in click_genres:
                session_genre_set.add(g)
            if mid in nr_movie_set:
                clicked_nr = True
            if is_watch:
                watched_set.add(mid)
            prev_rec_ids = rec_ids
            prev_click_genres = click_genres

        if round_num == 0:
            continue

        user_rows.append({
            "user_id": uid,
            "cluster": cid,
            "cluster_name": CLUSTER_NAMES.get(cid, "Unknown"),
            "segment": seg,
            "total_rounds": round_num,
            "had_hit": had_hit,
            "hit_round": hit_round,
            "mean_jaccard": np.mean(jaccard_overlaps) if jaccard_overlaps else np.nan,
            "final_genre_set_size": genre_set_sizes[-1] if genre_set_sizes else 0,
            "genre_set_at_r1": genre_set_sizes[0] if len(genre_set_sizes) >= 1 else 0,
            "genre_set_at_r3": genre_set_sizes[2] if len(genre_set_sizes) >= 3 else np.nan,
            "genre_set_at_r5": genre_set_sizes[4] if len(genre_set_sizes) >= 5 else np.nan,
            "mean_bounces_before_watch": (np.mean(bounce_counts_before_watches)
                                          if bounce_counts_before_watches else np.nan),
            "total_bounces": sum(1 for e in event_rows
                                 if e["user_id"] == uid and e["is_bounce"]),
            "total_watches": sum(1 for e in event_rows
                                 if e["user_id"] == uid and e["is_watch"]),
        })

    df_events = pd.DataFrame(event_rows)
    df_users = pd.DataFrame(user_rows)

    print(f"\n[sbp] Collected {len(df_events):,} events from {len(df_users):,} users")

    # ── A. Genre Drift Profile ────────────────────────────────────────
    print("\n" + "=" * 70)
    print("A. GENRE DRIFT PROFILE")
    print("=" * 70)

    groups = sorted(df_users["cluster"].unique())
    segments = ["returning", "cold_start"]

    print(f"\n{'Group':<30} {'Seg':<12} {'N':>5} "
          f"{'GS@R1':>6} {'GS@R3':>6} {'GS@R5':>6} {'GS@End':>6} "
          f"{'Jaccard':>8} {'Narrowing':>10}")
    print("-" * 105)

    for cid in groups:
        for seg in segments:
            mask = (df_users["cluster"] == cid) & (df_users["segment"] == seg)
            sub = df_users[mask]
            if len(sub) < 5:
                continue
            gs1 = sub["genre_set_at_r1"].mean()
            gs3 = sub["genre_set_at_r3"].dropna().mean() if sub["genre_set_at_r3"].notna().sum() > 0 else np.nan
            gs5 = sub["genre_set_at_r5"].dropna().mean() if sub["genre_set_at_r5"].notna().sum() > 0 else np.nan
            gs_end = sub["final_genre_set_size"].mean()
            jac = sub["mean_jaccard"].dropna().mean() if sub["mean_jaccard"].notna().sum() > 0 else np.nan

            if gs1 > 0 and not np.isnan(gs_end):
                narrowing = gs_end / gs1
            else:
                narrowing = np.nan

            name = CLUSTER_NAMES.get(cid, "Unknown")
            gs3_s = f"{gs3:.1f}" if not np.isnan(gs3) else "--"
            gs5_s = f"{gs5:.1f}" if not np.isnan(gs5) else "--"
            jac_s = f"{jac:.3f}" if not np.isnan(jac) else "--"
            nar_s = f"{narrowing:.2f}x" if not np.isnan(narrowing) else "--"

            print(f"{name:<30} {seg:<12} {len(sub):>5} "
                  f"{gs1:>6.1f} {gs3_s:>6} {gs5_s:>6} {gs_end:>6.1f} "
                  f"{jac_s:>8} {nar_s:>10}")

    # ── B. Bounce-Watch Funnel ────────────────────────────────────────
    print("\n" + "=" * 70)
    print("B. BOUNCE-WATCH FUNNEL")
    print("=" * 70)

    print(f"\n{'Group':<30} {'Seg':<12} {'N':>5} "
          f"{'BounceRate':>10} {'MeanB4Watch':>12} "
          f"{'BR@R1':>6} {'BR@R3':>6} {'BR@R5':>6}")
    print("-" * 100)

    for cid in groups:
        for seg in segments:
            mask_u = (df_users["cluster"] == cid) & (df_users["segment"] == seg)
            sub_u = df_users[mask_u]
            if len(sub_u) < 5:
                continue

            mask_e = (df_events["cluster"] == cid) & (df_events["segment"] == seg)
            sub_e = df_events[mask_e]
            if len(sub_e) == 0:
                continue

            bounce_rate = sub_e["is_bounce"].mean()
            mean_b4w = sub_u["mean_bounces_before_watch"].dropna().mean()
            mean_b4w_s = f"{mean_b4w:.2f}" if not np.isnan(mean_b4w) else "--"

            br_r1 = sub_e[sub_e["round"] == 1]["is_bounce"].mean() if len(sub_e[sub_e["round"] == 1]) > 0 else np.nan
            br_r3 = sub_e[sub_e["round"] == 3]["is_bounce"].mean() if len(sub_e[sub_e["round"] == 3]) > 0 else np.nan
            br_r5 = sub_e[sub_e["round"] == 5]["is_bounce"].mean() if len(sub_e[sub_e["round"] == 5]) > 0 else np.nan

            br_r1_s = f"{br_r1:.0%}" if not np.isnan(br_r1) else "--"
            br_r3_s = f"{br_r3:.0%}" if not np.isnan(br_r3) else "--"
            br_r5_s = f"{br_r5:.0%}" if not np.isnan(br_r5) else "--"

            name = CLUSTER_NAMES.get(cid, "Unknown")
            print(f"{name:<30} {seg:<12} {len(sub_u):>5} "
                  f"{bounce_rate:>10.0%} {mean_b4w_s:>12} "
                  f"{br_r1_s:>6} {br_r3_s:>6} {br_r5_s:>6}")

    # Bounce rate progression by round (overall)
    print(f"\n  Bounce rate by round (overall):")
    print(f"  {'Round':<8} {'Events':>8} {'Bounces':>8} {'BR':>8}")
    print(f"  {'-'*36}")
    for r in range(1, MAX_ROUNDS + 1):
        sub = df_events[df_events["round"] == r]
        if len(sub) == 0:
            break
        br = sub["is_bounce"].mean()
        print(f"  {r:<8} {len(sub):>8,} {sub['is_bounce'].sum():>8,} {br:>7.0%}")

    # ── C. Session Depth & Hit Correlation ────────────────────────────
    print("\n" + "=" * 70)
    print("C. SESSION DEPTH & HIT CORRELATION")
    print("=" * 70)

    print(f"\n{'Group':<30} {'Seg':<12} {'N':>5} "
          f"{'MeanDepth':>10} {'HR_1-2':>8} {'HR_3-5':>8} {'HR_6-10':>8} "
          f"{'PtBis_r':>8}")
    print("-" * 105)

    for cid in groups:
        for seg in segments:
            mask = (df_users["cluster"] == cid) & (df_users["segment"] == seg)
            sub = df_users[mask]
            if len(sub) < 5:
                continue

            mean_depth = sub["total_rounds"].mean()

            def _hr_bucket(lo, hi):
                bkt = sub[(sub["total_rounds"] >= lo) & (sub["total_rounds"] <= hi)]
                if len(bkt) == 0:
                    return np.nan
                return bkt["had_hit"].mean()

            hr_12 = _hr_bucket(1, 2)
            hr_35 = _hr_bucket(3, 5)
            hr_610 = _hr_bucket(6, 10)

            if sub["total_rounds"].std() > 0 and sub["had_hit"].std() > 0:
                from scipy.stats import pointbiserialr
                r_val, _ = pointbiserialr(sub["had_hit"].astype(int), sub["total_rounds"])
            else:
                r_val = np.nan

            name = CLUSTER_NAMES.get(cid, "Unknown")
            hr12_s = f"{hr_12:.0%}" if not np.isnan(hr_12) else "--"
            hr35_s = f"{hr_35:.0%}" if not np.isnan(hr_35) else "--"
            hr610_s = f"{hr_610:.0%}" if not np.isnan(hr_610) else "--"
            r_s = f"{r_val:.3f}" if not np.isnan(r_val) else "--"

            print(f"{name:<30} {seg:<12} {len(sub):>5} "
                  f"{mean_depth:>10.1f} {hr12_s:>8} {hr35_s:>8} {hr610_s:>8} "
                  f"{r_s:>8}")

    # Overall depth buckets
    print(f"\n  Overall session depth vs hit rate:")
    for lo, hi, label in [(1, 1, "1 click"), (2, 2, "2 clicks"),
                           (3, 5, "3-5 clicks"), (6, 10, "6-10 clicks")]:
        bkt = df_users[(df_users["total_rounds"] >= lo) & (df_users["total_rounds"] <= hi)]
        if len(bkt) == 0:
            continue
        hr = bkt["had_hit"].mean()
        print(f"    {label:<12}: {len(bkt):>5,} users, HR={hr:.2%}")

    # ── D. Recommendation List Churn ──────────────────────────────────
    print("\n" + "=" * 70)
    print("D. RECOMMENDATION LIST CHURN")
    print("=" * 70)

    churn_data = df_events[df_events["rec_list_churn"].notna()]

    print(f"\n{'Group':<30} {'Seg':<12} {'N_events':>9} "
          f"{'MeanChurn':>10} {'Churn@Hit':>10} {'Churn@Miss':>10}")
    print("-" * 90)

    for cid in groups:
        for seg in segments:
            mask = (churn_data["cluster"] == cid) & (churn_data["segment"] == seg)
            sub = churn_data[mask]
            if len(sub) < 5:
                continue

            mean_churn = sub["rec_list_churn"].mean()
            hit_churn = sub[sub["is_hit"]]["rec_list_churn"].mean() if sub["is_hit"].sum() > 0 else np.nan
            miss_churn = sub[~sub["is_hit"]]["rec_list_churn"].mean() if (~sub["is_hit"]).sum() > 0 else np.nan

            name = CLUSTER_NAMES.get(cid, "Unknown")
            hc_s = f"{hit_churn:.0%}" if not np.isnan(hit_churn) else "--"
            mc_s = f"{miss_churn:.0%}" if not np.isnan(miss_churn) else "--"
            print(f"{name:<30} {seg:<12} {len(sub):>9,} "
                  f"{mean_churn:>10.0%} {hc_s:>10} {mc_s:>10}")

    # Overall churn by round
    print(f"\n  Rec-list churn by round (overall):")
    print(f"  {'Round':<8} {'Events':>8} {'MeanChurn':>10}")
    print(f"  {'-'*30}")
    for r in range(2, MAX_ROUNDS + 1):
        sub = churn_data[churn_data["round"] == r]
        if len(sub) == 0:
            break
        print(f"  {r:<8} {len(sub):>8,} {sub['rec_list_churn'].mean():>9.0%}")

    # ── Summary cross-tab ─────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("SUMMARY: CLUSTER x SEGMENT CROSS-TAB")
    print("=" * 70)

    print(f"\n{'Group':<25} {'Seg':<12} {'Users':>6} {'Depth':>6} "
          f"{'BR':>5} {'HR':>6} {'Jac':>5} {'Churn':>6} {'GS_end':>6}")
    print("-" * 90)

    for cid in groups:
        for seg in segments:
            mask_u = (df_users["cluster"] == cid) & (df_users["segment"] == seg)
            sub_u = df_users[mask_u]
            if len(sub_u) < 5:
                continue

            mask_e = (df_events["cluster"] == cid) & (df_events["segment"] == seg)
            sub_e = df_events[mask_e]

            depth = sub_u["total_rounds"].mean()
            br = sub_e["is_bounce"].mean() if len(sub_e) > 0 else np.nan
            hr = sub_u["had_hit"].mean()
            jac = sub_u["mean_jaccard"].dropna().mean() if sub_u["mean_jaccard"].notna().sum() > 0 else np.nan
            ch_data = sub_e[sub_e["rec_list_churn"].notna()]
            churn = ch_data["rec_list_churn"].mean() if len(ch_data) > 0 else np.nan
            gs = sub_u["final_genre_set_size"].mean()

            name = CLUSTER_NAMES.get(cid, "Unknown")
            jac_s = f"{jac:.2f}" if not np.isnan(jac) else "--"
            churn_s = f"{churn:.0%}" if not np.isnan(churn) else "--"
            br_s = f"{br:.0%}" if not np.isnan(br) else "--"
            print(f"{name:<25} {seg:<12} {len(sub_u):>6} {depth:>6.1f} "
                  f"{br_s:>5} {hr:>5.0%} {jac_s:>5} {churn_s:>6} {gs:>6.1f}")

    elapsed = time.time() - t0
    print(f"\n[sbp] COMPLETE in {elapsed:.0f}s")


if __name__ == "__main__":
    run()
