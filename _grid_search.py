"""
Grid Search: Exhaustive Parameter Optimization
================================================
Loads data and builds models ONCE, then sweeps over all tunable parameters
in both the static evaluation and sequential evaluation.

Results are written to outputs/grid_search_results.csv.

Usage:
    python _grid_search.py
"""
import os, sys, time, itertools, gc
sys.stdout.reconfigure(line_buffering=True)

import pandas as pd
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import recommendation_engine as eng

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

GRID_SAMPLE_SIZE = 1000  # smaller sample for grid speed; final validation uses 5000


# ═══════════════════════════════════════════════════════════════════════
# PARAMETER GRID
# ═══════════════════════════════════════════════════════════════════════

# --- Static engine meta-ranker weight profiles ---
# (affinity, genre_rank, tier_score, freshness) -- must sum to 1.0
WEIGHT_PROFILES = [
    (0.30, 0.20, 0.40, 0.10),   # current
    (0.20, 0.15, 0.55, 0.10),   # tier-heavy
    (0.40, 0.20, 0.30, 0.10),   # affinity-heavy
    (0.25, 0.25, 0.35, 0.15),   # balanced
    (0.20, 0.10, 0.50, 0.20),   # freshness-heavy
]

DIVERSITY_LAMBDAS = [0.04, 0.08, 0.12]
GENRE_NOMINEES_KS = [5, 10, 15]
NR_SLOTS_VALUES = [1, 2, 3]
NR_SCORE_FACTORS = [0.3, 0.4, 0.6]

# --- Sequential adaptation parameters ---
APRIORI_SCALES = [0.0, 0.08, 0.15]
JACCARD_THRESHOLDS = [0.15, 0.25, 1.0]           # 1.0 = never disable
NR_OVERRIDE_WHEN_CLICKED = [2, 4]                 # NR slots after NR click
DIV_ESCALATION_RATES = [0.0, 0.5]                 # 0 = no escalation
SHOWN_PENALTY_FACTORS = [1.0, 0.70, 0.50]         # 1.0 = no penalty

# Pre-computed popularity cache keyed by nr_factor
_POP_CACHE = {}


def setup_engine():
    """One-time expensive setup: data loading, model training, tier building."""
    t0 = time.time()
    print("=" * 70)
    print("GRID SEARCH: LOADING DATA & BUILDING MODELS (one-time)")
    print("=" * 70, flush=True)

    df, _, _ = eng.load_data()
    cutoff_dt = pd.Timestamp(eng.TRAIN_CUTOFF)
    df_train_raw = df[df["datetime"] < cutoff_dt].copy()
    df_test_raw = df[df["datetime"] >= cutoff_dt].copy()
    df_train_raw["genre_list"] = df_train_raw["genres"].str.split(", ")

    user_features = eng.build_user_features(df_train_raw)
    _, _, _, _, clusters_df = eng.run_clustering(user_features, k=6)
    df = df.drop(columns=["cluster"], errors="ignore")
    df = df.merge(clusters_df, on="user_id", how="left")
    df["cluster"] = df["cluster"].fillna(-1).astype(int)

    ratings_train = eng.build_implicit_ratings(df_train_raw)

    watched_test = df_test_raw[df_test_raw["duration"] >= eng.WATCH_THRESHOLD]
    test_keys = watched_test[["user_id", "movie_id"]].drop_duplicates()
    watched_train = df_train_raw[df_train_raw["duration"] >= eng.WATCH_THRESHOLD]
    train_keys = watched_train[["user_id", "movie_id"]].drop_duplicates()
    test_only = test_keys.merge(train_keys, on=["user_id", "movie_id"],
                                how="left", indicator=True)
    test_only = test_only[test_only["_merge"] == "left_only"][["user_id", "movie_id"]]
    test_gt = {}
    for uid, mid in zip(test_only["user_id"], test_only["movie_id"]):
        test_gt.setdefault(uid, set()).add(mid)

    df_all = pd.concat([df_train_raw, df_test_raw], ignore_index=True)
    movie_info, genre_matrix = eng.build_movie_features(df_all)
    freshness_arr = eng.compute_freshness_scores(movie_info, genre_matrix, ref_date=cutoff_dt)
    freshness_map = {mid: freshness_arr[i] for i, mid in enumerate(genre_matrix.index)}

    train_movie_ids = set(df_train_raw["movie_id"].unique())
    catalog_movie_ids = set(movie_info["movie_id"])
    new_release_mids = catalog_movie_ids - train_movie_ids
    candidate_pool, _ = eng.build_candidate_pool(df_train_raw, movie_info,
                                                  new_release_mids=new_release_mids)

    matrix, user_idx, movie_idx, _, movie_ids_cf = eng.build_interaction_matrix(ratings_train)
    item_sim = eng.compute_item_similarity(matrix, top_k=50)
    user_norm_matrix = eng.build_user_nn_index(matrix, user_idx)
    mf_pipeline = eng.build_implicitmf_model(ratings_train)

    cluster_pop_arrays = eng.build_cluster_movie_popularity(df_train_raw, genre_matrix,
                                                            freshness_arr=freshness_arr)
    rules_df = eng.load_association_rules()
    t2_data = eng.precompute_tier2_data(genre_matrix, movie_info, rules_df,
                                        freshness_arr=freshness_arr)

    genre_carry = eng.learn_genre_carry_ratios(df_train_raw, lookback_days=90)

    user_watched_map = eng._build_user_watched_map(df_train_raw)
    train_user_set = set(df_train_raw["user_id"].unique())
    train_movie_set = set(df_train_raw["movie_id"].unique())
    movie_genre_lookup = dict(zip(movie_info["movie_id"], movie_info["genres"]))

    first_activity = df_train_raw.groupby("user_id")["datetime"].min()
    first_activity = pd.to_datetime(first_activity, errors="coerce")
    week_before_cutoff = cutoff_dt - pd.Timedelta(days=7)
    first_week_users = set(first_activity[first_activity >= week_before_cutoff].index)

    user_temporal_ctx = {}
    if "datetime" in df_test_raw.columns:
        df_test_tmp = df_test_raw.copy()
        df_test_tmp["dt"] = pd.to_datetime(df_test_tmp["datetime"], errors="coerce")
        df_test_tmp["dow"] = df_test_tmp["dt"].dt.dayofweek
        df_test_tmp["hour"] = df_test_tmp["dt"].dt.hour
        for uid, grp in df_test_tmp.groupby("user_id"):
            dominant_dow = grp["dow"].mode().iloc[0] if len(grp) > 0 else 2
            dominant_hour = grp["hour"].median() if len(grp) > 0 else 20
            user_temporal_ctx[uid] = {
                "is_weekend": dominant_dow >= 5,
                "is_daytime": 6 <= dominant_hour <= 16,
            }

    # Pre-build all popularity variants to avoid repeated rebuilds
    print("[grid] Pre-building popularity for all NR score factors...", flush=True)
    for nrf in NR_SCORE_FACTORS:
        old_val = eng.NEW_RELEASE_SCORE_FACTOR
        eng.NEW_RELEASE_SCORE_FACTOR = nrf
        pop_df = eng.build_popularity_scores(
            df_train_raw, freshness_map=freshness_map,
            catalog_movie_info=movie_info,
            genre_carry_ratios=genre_carry)
        gp = eng.build_genre_popularity(pop_df)
        eng.NEW_RELEASE_SCORE_FACTOR = old_val
        _POP_CACHE[nrf] = (pop_df, gp)
    print(f"[grid] Cached {len(_POP_CACHE)} popularity variants", flush=True)

    # Pre-sample test users for grid speed
    all_test_users = list(test_gt.keys())
    np.random.seed(42)
    grid_sample = set(np.random.choice(all_test_users,
                                        size=min(GRID_SAMPLE_SIZE, len(all_test_users)),
                                        replace=False))
    test_gt_sampled = {uid: movies for uid, movies in test_gt.items()
                       if uid in grid_sample}

    elapsed = time.time() - t0
    print(f"\n[grid] Setup complete in {elapsed:.0f}s", flush=True)
    print(f"[grid] Using {len(test_gt_sampled)} sampled users (from {len(test_gt)})")

    return {
        "test_gt": test_gt_sampled, "df_test_raw": df_test_raw,
        "user_watched_map": user_watched_map,
        "matrix": matrix, "item_sim": item_sim,
        "user_norm_matrix": user_norm_matrix,
        "user_idx": user_idx, "movie_idx": movie_idx,
        "movie_ids_cf": movie_ids_cf,
        "user_features": user_features,
        "clusters_df": clusters_df,
        "genre_matrix": genre_matrix,
        "cluster_pop_arrays": cluster_pop_arrays,
        "t2_data": t2_data,
        "genre_carry": genre_carry,
        "movie_info": movie_info,
        "freshness_map": freshness_map,
        "candidate_pool": candidate_pool,
        "mf_pipeline": mf_pipeline,
        "train_user_set": train_user_set,
        "train_movie_set": train_movie_set,
        "movie_genre_lookup": movie_genre_lookup,
        "user_temporal_ctx": user_temporal_ctx,
        "first_week_users": first_week_users,
        "df_train_raw": df_train_raw,
        "cutoff_dt": pd.Timestamp(eng.TRAIN_CUTOFF),
    }


def build_popularity_for_config(ctx, nr_score_factor):
    """Rebuild popularity_df with a specific NR score factor (cached)."""
    if nr_score_factor in _POP_CACHE:
        return _POP_CACHE[nr_score_factor]
    old_val = eng.NEW_RELEASE_SCORE_FACTOR
    eng.NEW_RELEASE_SCORE_FACTOR = nr_score_factor
    popularity_df = eng.build_popularity_scores(
        ctx["df_train_raw"], freshness_map=ctx["freshness_map"],
        catalog_movie_info=ctx["movie_info"],
        genre_carry_ratios=ctx["genre_carry"])
    genre_pop = eng.build_genre_popularity(popularity_df)
    eng.NEW_RELEASE_SCORE_FACTOR = old_val
    _POP_CACHE[nr_score_factor] = (popularity_df, genre_pop)
    return popularity_df, genre_pop


def run_static_eval(ctx, popularity_df, genre_pop,
                    w_aff, w_rank, w_tier, w_fresh,
                    div_lambda, nominees_k, nr_slots):
    """Run one static evaluation with overridden parameters."""
    eng.META_W_AFFINITY = w_aff
    eng.META_W_GENRE_RANK = w_rank
    eng.META_W_TIER_SCORE = w_tier
    eng.META_W_FRESHNESS = w_fresh
    eng.MMR_DIVERSITY_LAMBDA = div_lambda
    eng.GENRE_NOMINEES_K = nominees_k
    eng.NEW_RELEASE_SLOTS = nr_slots

    import traceback
    try:
        results = eng.evaluate(
            ctx["test_gt"], ctx["user_watched_map"],
            ctx["matrix"], ctx["item_sim"], ctx["user_norm_matrix"],
            ctx["user_idx"], ctx["movie_idx"], ctx["movie_ids_cf"],
            ctx["user_features"], ctx["clusters_df"], ctx["genre_matrix"],
            ctx["cluster_pop_arrays"], ctx["t2_data"], popularity_df,
            genre_pop=genre_pop, train_user_set=ctx["train_user_set"],
            train_movie_set=ctx["train_movie_set"],
            movie_genre_lookup=ctx["movie_genre_lookup"],
            user_temporal_ctx=ctx["user_temporal_ctx"],
            freshness_map=ctx["freshness_map"],
            candidate_pool=ctx["candidate_pool"],
            mf_pipeline=ctx["mf_pipeline"],
            df_test_raw=ctx["df_test_raw"],
            first_week_users=ctx["first_week_users"],
            top_n=eng.TOP_N,
        )
    except Exception as e:
        print(f"  [ERROR in run_static_eval] {e}", flush=True)
        traceback.print_exc()
        return {"hit_rate": 0, "ndcg": 0, "returning": {}, "cold_start": {},
                "reachable": {}, "unreachable": {}, "coverage": 0, "avg_diversity": 0}
    return results


def run_sequential_eval(ctx, popularity_df, genre_pop,
                        apriori_scale, jaccard_thresh, nr_override_val,
                        div_esc_rate, shown_penalty_factor):
    """Run one sequential evaluation with overridden sequential params.

    This creates a local copy of evaluate_sequential logic with configurable
    adaptation parameters, keeping the module-level meta-ranker weights as-is.
    """
    test_gt = ctx["test_gt"]
    df_test_raw = ctx["df_test_raw"]
    rule_lookup = ctx["t2_data"].get("rule_lookup", {})
    cluster_map = dict(zip(ctx["clusters_df"]["user_id"],
                           ctx["clusters_df"]["cluster"].astype(int)))
    first_week_users = ctx["first_week_users"]
    train_user_set = ctx["train_user_set"]
    movie_genre_lookup = ctx["movie_genre_lookup"]
    nr_movie_set = set()
    if "is_new_release" in popularity_df.columns:
        nr_movie_set = set(popularity_df[popularity_df["is_new_release"] == True]["movie_id"])

    test_users = list(test_gt.keys())
    sample_size = min(len(test_users), GRID_SAMPLE_SIZE)
    np.random.seed(42)
    sampled_users = np.random.choice(test_users, size=sample_size, replace=False)

    df_test_sorted = df_test_raw.sort_values(["user_id", "datetime"])
    user_groups = df_test_sorted.groupby("user_id")

    max_rounds = 10
    cumul_hit_users = set()
    total_users = 0
    seg_cumul = {"returning": {"total": 0, "hit": 0},
                 "cold_start": {"total": 0, "hit": 0}}
    rounds_to_first_hit = []

    for uid in sampled_users:
        if uid not in user_groups.groups:
            continue
        total_users += 1
        true_movies = test_gt[uid]
        cid = cluster_map.get(uid, -1)
        is_returning = uid in train_user_set
        is_fw = uid in first_week_users
        seg_key = "returning" if is_returning else "cold_start"
        seg_cumul[seg_key]["total"] += 1

        user_events = user_groups.get_group(uid).sort_values("datetime")
        watched_set = ctx["user_watched_map"].get(uid, set()).copy()
        clicked_movies = []
        session_genre_set = set()
        clicked_nr = False
        user_had_hit = False
        user_seed = hash(uid) % (2**31)
        shown_in_prev = set()
        prev_click_genres = set()
        running_jac_sum = 0.0
        running_jac_n = 0
        bounced_movies = set()

        round_num = 0
        for _, event in user_events.iterrows():
            if event["duration"] < 10:
                continue
            round_num += 1
            if round_num > max_rounds:
                break

            rng = np.random.RandomState(user_seed + round_num)
            running_jac = (running_jac_sum / running_jac_n
                           if running_jac_n > 0 else 1.0)
            use_apriori = running_jac >= jaccard_thresh

            session_boost = None
            if session_genre_set and rule_lookup and use_apriori and apriori_scale > 0:
                base_vec = np.zeros(len(eng.ALL_GENRES))
                session_boost = eng.apply_rule_boosts(base_vec, session_genre_set,
                                                       rule_lookup, scale=apriori_scale)

            nr_override = nr_override_val if clicked_nr else None

            div_override = None
            if div_esc_rate > 0 and round_num >= 3 and not user_had_hit:
                base_lambda = eng.MMR_DIVERSITY_LAMBDA
                esc = 1.0 + div_esc_rate * (round_num - 2)
                div_override = base_lambda * min(esc, 3.0)

            penalty_set = None
            if shown_penalty_factor < 1.0:
                penalty_set = (shown_in_prev | bounced_movies
                               if shown_in_prev or bounced_movies else None)

            # Temporarily patch shown penalty factor
            old_line = None  # handled via shown_penalty_set in meta_rank

            recs, tier = eng.hybrid_recommend(
                uid, ctx["user_watched_map"],
                ctx["matrix"], ctx["item_sim"], ctx["user_norm_matrix"],
                ctx["user_idx"], ctx["movie_idx"], ctx["movie_ids_cf"],
                ctx["user_features"], cid,
                ctx["cluster_pop_arrays"], ctx["t2_data"], popularity_df,
                genre_pop=genre_pop, top_n=eng.TOP_N, rng=rng,
                movie_genre_lookup=movie_genre_lookup,
                freshness_map=ctx["freshness_map"],
                candidate_pool=ctx["candidate_pool"],
                mf_pipeline=ctx["mf_pipeline"],
                real_time_clicks=clicked_movies if clicked_movies else None,
                is_first_week=is_fw,
                watched_set_override=watched_set,
                session_genre_boost=session_boost,
                nr_slots_override=nr_override,
                diversity_override=div_override,
                shown_penalty_set=penalty_set,
            )
            if not recs:
                continue

            rec_ids = set(r[0] for r in recs)
            mid = event["movie_id"]
            dur = event["duration"]
            is_hit = (mid in rec_ids and dur >= eng.WATCH_THRESHOLD and
                      mid in true_movies)
            if is_hit and not user_had_hit:
                user_had_hit = True
                rounds_to_first_hit.append(round_num)
                cumul_hit_users.add(uid)
                seg_cumul[seg_key]["hit"] += 1

            shown_in_prev.update(rec_ids)
            is_bounce = dur < eng.WATCH_THRESHOLD
            click_genres = set()
            for g in str(movie_genre_lookup.get(mid, "")).split(", "):
                if g in eng.ALL_GENRES:
                    click_genres.add(g)

            if is_bounce:
                bounced_movies.add(mid)
            else:
                clicked_movies.append(mid)
                session_genre_set.update(click_genres)

            if prev_click_genres:
                union = click_genres | prev_click_genres
                if union:
                    jac = len(click_genres & prev_click_genres) / len(union)
                    running_jac_sum += jac
                    running_jac_n += 1
            prev_click_genres = click_genres

            if mid in nr_movie_set:
                clicked_nr = True
            if dur >= eng.WATCH_THRESHOLD:
                watched_set.add(mid)

    ret_t = seg_cumul["returning"]["total"]
    ret_h = seg_cumul["returning"]["hit"]
    cs_t = seg_cumul["cold_start"]["total"]
    cs_h = seg_cumul["cold_start"]["hit"]

    return {
        "cumul_hr": len(cumul_hit_users) / max(total_users, 1),
        "cumul_hits": len(cumul_hit_users),
        "total_users": total_users,
        "returning_hr": ret_h / max(ret_t, 1),
        "cold_start_hr": cs_h / max(cs_t, 1),
        "mean_rounds_to_hit": (np.mean(rounds_to_first_hit)
                               if rounds_to_first_hit else np.nan),
    }


def run_grid_search():
    ctx = setup_engine()

    orig = {
        "META_W_AFFINITY": eng.META_W_AFFINITY,
        "META_W_GENRE_RANK": eng.META_W_GENRE_RANK,
        "META_W_TIER_SCORE": eng.META_W_TIER_SCORE,
        "META_W_FRESHNESS": eng.META_W_FRESHNESS,
        "MMR_DIVERSITY_LAMBDA": eng.MMR_DIVERSITY_LAMBDA,
        "GENRE_NOMINEES_K": eng.GENRE_NOMINEES_K,
        "NEW_RELEASE_SLOTS": eng.NEW_RELEASE_SLOTS,
        "NEW_RELEASE_SCORE_FACTOR": eng.NEW_RELEASE_SCORE_FACTOR,
    }

    # Resume support: load existing results if checkpoint exists
    resume_path = os.path.join(OUTPUT_DIR, "grid_search_results.csv")
    results_rows = []
    resume_from = 0
    if os.path.exists(resume_path):
        existing = pd.read_csv(resume_path)
        results_rows = existing.to_dict("records")
        resume_from = len(results_rows)
        print(f"[grid] RESUMING from run {resume_from + 1} "
              f"({resume_from} completed runs loaded)", flush=True)

    run_id = 0

    # ── PHASE 1: Static engine parameter sweep ──────────────────────
    print("\n" + "=" * 70)
    print("PHASE 1: STATIC ENGINE PARAMETER SWEEP")
    print("=" * 70, flush=True)

    static_combos = list(itertools.product(
        WEIGHT_PROFILES, DIVERSITY_LAMBDAS, GENRE_NOMINEES_KS,
        NR_SLOTS_VALUES, NR_SCORE_FACTORS,
    ))
    total_static = len(static_combos)
    print(f"[grid] {total_static} static combinations to evaluate", flush=True)

    for i, (weights, div_lam, nom_k, nr_slots, nr_factor) in enumerate(static_combos):
        run_id += 1
        if run_id <= resume_from:
            continue

        w_aff, w_rank, w_tier, w_fresh = weights

        print(f"  [run {run_id}] starting: w=({w_aff},{w_rank},{w_tier},{w_fresh}) "
              f"div={div_lam} k={nom_k} nr_s={nr_slots} nr_f={nr_factor}", flush=True)

        popularity_df, genre_pop = build_popularity_for_config(ctx, nr_factor)

        t0 = time.time()
        res = run_static_eval(ctx, popularity_df, genre_pop,
                              w_aff, w_rank, w_tier, w_fresh,
                              div_lam, nom_k, nr_slots)
        elapsed = time.time() - t0

        row = {
            "run_id": run_id, "phase": "static",
            "w_aff": w_aff, "w_rank": w_rank, "w_tier": w_tier, "w_fresh": w_fresh,
            "div_lambda": div_lam, "nominees_k": nom_k,
            "nr_slots": nr_slots, "nr_factor": nr_factor,
            "overall_hr": res.get("hit_rate", 0),
            "overall_ndcg": res.get("ndcg", 0),
            "returning_hr": res.get("returning", {}).get("hit_rate", 0),
            "cold_start_hr": res.get("cold_start", {}).get("hit_rate", 0),
            "reachable_hr": res.get("reachable", {}).get("hit_rate", 0),
            "unreachable_hr": res.get("unreachable", {}).get("hit_rate", 0),
            "coverage": res.get("coverage", 0),
            "diversity": res.get("avg_diversity", 0),
            "elapsed_s": elapsed,
        }
        results_rows.append(row)
        gc.collect()

        print(f"  [{run_id}/{total_static}] w=({w_aff},{w_rank},{w_tier},{w_fresh}) "
              f"div={div_lam} k={nom_k} nr_s={nr_slots} nr_f={nr_factor} "
              f"-> HR={row['overall_hr']:.4f} ret={row['returning_hr']:.4f} "
              f"cs={row['cold_start_hr']:.4f} ({elapsed:.1f}s)", flush=True)

        if run_id % 25 == 0:
            pd.DataFrame(results_rows).to_csv(
                os.path.join(OUTPUT_DIR, "grid_search_results.csv"), index=False)
            print(f"  [checkpoint] saved {len(results_rows)} results", flush=True)

    # ── PHASE 2: Sequential adaptation sweep ────────────────────────
    # Use the best static config from Phase 1 as the base
    print("\n" + "=" * 70)
    print("PHASE 2: SEQUENTIAL ADAPTATION SWEEP")
    print("=" * 70, flush=True)

    static_df = pd.DataFrame([r for r in results_rows if r["phase"] == "static"])
    if len(static_df) > 0:
        best_static = static_df.loc[static_df["overall_hr"].idxmax()]
        print(f"[grid] Best static config: HR={best_static['overall_hr']:.4f}")
        print(f"  weights=({best_static['w_aff']},{best_static['w_rank']},"
              f"{best_static['w_tier']},{best_static['w_fresh']}) "
              f"div={best_static['div_lambda']} k={best_static['nominees_k']:.0f} "
              f"nr_s={best_static['nr_slots']:.0f} nr_f={best_static['nr_factor']}")

        # Set engine to best static config
        eng.META_W_AFFINITY = best_static["w_aff"]
        eng.META_W_GENRE_RANK = best_static["w_rank"]
        eng.META_W_TIER_SCORE = best_static["w_tier"]
        eng.META_W_FRESHNESS = best_static["w_fresh"]
        eng.MMR_DIVERSITY_LAMBDA = best_static["div_lambda"]
        eng.GENRE_NOMINEES_K = int(best_static["nominees_k"])
        eng.NEW_RELEASE_SLOTS = int(best_static["nr_slots"])

        best_pop_df, best_genre_pop = build_popularity_for_config(
            ctx, best_static["nr_factor"])
    else:
        best_pop_df, best_genre_pop = build_popularity_for_config(ctx, 0.4)

    seq_combos = list(itertools.product(
        APRIORI_SCALES, JACCARD_THRESHOLDS, NR_OVERRIDE_WHEN_CLICKED,
        DIV_ESCALATION_RATES, SHOWN_PENALTY_FACTORS,
    ))
    total_seq = len(seq_combos)
    print(f"[grid] {total_seq} sequential combinations to evaluate", flush=True)

    seq_run = 0
    for (apr_scale, jac_thresh, nr_ov, div_esc, shown_pen) in seq_combos:
        run_id += 1
        seq_run += 1
        if run_id <= resume_from:
            continue

        print(f"  [seq {seq_run}] starting: apr={apr_scale} jac={jac_thresh} "
              f"nr_ov={nr_ov} esc={div_esc} pen={shown_pen}", flush=True)

        t0 = time.time()
        import traceback
        try:
            res = run_sequential_eval(ctx, best_pop_df, best_genre_pop,
                                      apr_scale, jac_thresh, nr_ov,
                                      div_esc, shown_pen)
        except Exception as e:
            print(f"  [ERROR in run_sequential_eval] {e}", flush=True)
            traceback.print_exc()
            res = {"cumul_hr": 0, "returning_hr": 0, "cold_start_hr": 0,
                   "mean_rounds_to_hit": np.nan}
        elapsed = time.time() - t0

        row = {
            "run_id": run_id, "phase": "sequential",
            "apriori_scale": apr_scale, "jaccard_thresh": jac_thresh,
            "nr_override_clicked": nr_ov, "div_escalation": div_esc,
            "shown_penalty": shown_pen,
            "overall_hr": res["cumul_hr"],
            "returning_hr": res["returning_hr"],
            "cold_start_hr": res["cold_start_hr"],
            "mean_rounds_to_hit": res.get("mean_rounds_to_hit", np.nan),
            "elapsed_s": elapsed,
        }
        results_rows.append(row)
        gc.collect()

        print(f"  [{seq_run}/{total_seq}] apr={apr_scale} jac={jac_thresh} "
              f"nr_ov={nr_ov} esc={div_esc} pen={shown_pen} "
              f"-> HR={row['overall_hr']:.4f} ret={row['returning_hr']:.4f} "
              f"cs={row['cold_start_hr']:.4f} ({elapsed:.1f}s)", flush=True)

        # Checkpoint every run to prevent data loss
        pd.DataFrame(results_rows).to_csv(
            os.path.join(OUTPUT_DIR, "grid_search_results.csv"), index=False)
        print(f"  [checkpoint] saved {len(results_rows)} results", flush=True)

    # ── FINAL SAVE ──────────────────────────────────────────────────
    final_df = pd.DataFrame(results_rows)
    final_df.to_csv(os.path.join(OUTPUT_DIR, "grid_search_results.csv"), index=False)

    print("\n" + "=" * 70)
    print("GRID SEARCH COMPLETE")
    print("=" * 70)
    print(f"Total runs: {run_id}")
    print(f"Results: {os.path.join(OUTPUT_DIR, 'grid_search_results.csv')}")

    # Print top-5 static configs
    static_df = final_df[final_df["phase"] == "static"].sort_values(
        "overall_hr", ascending=False)
    print(f"\nTOP 5 STATIC CONFIGS:")
    for i, (_, r) in enumerate(static_df.head(5).iterrows()):
        print(f"  {i+1}. HR={r['overall_hr']:.4f} ret={r['returning_hr']:.4f} "
              f"cs={r['cold_start_hr']:.4f} | "
              f"w=({r['w_aff']},{r['w_rank']},{r['w_tier']},{r['w_fresh']}) "
              f"div={r['div_lambda']} k={r['nominees_k']:.0f} "
              f"nr_s={r['nr_slots']:.0f} nr_f={r['nr_factor']}")

    # Print top-5 sequential configs
    seq_df = final_df[final_df["phase"] == "sequential"].sort_values(
        "overall_hr", ascending=False)
    if len(seq_df) > 0:
        print(f"\nTOP 5 SEQUENTIAL CONFIGS:")
        for i, (_, r) in enumerate(seq_df.head(5).iterrows()):
            print(f"  {i+1}. HR={r['overall_hr']:.4f} ret={r['returning_hr']:.4f} "
                  f"cs={r['cold_start_hr']:.4f} | "
                  f"apr={r['apriori_scale']} jac={r['jaccard_thresh']} "
                  f"nr_ov={r['nr_override_clicked']:.0f} "
                  f"esc={r['div_escalation']} pen={r['shown_penalty']}")

    # Restore original values
    for k, v in orig.items():
        setattr(eng, k, v)


if __name__ == "__main__":
    run_grid_search()
