"""
Signal Ablation Study
======================
Systematically tests each unused signal's impact on recommendation quality.

Signals tested:
  S1  Cluster-specific association rules  (10,639 rules currently discarded)
  S2  Association rules in Tier 3         (rules only reach 3.6% of users via Tier 2)
  S3  Engagement-weighted CF              (watch duration weights implicit ratings)
  S4  Genre diversity-aware re-ranking    (entropy/concentration shape diversity)
  S5  Lifecycle-aware Tier 3 fallback     (recency_days, activity_trend shape fallback)
  S6  Duration-pattern personalisation    (bounce/full/extended viewers get different candidates)
  ALL Combined

Usage:
    python ablation_study.py
"""

import os
import sys
import time
import copy
import numpy as np
import pandas as pd
from collections import defaultdict
from scipy import sparse
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

from recommendation_engine import (
    load_data, build_implicit_ratings, build_movie_features,
    build_interaction_matrix, compute_item_similarity, build_user_nn_index,
    build_cluster_movie_popularity, load_association_rules, precompute_tier2_data,
    build_popularity_scores, build_genre_popularity,
    hybrid_recommend, _build_user_watched_map,
    tier1_recommend, tier1b_recommend, tier2_recommend, tier3_recommend,
    _normalize_scores, compute_freshness_scores,
    WATCH_THRESHOLD, TRAIN_CUTOFF, TOP_N, ALL_GENRES, CLUSTER_NAMES,
    GENRE_DECAY_LAMBDA, OVERALL_DECAY_LAMBDA, CF_MIN_MOVIES,
)
from feature_engineering import build_user_features
from user_clustering import run_clustering

OUTPUT_DIR = "outputs"


# ============================================================================
# S1: CLUSTER-SPECIFIC ASSOCIATION RULES
# ============================================================================

def load_cluster_rules():
    """Load ALL association rules including cluster-specific ones."""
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
    # Cluster-specific rules have higher precision for their target users
    # but only fire when the user's cluster matches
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

    print(f"[ablation] Loaded {len(overall)} overall + "
          f"{sum(len(v) for v in cluster_rules.values())} cluster-specific rule entries")
    return overall, cluster_rules


def build_t2_with_cluster_rules(genre_matrix, movie_info, overall_rules,
                                cluster_rules_lookup, freshness_arr=None):
    """Build Tier 2 data with both overall and cluster-specific rule lookups."""
    t2 = precompute_tier2_data(genre_matrix, movie_info, overall_rules,
                               freshness_arr=freshness_arr)
    t2["cluster_rule_lookups"] = cluster_rules_lookup
    return t2


def tier2_with_cluster_rules(user_id, user_features, cluster_id, cluster_pop_arrays,
                              t2_data, watched_set, top_n=TOP_N):
    """Tier 2 with cluster-specific rules added on top of overall rules."""
    if user_id not in user_features.index:
        return []

    user_row = user_features.loc[user_id]
    user_genre_vec = np.array([user_row.get(f"genre_{g.lower().replace('-', '')}", 0)
                               for g in ALL_GENRES])
    if user_genre_vec.sum() == 0:
        return []

    user_genre_norm = user_genre_vec / (np.linalg.norm(user_genre_vec) + 1e-9)
    genre_scores = t2_data["movie_genre_norm"] @ user_genre_norm

    has_freshness = t2_data["freshness_arr"].max() > 0
    if cluster_id >= 0:
        cluster_scores = cluster_pop_arrays.get(cluster_id, np.zeros(len(genre_scores)))
        if has_freshness:
            w_genre, w_cluster, w_rule, w_recency, w_fresh = 0.35, 0.15, 0.20, 0.10, 0.20
        else:
            w_genre, w_cluster, w_rule, w_recency, w_fresh = 0.40, 0.20, 0.25, 0.15, 0.0
    else:
        cluster_scores = np.zeros(len(genre_scores))
        if has_freshness:
            w_genre, w_cluster, w_rule, w_recency, w_fresh = 0.40, 0.0, 0.20, 0.10, 0.30
        else:
            w_genre, w_cluster, w_rule, w_recency, w_fresh = 0.50, 0.0, 0.30, 0.20, 0.0

    user_genres = set()
    for g in ALL_GENRES:
        col = f"genre_{g.lower().replace('-', '')}"
        if user_row.get(col, 0) > 0.05:
            user_genres.add(g)

    # Overall rules
    rule_scores = np.zeros(len(genre_scores))
    boosted_genres = {}
    for ant, consequents_list in t2_data["rule_lookup"].items():
        if ant.issubset(user_genres):
            for cons_genres, lift in consequents_list:
                for g in cons_genres:
                    if g in t2_data["genre_col_idx"] and g not in user_genres:
                        boosted_genres[g] = max(boosted_genres.get(g, 0), lift)

    # Cluster-specific rules (higher weight since they're more targeted)
    cluster_lookups = t2_data.get("cluster_rule_lookups", {})
    if cluster_id in cluster_lookups:
        for ant, consequents_list in cluster_lookups[cluster_id].items():
            if ant.issubset(user_genres):
                for cons_genres, lift in consequents_list:
                    for g in cons_genres:
                        if g in t2_data["genre_col_idx"] and g not in user_genres:
                            boosted_genres[g] = max(boosted_genres.get(g, 0), lift * 1.2)

    for g, lift in boosted_genres.items():
        g_idx = t2_data["genre_col_idx"][g]
        rule_scores += t2_data["movie_genre_mat"][:, g_idx] * min(lift - 1, 2.0) * 0.15
    if rule_scores.max() > 0:
        rule_scores = rule_scores / rule_scores.max()

    new_pref = user_row.get("new_release_share", 0.5)
    recency_scores = t2_data["recency_new"] if new_pref > 0.5 else t2_data["recency_neutral"]
    freshness_scores = t2_data["freshness_arr"]

    combined = (w_genre * genre_scores + w_cluster * cluster_scores +
                w_rule * rule_scores + w_recency * recency_scores +
                w_fresh * freshness_scores)

    mid_to_idx = t2_data["mid_to_idx"]
    for mid in watched_set:
        if mid in mid_to_idx:
            combined[mid_to_idx[mid]] = 0

    top_indices = np.argsort(combined)[::-1][:top_n]
    movie_ids_list = t2_data["movie_ids_list"]
    return [(movie_ids_list[i], combined[i]) for i in top_indices if combined[i] > 0]


# ============================================================================
# S2: ASSOCIATION RULES IN TIER 3
# ============================================================================

def tier3_with_rules(popularity_df, watched_set, top_n, user_genre_vec,
                     genre_pop, user_genres_set, rule_lookup, cluster_id,
                     cluster_rule_lookups):
    """Tier 3 with association rule boost injected into popularity scoring.
    Users who hit Tier 3 (96%) now get rule-driven genre boosts."""
    candidates = popularity_df[~popularity_df["movie_id"].isin(watched_set)].copy()

    if user_genre_vec is not None and np.any(user_genre_vec > 0):
        # Standard genre boost
        top_genre_indices = np.argsort(user_genre_vec)[::-1][:3]
        top_genres = [ALL_GENRES[i] for i in top_genre_indices if user_genre_vec[i] > 0]

        # Rule-derived genre boost: find genres the user hasn't watched but rules predict
        rule_boost_genres = set()
        if user_genres_set:
            for ant, consequents_list in rule_lookup.items():
                if ant.issubset(user_genres_set):
                    for cons_genres, lift in consequents_list:
                        for g in cons_genres:
                            if g not in user_genres_set and lift >= 2.0:
                                rule_boost_genres.add(g)

            if cluster_id in cluster_rule_lookups:
                for ant, consequents_list in cluster_rule_lookups[cluster_id].items():
                    if ant.issubset(user_genres_set):
                        for cons_genres, lift in consequents_list:
                            for g in cons_genres:
                                if g not in user_genres_set and lift >= 1.8:
                                    rule_boost_genres.add(g)

        all_boost_genres = set(top_genres) | rule_boost_genres
        if all_boost_genres and genre_pop is not None:
            genre_movie_ids = set()
            for g in all_boost_genres:
                if g in genre_pop:
                    genre_movie_ids.update(genre_pop[g]["movie_id"].values[:30])

            candidates["genre_boost"] = candidates["movie_id"].isin(genre_movie_ids).astype(float) * 0.5
            # Rule-derived genres get extra boost
            if rule_boost_genres:
                rule_movie_ids = set()
                for g in rule_boost_genres:
                    if g in genre_pop:
                        rule_movie_ids.update(genre_pop[g]["movie_id"].values[:20])
                candidates["rule_boost"] = candidates["movie_id"].isin(rule_movie_ids).astype(float) * 0.3
            else:
                candidates["rule_boost"] = 0.0

            candidates["boosted_score"] = (candidates["popularity_score"] +
                                           candidates["genre_boost"] +
                                           candidates["rule_boost"])
            candidates = candidates.sort_values("boosted_score", ascending=False)
            top = candidates.head(top_n)
            return [(row["movie_id"], row["boosted_score"]) for _, row in top.iterrows()]

    # Diversified fallback (unchanged)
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
# S3: ENGAGEMENT-WEIGHTED CF
# ============================================================================

def build_engagement_weighted_ratings(df, user_features):
    """Weight implicit ratings by user engagement quality.
    Heavy watchers (high watch_ratio, high completion) get amplified ratings."""
    watched = df[df["duration"] >= WATCH_THRESHOLD].copy()
    ratings = watched.groupby(["user_id", "movie_id"]).agg(
        total_duration=("duration", "sum"),
        n_sessions=("duration", "count"),
    ).reset_index()
    ratings["implicit_rating"] = (ratings["total_duration"] / 6300).clip(upper=1.0)

    # Engagement multiplier from user features
    if user_features is not None:
        eng_cols = ["watch_ratio", "avg_duration_sec"]
        available = [c for c in eng_cols if c in user_features.columns]
        if available:
            eng_mult = user_features[available].copy()
            if "watch_ratio" in eng_mult.columns:
                eng_mult["wr_mult"] = 0.5 + eng_mult["watch_ratio"]
            else:
                eng_mult["wr_mult"] = 1.0
            if "avg_duration_sec" in eng_mult.columns:
                max_dur = eng_mult["avg_duration_sec"].quantile(0.95)
                eng_mult["dur_mult"] = 0.5 + 0.5 * (eng_mult["avg_duration_sec"] / max_dur).clip(upper=1.0)
            else:
                eng_mult["dur_mult"] = 1.0
            eng_mult["multiplier"] = eng_mult["wr_mult"] * eng_mult["dur_mult"]
            eng_mult = eng_mult[["multiplier"]]
            ratings = ratings.merge(eng_mult, left_on="user_id", right_index=True, how="left")
            ratings["multiplier"] = ratings["multiplier"].fillna(1.0)
            ratings["implicit_rating"] = (ratings["implicit_rating"] * ratings["multiplier"]).clip(upper=1.0)
            ratings = ratings.drop(columns=["multiplier"])

    print(f"[ablation] Engagement-weighted ratings: {len(ratings):,}")
    return ratings


# ============================================================================
# S4: GENRE DIVERSITY-AWARE RE-RANKING
# ============================================================================

def diversity_rerank(recs, user_features, user_id, genre_matrix, top_n=TOP_N):
    """Re-rank recommendations considering user's genre diversity preference.
    High-entropy users want diverse recs; high-concentration users want focused recs."""
    if user_id not in user_features.index or len(recs) <= top_n:
        return recs

    user_row = user_features.loc[user_id]
    entropy = user_row.get("genre_entropy", 2.0)
    concentration = user_row.get("top_genre_concentration", 0.5)

    max_entropy = np.log2(len(ALL_GENRES))
    diversity_preference = entropy / max_entropy

    if diversity_preference > 0.6:
        return _mmr_rerank(recs, genre_matrix, top_n, lambda_param=0.4)
    elif diversity_preference < 0.3:
        return recs[:top_n]
    else:
        return _mmr_rerank(recs, genre_matrix, top_n, lambda_param=0.7)


def _mmr_rerank(recs, genre_matrix, top_n, lambda_param=0.5):
    """Maximal Marginal Relevance re-ranking for diversity."""
    mid_to_idx = {mid: i for i, mid in enumerate(genre_matrix.index)}
    gm_values = genre_matrix.values

    selected = []
    remaining = list(recs)

    selected.append(remaining.pop(0))

    while len(selected) < top_n and remaining:
        best_score = -1
        best_idx = 0
        sel_indices = [mid_to_idx[s[0]] for s in selected if s[0] in mid_to_idx]

        for i, (mid, score) in enumerate(remaining):
            if mid not in mid_to_idx:
                continue
            cidx = mid_to_idx[mid]
            relevance = score

            if sel_indices:
                cand_vec = gm_values[cidx].reshape(1, -1)
                sel_vecs = gm_values[sel_indices]
                sims = cosine_similarity(cand_vec, sel_vecs)[0]
                max_sim = sims.max() if len(sims) > 0 else 0
            else:
                max_sim = 0

            mmr = lambda_param * relevance - (1 - lambda_param) * max_sim
            if mmr > best_score:
                best_score = mmr
                best_idx = i

        selected.append(remaining.pop(best_idx))

    return selected[:top_n]


# ============================================================================
# S5: LIFECYCLE-AWARE TIER 3 FALLBACK
# ============================================================================

def tier3_lifecycle_aware(popularity_df, watched_set, top_n,
                          user_genre_vec, genre_pop, user_features, user_id):
    """Tier 3 that adapts based on user lifecycle stage.
    - Declining users (activity_trend < 0): get safe, proven popular movies
    - Growing users (activity_trend > 0): get more discovery-oriented picks
    - Recent users (low recency_days): get trending content
    - Dormant users (high recency_days): get 'best since you left' content
    """
    candidates = popularity_df[~popularity_df["movie_id"].isin(watched_set)].copy()

    has_features = user_id in user_features.index if user_features is not None else False
    if not has_features:
        return tier3_recommend(popularity_df, watched_set, top_n,
                               user_genre_vec=user_genre_vec, genre_pop=genre_pop)

    user_row = user_features.loc[user_id]
    recency = user_row.get("recency_days", 30)
    trend = user_row.get("activity_trend", 0)
    active_days = user_row.get("active_days", 1)
    lifespan = user_row.get("lifespan_days", 1)

    # Engagement tier determines strategy
    is_active = recency < 14
    is_growing = trend > 0.2
    is_declining = trend < -0.2

    # Base genre boost
    if user_genre_vec is not None and np.any(user_genre_vec > 0):
        top_genre_indices = np.argsort(user_genre_vec)[::-1][:3]
        top_genres = [ALL_GENRES[i] for i in top_genre_indices if user_genre_vec[i] > 0]

        if top_genres and genre_pop is not None:
            genre_movie_ids = set()
            for g in top_genres:
                if g in genre_pop:
                    n_pick = 40 if is_growing else 20
                    genre_movie_ids.update(genre_pop[g]["movie_id"].values[:n_pick])

            candidates["genre_boost"] = candidates["movie_id"].isin(genre_movie_ids).astype(float)

            # Growing users: stronger genre boost (more exploration)
            if is_growing:
                candidates["genre_boost"] *= 0.8
            # Declining users: milder boost (safer picks)
            elif is_declining:
                candidates["genre_boost"] *= 0.3
            else:
                candidates["genre_boost"] *= 0.5

            candidates["boosted_score"] = candidates["popularity_score"] + candidates["genre_boost"]
            candidates = candidates.sort_values("boosted_score", ascending=False)
            top = candidates.head(top_n)
            return [(row["movie_id"], row["boosted_score"]) for _, row in top.iterrows()]

    # Fallback
    pool = candidates.head(50)
    return [(row["movie_id"], row["popularity_score"]) for _, row in pool.head(top_n).iterrows()]


# ============================================================================
# S6: DURATION-PATTERN PERSONALISATION
# ============================================================================

def tier3_duration_aware(popularity_df, watched_set, top_n,
                         user_genre_vec, genre_pop, user_features, user_id,
                         movie_info):
    """Tier 3 that considers user's watching pattern.
    - Full-watchers (high dur_share_full/extended): boost longer, higher-rated content
    - Bouncers (high dur_share_bounce): boost shorter, accessible content
    """
    candidates = popularity_df[~popularity_df["movie_id"].isin(watched_set)].copy()

    has_features = user_id in user_features.index if user_features is not None else False
    if not has_features:
        return tier3_recommend(popularity_df, watched_set, top_n,
                               user_genre_vec=user_genre_vec, genre_pop=genre_pop)

    user_row = user_features.loc[user_id]
    full_share = user_row.get("dur_share_full", 0) + user_row.get("dur_share_extended", 0)
    bounce_share = user_row.get("dur_share_bounce", 0)

    # Boost movies with high watch_ratio for completionists
    if full_share > 0.3:
        wr_map = dict(zip(movie_info["movie_id"], movie_info["watch_ratio"]))
        candidates["wr"] = candidates["movie_id"].map(wr_map).fillna(0.5)
        candidates["quality_boost"] = candidates["wr"] * 0.3
    elif bounce_share > 0.7:
        wr_map = dict(zip(movie_info["movie_id"], movie_info["watch_ratio"]))
        candidates["wr"] = candidates["movie_id"].map(wr_map).fillna(0.5)
        candidates["quality_boost"] = (1 - candidates["wr"]) * 0.2
    else:
        candidates["quality_boost"] = 0.0

    # Genre boost (standard)
    if user_genre_vec is not None and genre_pop is not None and np.any(user_genre_vec > 0):
        top_genre_indices = np.argsort(user_genre_vec)[::-1][:3]
        top_genres = [ALL_GENRES[i] for i in top_genre_indices if user_genre_vec[i] > 0]
        if top_genres:
            genre_movie_ids = set()
            for g in top_genres:
                if g in genre_pop:
                    genre_movie_ids.update(genre_pop[g]["movie_id"].values[:30])
            candidates["genre_boost"] = candidates["movie_id"].isin(genre_movie_ids).astype(float) * 0.5
        else:
            candidates["genre_boost"] = 0.0
    else:
        candidates["genre_boost"] = 0.0

    candidates["final_score"] = (candidates["popularity_score"] +
                                 candidates["genre_boost"] +
                                 candidates["quality_boost"])
    candidates = candidates.sort_values("final_score", ascending=False)
    top = candidates.head(top_n)
    return [(row["movie_id"], row["final_score"]) for _, row in top.iterrows()]


# ============================================================================
# ENHANCED HYBRID RECOMMENDER
# ============================================================================

def hybrid_recommend_enhanced(user_id, user_watched_map, matrix, item_sim,
                              user_norm_matrix, user_idx, movie_idx, movie_ids_cf,
                              user_features, cluster_id, cluster_pop_arrays,
                              t2_data, popularity_df, genre_pop,
                              genre_matrix, movie_info,
                              cluster_rule_lookups=None,
                              enable_cluster_rules=False,
                              enable_rules_t3=False,
                              enable_diversity_rerank=False,
                              enable_lifecycle_t3=False,
                              enable_duration_t3=False,
                              top_n=TOP_N):
    """Enhanced hybrid recommender with configurable signal flags."""
    watched_set = user_watched_map.get(user_id, set())
    has_features = user_id in user_features.index if user_features is not None else False

    t1a_recs = []
    t1b_recs = []
    t2_recs = []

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

    # Tier 2: cluster-specific rules or standard
    if has_features:
        if enable_cluster_rules:
            t2_recs = tier2_with_cluster_rules(
                user_id, user_features, cluster_id, cluster_pop_arrays,
                t2_data, watched_set, top_n * 3)
        else:
            t2_recs = tier2_recommend(user_id, user_features, cluster_id,
                                      cluster_pop_arrays, t2_data, watched_set, top_n * 3)

    # Tier 3: enhanced versions
    user_genre_vec = None
    user_genres_set = set()
    if has_features:
        user_row = user_features.loc[user_id]
        user_genre_vec = np.array([
            user_row.get(f"genre_{g.lower().replace('-', '')}", 0) for g in ALL_GENRES
        ])
        for g in ALL_GENRES:
            col = f"genre_{g.lower().replace('-', '')}"
            if user_row.get(col, 0) > 0.05:
                user_genres_set.add(g)

    if enable_rules_t3 and user_genres_set:
        t3_recs = tier3_with_rules(
            popularity_df, watched_set, top_n * 3,
            user_genre_vec, genre_pop, user_genres_set,
            t2_data.get("rule_lookup", {}), cluster_id,
            cluster_rule_lookups or {})
    elif enable_lifecycle_t3:
        t3_recs = tier3_lifecycle_aware(
            popularity_df, watched_set, top_n * 3,
            user_genre_vec, genre_pop, user_features, user_id)
    elif enable_duration_t3:
        t3_recs = tier3_duration_aware(
            popularity_df, watched_set, top_n * 3,
            user_genre_vec, genre_pop, user_features, user_id, movie_info)
    else:
        t3_recs = tier3_recommend(popularity_df, watched_set, top_n * 3,
                                  user_genre_vec=user_genre_vec, genre_pop=genre_pop)

    # Normalise and blend
    t1a_scores = _normalize_scores(t1a_recs)
    t1b_scores = _normalize_scores(t1b_recs)
    t2_scores = _normalize_scores(t2_recs)
    t3_scores = _normalize_scores(t3_recs)

    has_t1a = bool(t1a_scores)
    has_t1b = bool(t1b_scores)
    has_t2 = bool(t2_scores)

    if has_t1a and has_t2:
        w1a, w1b, w2, w3 = 0.40, 0.15, 0.30, 0.15
        primary_tier = 1
    elif has_t1b and has_t2:
        w1a, w1b, w2, w3 = 0.0, 0.30, 0.45, 0.25
        primary_tier = 1
    elif has_t2:
        w1a, w1b, w2, w3 = 0.0, 0.0, 0.60, 0.40
        primary_tier = 2
    elif has_t1b:
        w1a, w1b, w2, w3 = 0.0, 0.45, 0.0, 0.55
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

    # Diversity re-ranking
    if enable_diversity_rerank and has_features:
        sorted_recs = diversity_rerank(sorted_recs, user_features, user_id,
                                       genre_matrix, top_n=top_n)

    return sorted_recs[:top_n], primary_tier


# ============================================================================
# EVALUATION
# ============================================================================

def evaluate_config(label, sampled_users, test_gt, user_watched_map,
                    matrix, item_sim, user_norm_matrix, user_idx, movie_idx,
                    movie_ids_cf, user_features, cluster_map,
                    cluster_pop_arrays, t2_data, popularity_df, genre_pop,
                    genre_matrix, movie_info,
                    cluster_rule_lookups=None,
                    train_user_set=None,
                    enable_cluster_rules=False,
                    enable_rules_t3=False,
                    enable_engagement_cf=False,
                    enable_diversity_rerank=False,
                    enable_lifecycle_t3=False,
                    enable_duration_t3=False):
    """Evaluate a single configuration and return metrics."""
    hits = 0
    ndcg_total = 0.0
    evaluated = 0
    all_recs = set()
    diversity_scores = []
    seg_acc = {seg: {"hits": 0, "ndcg": 0, "n": 0}
               for seg in ["returning", "cold_start"]}

    gm_vals = genre_matrix.values
    gm_idx = {mid: i for i, mid in enumerate(genre_matrix.index)}

    for uid in sampled_users:
        true_movies = test_gt[uid]
        cid = cluster_map.get(uid, -1)
        is_returning = train_user_set is not None and uid in train_user_set

        recs, tier = hybrid_recommend_enhanced(
            uid, user_watched_map, matrix, item_sim, user_norm_matrix,
            user_idx, movie_idx, movie_ids_cf, user_features, cid,
            cluster_pop_arrays, t2_data, popularity_df, genre_pop,
            genre_matrix, movie_info,
            cluster_rule_lookups=cluster_rule_lookups,
            enable_cluster_rules=enable_cluster_rules,
            enable_rules_t3=enable_rules_t3,
            enable_diversity_rerank=enable_diversity_rerank,
            enable_lifecycle_t3=enable_lifecycle_t3,
            enable_duration_t3=enable_duration_t3,
        )
        if not recs:
            continue

        rec_ids = [r[0] for r in recs]
        all_recs.update(rec_ids)
        evaluated += 1

        hit = any(mid in true_movies for mid in rec_ids)
        dcg = sum(1.0 / np.log2(rank + 2) for rank, mid in enumerate(rec_ids)
                  if mid in true_movies)
        idcg = sum(1.0 / np.log2(j + 2) for j in range(min(len(true_movies), TOP_N)))
        ndcg_val = dcg / idcg if idcg > 0 else 0

        if hit:
            hits += 1
        ndcg_total += ndcg_val

        seg = "returning" if is_returning else "cold_start"
        seg_acc[seg]["hits"] += (1 if hit else 0)
        seg_acc[seg]["ndcg"] += ndcg_val
        seg_acc[seg]["n"] += 1

        if len(rec_ids) >= 2:
            indices = [gm_idx[mid] for mid in rec_ids if mid in gm_idx]
            if len(indices) >= 2:
                rec_mat = gm_vals[indices]
                sim_mat = cosine_similarity(rec_mat)
                n = len(sim_mat)
                avg_sim = (sim_mat.sum() - n) / (n * (n - 1)) if n > 1 else 0
                diversity_scores.append(1 - avg_sim)

    hr = hits / evaluated if evaluated else 0
    ndcg_avg = ndcg_total / evaluated if evaluated else 0
    coverage = len(all_recs) / len(gm_idx) if gm_idx else 0
    diversity = np.mean(diversity_scores) if diversity_scores else 0

    ret_hr = seg_acc["returning"]["hits"] / seg_acc["returning"]["n"] if seg_acc["returning"]["n"] else 0
    cs_hr = seg_acc["cold_start"]["hits"] / seg_acc["cold_start"]["n"] if seg_acc["cold_start"]["n"] else 0
    ret_n = seg_acc["returning"]["n"]
    cs_n = seg_acc["cold_start"]["n"]

    return {
        "label": label,
        "evaluated": evaluated,
        "hit_rate": hr,
        "ndcg": ndcg_avg,
        "coverage": coverage,
        "diversity": diversity,
        "unique_recs": len(all_recs),
        "returning_hr": ret_hr,
        "returning_n": ret_n,
        "cold_start_hr": cs_hr,
        "cold_start_n": cs_n,
    }


# ============================================================================
# MAIN
# ============================================================================

def run_ablation():
    t0 = time.time()
    print("=" * 70)
    print("SIGNAL ABLATION STUDY")
    print("=" * 70)

    df, _, _ = load_data()
    cutoff_dt = pd.Timestamp(TRAIN_CUTOFF)
    df_train = df[df["datetime"] < cutoff_dt].copy()
    df_test = df[df["datetime"] >= cutoff_dt].copy()
    df_train["genre_list"] = df_train["genres"].str.split(", ")

    print("\n[ablation] Building baseline components...", flush=True)
    user_features = build_user_features(df_train)
    _, _, _, _, clusters_df = run_clustering(user_features, k=6)
    cluster_map = dict(zip(clusters_df["user_id"], clusters_df["cluster"].astype(int)))
    df_train = df_train.drop(columns=["cluster"], errors="ignore")
    df_train = df_train.merge(clusters_df, on="user_id", how="left")
    df_train["cluster"] = df_train["cluster"].fillna(-1).astype(int)

    # Standard ratings
    ratings = build_implicit_ratings(df_train)
    matrix, user_idx, movie_idx, _, movie_ids_cf = build_interaction_matrix(ratings)
    item_sim = compute_item_similarity(matrix, top_k=50)
    user_norm_matrix = build_user_nn_index(matrix, user_idx)

    # Engagement-weighted ratings (S3)
    print("[ablation] Building engagement-weighted CF...", flush=True)
    eng_ratings = build_engagement_weighted_ratings(df_train, user_features)
    eng_matrix, eng_user_idx, eng_movie_idx, _, eng_movie_ids_cf = build_interaction_matrix(eng_ratings)
    eng_item_sim = compute_item_similarity(eng_matrix, top_k=50)
    eng_user_norm = build_user_nn_index(eng_matrix, eng_user_idx)

    # Full catalog
    df_all = pd.concat([df_train, df_test], ignore_index=True)
    movie_info, genre_matrix = build_movie_features(df_all)
    freshness_arr = compute_freshness_scores(movie_info, genre_matrix, ref_date=cutoff_dt)
    freshness_map = {mid: freshness_arr[i] for i, mid in enumerate(genre_matrix.index)}

    # Tier 2 + rules
    cluster_pop_arrays = build_cluster_movie_popularity(df_train, genre_matrix)
    overall_rules, cluster_rule_lookups = load_cluster_rules()
    t2_data = precompute_tier2_data(genre_matrix, movie_info, overall_rules,
                                    freshness_arr=freshness_arr)
    t2_data["cluster_rule_lookups"] = cluster_rule_lookups

    # Tier 3
    popularity_df = build_popularity_scores(df_train, freshness_map=freshness_map)
    genre_pop = build_genre_popularity(popularity_df)

    user_watched_map = _build_user_watched_map(df_train)

    # Test ground truth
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

    # ====================================================================
    # RUN ABLATION CONFIGURATIONS
    # ====================================================================
    configs = [
        ("BASELINE (current engine)",
         dict()),

        ("S1: + Cluster-specific rules",
         dict(enable_cluster_rules=True)),

        ("S2: + Rules in Tier 3",
         dict(enable_rules_t3=True)),

        ("S1+S2: + Both rule enhancements",
         dict(enable_cluster_rules=True, enable_rules_t3=True)),

        ("S4: + Diversity re-ranking (MMR)",
         dict(enable_diversity_rerank=True)),

        ("S5: + Lifecycle-aware Tier 3",
         dict(enable_lifecycle_t3=True)),

        ("S6: + Duration-pattern Tier 3",
         dict(enable_duration_t3=True)),

        ("ALL: S1+S2+S4+S5",
         dict(enable_cluster_rules=True, enable_rules_t3=True,
              enable_diversity_rerank=True, enable_lifecycle_t3=True)),
    ]

    common_args = dict(
        sampled_users=sampled,
        test_gt=test_gt,
        user_watched_map=user_watched_map,
        user_features=user_features,
        cluster_map=cluster_map,
        cluster_pop_arrays=cluster_pop_arrays,
        t2_data=t2_data,
        popularity_df=popularity_df,
        genre_pop=genre_pop,
        genre_matrix=genre_matrix,
        movie_info=movie_info,
        cluster_rule_lookups=cluster_rule_lookups,
        train_user_set=train_user_set,
    )

    results = []

    for label, flags in configs:
        print(f"\n{'='*50}")
        print(f"  {label}")
        print(f"{'='*50}")
        t_start = time.time()

        # Use engagement-weighted CF for S3 configs (not in this loop, tested separately)
        res = evaluate_config(
            label, matrix=matrix, item_sim=item_sim,
            user_norm_matrix=user_norm_matrix, user_idx=user_idx,
            movie_idx=movie_idx, movie_ids_cf=movie_ids_cf,
            **common_args, **flags
        )
        elapsed = time.time() - t_start

        print(f"  HR@10:     {res['hit_rate']:.4f} ({res['hit_rate']*100:.2f}%)")
        print(f"  NDCG@10:   {res['ndcg']:.4f}")
        print(f"  Coverage:  {res['coverage']:.4f} ({res['unique_recs']:,})")
        print(f"  Diversity: {res['diversity']:.4f}")
        print(f"  Returning: {res['returning_hr']:.4f} ({res['returning_hr']*100:.2f}%, n={res['returning_n']})")
        print(f"  Cold-start:{res['cold_start_hr']:.4f} ({res['cold_start_hr']*100:.2f}%, n={res['cold_start_n']})")
        print(f"  Time:      {elapsed:.1f}s")
        results.append(res)

    # S3: Engagement-weighted CF (different matrix)
    print(f"\n{'='*50}")
    print(f"  S3: + Engagement-weighted CF")
    print(f"{'='*50}")
    t_start = time.time()
    res = evaluate_config(
        "S3: + Engagement-weighted CF",
        matrix=eng_matrix, item_sim=eng_item_sim,
        user_norm_matrix=eng_user_norm, user_idx=eng_user_idx,
        movie_idx=eng_movie_idx, movie_ids_cf=eng_movie_ids_cf,
        **common_args
    )
    elapsed = time.time() - t_start
    print(f"  HR@10:     {res['hit_rate']:.4f} ({res['hit_rate']*100:.2f}%)")
    print(f"  NDCG@10:   {res['ndcg']:.4f}")
    print(f"  Returning: {res['returning_hr']:.4f} ({res['returning_hr']*100:.2f}%)")
    print(f"  Cold-start:{res['cold_start_hr']:.4f} ({res['cold_start_hr']*100:.2f}%)")
    print(f"  Time:      {elapsed:.1f}s")
    results.append(res)

    # FULL COMBINATION (everything + engagement CF)
    print(f"\n{'='*50}")
    print(f"  FULL: ALL signals + Engagement CF")
    print(f"{'='*50}")
    t_start = time.time()
    res = evaluate_config(
        "FULL: ALL signals + Engagement CF",
        matrix=eng_matrix, item_sim=eng_item_sim,
        user_norm_matrix=eng_user_norm, user_idx=eng_user_idx,
        movie_idx=eng_movie_idx, movie_ids_cf=eng_movie_ids_cf,
        enable_cluster_rules=True, enable_rules_t3=True,
        enable_diversity_rerank=True, enable_lifecycle_t3=True,
        **common_args
    )
    elapsed = time.time() - t_start
    print(f"  HR@10:     {res['hit_rate']:.4f} ({res['hit_rate']*100:.2f}%)")
    print(f"  NDCG@10:   {res['ndcg']:.4f}")
    print(f"  Returning: {res['returning_hr']:.4f} ({res['returning_hr']*100:.2f}%)")
    print(f"  Cold-start:{res['cold_start_hr']:.4f} ({res['cold_start_hr']*100:.2f}%)")
    print(f"  Time:      {elapsed:.1f}s")
    results.append(res)

    # ====================================================================
    # SUMMARY TABLE
    # ====================================================================
    print(f"\n{'='*70}")
    print("ABLATION RESULTS SUMMARY")
    print(f"{'='*70}")

    baseline = results[0]
    print(f"\n  {'Configuration':<40} {'HR@10':>8} {'Delta':>8} {'NDCG':>8} "
          f"{'RetHR':>8} {'CsHR':>8} {'Cov':>6} {'Div':>6}")
    print(f"  {'-'*40} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*6} {'-'*6}")

    for r in results:
        delta = (r["hit_rate"] - baseline["hit_rate"]) / baseline["hit_rate"] * 100 if baseline["hit_rate"] > 0 else 0
        print(f"  {r['label']:<40} {r['hit_rate']:>7.4f} {delta:>+7.1f}% "
              f"{r['ndcg']:>7.4f} {r['returning_hr']:>7.4f} "
              f"{r['cold_start_hr']:>7.4f} {r['coverage']:>5.3f} {r['diversity']:>5.3f}")

    # Save
    out_df = pd.DataFrame(results)
    out_path = os.path.join(OUTPUT_DIR, "ablation_study.csv")
    out_df.to_csv(out_path, index=False)
    print(f"\n  Results saved to {out_path}")

    elapsed_total = time.time() - t0
    print(f"\n[ablation] Total time: {elapsed_total:.1f}s")

    return results


if __name__ == "__main__":
    run_ablation()
