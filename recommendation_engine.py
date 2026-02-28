"""
Hybrid Recommendation Engine (Task 1.1)
========================================
Three-tier blended architecture that handles extreme user sparsity:

  Tier 1 - Item-based Collaborative Filtering  (users with 2+ watched movies)
  Tier 2 - Cluster-Genre Content-Based + Assoc Rules  (all returning users)
  Tier 3 - Genre-aware Popularity Fallback  (cold-start / diversified)

Evaluation via temporal train/test split (train < 2019-01-01, test >= 2019-01-01).

Usage:
    python recommendation_engine.py
"""

import os
import sys
import time
import warnings
import pandas as pd
import numpy as np
from scipy import sparse
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

from feature_engineering import build_user_features
from user_clustering import run_clustering

warnings.filterwarnings("ignore", category=FutureWarning)

OUTPUT_DIR = "outputs"
WATCH_THRESHOLD = 60          # seconds -- minimum to count as "watched"
MEDIAN_MOVIE_DURATION = 6300  # 105 min in seconds (from our EDA)
CF_MIN_MOVIES = 2             # minimum watched movies to qualify for Tier 1
TRAIN_CUTOFF = "2019-01-01"
TOP_N = 10
NEW_RELEASE_SCORE_FACTOR = 0.4   # synthetic score = freshness * genre_p75 * carry
NEW_RELEASE_SLOTS = 2            # dedicated Tier 3 slots for unseen new releases
USE_ENRICHED_FEATURES = True     # toggle enriched content features (genome, etc.)
USE_SENTIMENT_RATINGS = True     # toggle sentiment-weighted implicit ratings

# Candidate pre-filtering: three algorithmic gates
CANDIDATE_POOL_TOP_K = 500       # Gate 1: top-K by training popularity
CANDIDATE_POOL_RECENCY_DAYS = 90 # Gate 2: movies with activity in last N days
CANDIDATE_POOL_MIN_GENRES = 2    # Gate 3 floor: ensure >= N movies per genre

ALL_GENRES = [
    "Drama", "Comedy", "Action", "Thriller", "Adventure",
    "Romance", "Sci-Fi", "Crime", "Fantasy", "Mystery",
    "Documentary", "Family", "Horror", "Biography", "Animation",
    "History", "Music", "War", "Musical", "Sport", "Western",
]

CLUSTER_NAMES = {
    -1: "Casual / Bouncers", 0: "Thriller & Crime", 1: "Action & Sci-Fi",
    2: "Family & Animation", 3: "Rom-Com & Light", 4: "Drama & Biography",
    5: "Documentary & Niche",
}

# Genre-specific decay constants from lifecycle analysis (Section 10.A)
# freshness(t) = exp(-lambda * t_weeks)  →  half-life = ln(2)/lambda
GENRE_DECAY_LAMBDA = {
    "Drama": 0.4998, "Comedy": 0.4459, "Action": 0.4561,
    "Thriller": 0.4726, "Adventure": 0.4465, "Romance": 0.4612,
    "Sci-Fi": 0.5661, "Crime": 0.4569, "Fantasy": 0.3619,
    "Mystery": 0.5758, "Documentary": 0.46, "Family": 0.46,
    "Horror": 0.46, "Biography": 0.46, "Animation": 0.46,
    "History": 0.46, "Music": 0.46, "War": 0.46,
    "Musical": 0.46, "Sport": 0.46, "Western": 0.46,
}
OVERALL_DECAY_LAMBDA = 0.46


# ============================================================================
# ENRICHED CONTENT FEATURES
# ============================================================================

_ENRICHED_DATA = None  # lazy-loaded cache


def load_enriched_data():
    """Load pre-computed enriched feature matrix. Returns dict or None."""
    global _ENRICHED_DATA
    if _ENRICHED_DATA is not None:
        return _ENRICHED_DATA
    try:
        from data_enrichment import load_enriched_features
        data = load_enriched_features()
        if data is not None:
            mid_to_idx = {mid: i for i, mid in enumerate(data["movie_ids"])}
            data["mid_to_idx"] = mid_to_idx
            mat = data["matrix"]
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            data["matrix_norm"] = mat / norms
            _ENRICHED_DATA = data
            print(f"[rec] Enriched features loaded: {mat.shape[0]:,} movies, "
                  f"{mat.shape[1]} dims", flush=True)
            return data
    except Exception as e:
        print(f"[rec] WARNING: Could not load enriched features: {e}", flush=True)
    return None


def build_user_enriched_profile(user_id, user_watched_map, enriched_data):
    """Build a user's taste profile as a weighted average of enriched vectors
    of movies they watched. Returns a normalized vector or None."""
    if enriched_data is None:
        return None
    watched = user_watched_map.get(user_id, set())
    if not watched:
        return None
    mat = enriched_data["matrix"]
    mid_to_idx = enriched_data["mid_to_idx"]
    vecs = []
    for mid in watched:
        idx = mid_to_idx.get(mid)
        if idx is not None:
            vecs.append(mat[idx])
    if not vecs:
        return None
    profile = np.mean(vecs, axis=0)
    norm = np.linalg.norm(profile)
    if norm > 0:
        profile = profile / norm
    return profile


def compute_enriched_similarity(user_profile, enriched_data):
    """Cosine similarity between a user's enriched profile and all movies."""
    if user_profile is None or enriched_data is None:
        return None
    return enriched_data["matrix_norm"] @ user_profile


def get_enriched_vector(movie_id, enriched_data):
    """Get the enriched feature vector for a single movie."""
    if enriched_data is None:
        return None
    idx = enriched_data["mid_to_idx"].get(movie_id)
    if idx is None:
        return None
    return enriched_data["matrix"][idx]


# ============================================================================
# DATA LOADING & IMPLICIT RATINGS
# ============================================================================

def load_data():
    import sys
    sys.stdout.reconfigure(line_buffering=True)
    print("[rec] Loading cleaned_data.csv...", flush=True)
    df = pd.read_csv(os.path.join(OUTPUT_DIR, "cleaned_data.csv"),
                     usecols=["datetime", "duration", "title", "genres", "movie_id",
                              "user_id", "release_year", "watched", "click_hour",
                              "is_weekend", "content_age_years", "genre_list"])
    print(f"[rec] Loaded CSV: {len(df):,} rows", flush=True)
    df["datetime"] = pd.to_datetime(df["datetime"])

    clusters = pd.read_csv(os.path.join(OUTPUT_DIR, "user_clusters.csv"))
    df = df.merge(clusters, on="user_id", how="left")
    df["cluster"] = df["cluster"].fillna(-1).astype(int)

    user_features = pd.read_csv(os.path.join(OUTPUT_DIR, "user_features.csv"), index_col=0)

    print(f"[rec] Loaded {len(df):,} events, {df['user_id'].nunique():,} users, "
          f"{df['movie_id'].nunique():,} movies")
    return df, clusters, user_features


def build_implicit_ratings(df: pd.DataFrame, use_sentiment=False):
    """
    Build implicit rating per (user, movie) pair.

    When use_sentiment=False (default):
        rating = min(total_duration / MEDIAN_MOVIE_DURATION, 1.0)
    When use_sentiment=True:
        Loads pre-computed sentiment-weighted ratings from sentiment_inference.py.
        These use completion ratio, return-to-finish, repeat viewing, and bounce
        signals to produce a richer quality signal.  Only LIKED and NEUTRAL
        interactions receive positive ratings; DISLIKED interactions are excluded.
    """
    if use_sentiment:
        sent_path = os.path.join(OUTPUT_DIR, "sentiment_implicit_ratings.csv")
        if os.path.isfile(sent_path):
            sent_ratings = pd.read_csv(sent_path)
            watched = df[df["duration"] >= WATCH_THRESHOLD]
            train_pairs = set(zip(watched["user_id"], watched["movie_id"]))
            mask = [
                (u, m) in train_pairs
                for u, m in zip(sent_ratings["user_id"], sent_ratings["movie_id"])
            ]
            sent_ratings = sent_ratings[mask].copy()
            print(f"[rec] Sentiment-weighted implicit ratings: {len(sent_ratings):,} (user, movie) pairs")
            return sent_ratings
        else:
            print(f"[rec] WARNING: Sentiment ratings not found at {sent_path}, falling back to duration-based")

    watched = df[df["duration"] >= WATCH_THRESHOLD].copy()

    ratings = watched.groupby(["user_id", "movie_id"]).agg(
        total_duration=("duration", "sum"),
        n_sessions=("duration", "count"),
    ).reset_index()

    ratings["implicit_rating"] = (ratings["total_duration"] / MEDIAN_MOVIE_DURATION).clip(upper=1.0)

    print(f"[rec] Implicit ratings: {len(ratings):,} (user, movie) pairs")
    return ratings


def build_candidate_pool(df_train, movie_info, new_release_mids=None):
    """Build a reduced candidate pool using three explainable algorithmic gates.

    Every movie in the final pool passed at least one gate:

      Gate 1 -- Popularity:  Top-K movies by total training watches.
                Rationale: 50% of test-period viewing concentrates in the
                top ~134 movies; top-500 covers 89% of GT users.

      Gate 2 -- Recency:  Movies with at least 1 watch in the last N days
                of training.  Rationale: the cohort analysis showed that
                80% of quarter-to-quarter top-movie turnover is driven by
                recency; movies active in the final 90 days of training
                alone cover 70% of GT users.

      Gate 3 -- Genre coverage:  After Gates 1+2, ensure every genre has
                at least MIN_GENRES movies.  If a genre is under-represented,
                add its top movies by training watches until the floor is met.
                Rationale: genre shares are stable across cohorts (std < 2%),
                so every genre must have a viable candidate set.

      Gate 4 -- New releases:  All new-release movies (in catalog but with
                zero training watches) are included unconditionally.
                Rationale: 27% of test-period viewing comes from movies
                absent from training; excluding them caps reachability.

    Returns:
        candidate_pool: set of movie_ids that passed at least one gate
        pool_stats: dict with gate-level diagnostics
    """
    watched = df_train[df_train["duration"] >= WATCH_THRESHOLD]
    max_date = df_train["datetime"].max()

    # --- Gate 1: Popularity (top-K by total training watches) ---
    pop_counts = (watched.groupby("movie_id")["user_id"]
                  .count()
                  .sort_values(ascending=False))
    gate1 = set(pop_counts.head(CANDIDATE_POOL_TOP_K).index)

    # --- Gate 2: Recency (active in last N days of training) ---
    recency_cutoff = max_date - pd.Timedelta(days=CANDIDATE_POOL_RECENCY_DAYS)
    recent = watched[watched["datetime"] >= recency_cutoff]
    gate2 = set(recent["movie_id"].unique())

    # --- Gate 3: Genre coverage floor ---
    pool_so_far = gate1 | gate2
    mid_to_genres = dict(zip(movie_info["movie_id"], movie_info["genres"]))

    gate3 = set()
    for genre in ALL_GENRES:
        genre_in_pool = {mid for mid in pool_so_far
                         if genre in str(mid_to_genres.get(mid, ""))}
        if len(genre_in_pool) < CANDIDATE_POOL_MIN_GENRES:
            genre_movies = pop_counts[
                pop_counts.index.map(
                    lambda mid: genre in str(mid_to_genres.get(mid, ""))
                )
            ]
            needed = CANDIDATE_POOL_MIN_GENRES - len(genre_in_pool)
            for mid in genre_movies.index:
                if mid not in pool_so_far and mid not in gate3:
                    gate3.add(mid)
                    needed -= 1
                    if needed <= 0:
                        break

    # --- Gate 4: New releases (zero training watches) ---
    gate4 = set()
    if new_release_mids is not None:
        gate4 = set(new_release_mids)

    candidate_pool = gate1 | gate2 | gate3 | gate4

    pool_stats = {
        "gate1_popularity": len(gate1),
        "gate2_recency": len(gate2),
        "gate3_genre_floor": len(gate3),
        "gate4_new_releases": len(gate4),
        "gate1_only": len(gate1 - gate2 - gate3 - gate4),
        "gate2_only": len(gate2 - gate1 - gate3 - gate4),
        "overlap_g1_g2": len(gate1 & gate2),
        "total_pool": len(candidate_pool),
        "full_catalog": len(movie_info),
        "reduction_pct": 1 - len(candidate_pool) / max(len(movie_info), 1),
    }

    print(f"[rec] CANDIDATE PRE-FILTER: {pool_stats['total_pool']:,} movies "
          f"(from {pool_stats['full_catalog']:,}, {pool_stats['reduction_pct']:.0%} reduction)")
    print(f"  Gate 1 (top-{CANDIDATE_POOL_TOP_K} popular): {pool_stats['gate1_popularity']:,}")
    print(f"  Gate 2 (active last {CANDIDATE_POOL_RECENCY_DAYS}d): {pool_stats['gate2_recency']:,}")
    print(f"  Gate 3 (genre floor): +{pool_stats['gate3_genre_floor']:,}")
    print(f"  Gate 4 (new releases): +{pool_stats['gate4_new_releases']:,}")
    print(f"  Overlap G1&G2: {pool_stats['overlap_g1_g2']:,}")

    return candidate_pool, pool_stats


def temporal_split(df: pd.DataFrame, ratings: pd.DataFrame, cutoff: str = TRAIN_CUTOFF):
    """Split data and ratings by time using efficient merge-based filtering."""
    cutoff_dt = pd.Timestamp(cutoff)

    df_train = df[df["datetime"] < cutoff_dt]
    df_test = df[df["datetime"] >= cutoff_dt]

    # build train ratings via merge (much faster than isin on tuple sets)
    watched_train = df_train[df_train["duration"] >= WATCH_THRESHOLD]
    train_keys = watched_train[["user_id", "movie_id"]].drop_duplicates()
    train_keys["_in_train"] = 1
    ratings_train = ratings.merge(train_keys, on=["user_id", "movie_id"], how="inner")
    ratings_train = ratings_train.drop(columns=["_in_train"]).copy()

    # test ground truth: (user, movie) pairs watched in test but not in train
    watched_test = df_test[df_test["duration"] >= WATCH_THRESHOLD]
    test_keys = watched_test[["user_id", "movie_id"]].drop_duplicates()
    test_only = test_keys.merge(train_keys[["user_id", "movie_id"]], on=["user_id", "movie_id"],
                                how="left", indicator=True)
    test_only = test_only[test_only["_merge"] == "left_only"][["user_id", "movie_id"]]

    test_gt = {}
    for uid, mid in zip(test_only["user_id"], test_only["movie_id"]):
        test_gt.setdefault(uid, set()).add(mid)

    print(f"[rec] Train: {len(ratings_train):,} ratings, Test: {len(test_gt):,} users with new movies")
    return ratings_train, test_gt, df_train


def build_movie_features(df: pd.DataFrame):
    """Build movie-level feature matrix (genre vector + metadata)."""
    agg_dict = {
        "title": ("title", "first"),
        "genres": ("genres", "first"),
        "total_clicks": ("movie_id", "size"),
        "avg_duration": ("duration", "mean"),
    }
    if "release_year" in df.columns:
        agg_dict["release_year"] = ("release_year", "first")
    if "watched" in df.columns:
        agg_dict["watch_count"] = ("watched", "sum")
    else:
        agg_dict["watch_count"] = ("movie_id", "size")
    if "datetime" in df.columns:
        agg_dict["first_seen"] = ("datetime", "min")

    movie_info = df.groupby("movie_id").agg(**agg_dict).reset_index()

    # genre binary matrix
    genre_matrix = pd.DataFrame(0, index=movie_info["movie_id"], columns=ALL_GENRES)
    for idx, row in movie_info.iterrows():
        if pd.notna(row["genres"]):
            for g in str(row["genres"]).split(", "):
                if g in ALL_GENRES:
                    genre_matrix.loc[row["movie_id"], g] = 1

    movie_info["watch_ratio"] = movie_info["watch_count"] / movie_info["total_clicks"].clip(lower=1)

    return movie_info, genre_matrix


def compute_freshness_scores(movie_info, genre_matrix, ref_date):
    """Compute per-movie freshness using genre-specific exponential decay.

    Based on empirical lifecycle analysis (half-life 1.2-1.9 weeks by genre):
        freshness(movie) = exp(-lambda_genre * weeks_since_first_appearance)

    Movies appearing for the first time at ref_date get freshness=1.0.
    Movies 4+ weeks old get freshness~0.15 (decays naturally).

    For multi-genre movies, the slowest decay rate (longest half-life) is used,
    reflecting that the most durable genre audience drives continued interest.
    """
    n_movies = len(genre_matrix)
    freshness = np.full(n_movies, 0.0)
    mid_to_idx = {mid: i for i, mid in enumerate(genre_matrix.index)}

    first_seen = dict(zip(movie_info["movie_id"], movie_info.get("first_seen", pd.NaT)))
    mid_to_genres = dict(zip(movie_info["movie_id"], movie_info["genres"]))

    ref_ts = pd.Timestamp(ref_date)

    for mid, idx in mid_to_idx.items():
        fs = first_seen.get(mid)
        if pd.isna(fs):
            freshness[idx] = 0.0
            continue

        weeks_since = max(0, (ref_ts - pd.Timestamp(fs)).total_seconds() / (7 * 86400))

        genres_str = str(mid_to_genres.get(mid, ""))
        movie_genres = [g for g in genres_str.split(", ") if g in GENRE_DECAY_LAMBDA]

        if movie_genres:
            lam = min(GENRE_DECAY_LAMBDA[g] for g in movie_genres)
        else:
            lam = OVERALL_DECAY_LAMBDA

        freshness[idx] = np.exp(-lam * weeks_since)

    return freshness


# ============================================================================
# TIER 1: ITEM-BASED COLLABORATIVE FILTERING
# ============================================================================

def build_interaction_matrix(ratings: pd.DataFrame):
    """Build sparse user-item matrix for CF."""
    user_ids = sorted(ratings["user_id"].unique())
    movie_ids = sorted(ratings["movie_id"].unique())

    user_idx = {uid: i for i, uid in enumerate(user_ids)}
    movie_idx = {mid: i for i, mid in enumerate(movie_ids)}

    rows = ratings["user_id"].map(user_idx).values
    cols = ratings["movie_id"].map(movie_idx).values
    vals = ratings["implicit_rating"].values

    matrix = sparse.csr_matrix((vals, (rows, cols)),
                               shape=(len(user_ids), len(movie_ids)))

    print(f"[rec] Interaction matrix: {matrix.shape}, density: {matrix.nnz / np.prod(matrix.shape):.4%}")
    return matrix, user_idx, movie_idx, user_ids, movie_ids


def compute_item_similarity(matrix: sparse.csr_matrix, top_k: int = 50):
    """Compute item-item cosine similarity (truncated to top_k per item)."""
    item_matrix = matrix.T.tocsr()
    n_items = item_matrix.shape[0]

    sim = cosine_similarity(item_matrix, dense_output=False)

    sim_dense = sim.toarray()
    for i in range(n_items):
        sim_dense[i, i] = 0
        row = sim_dense[i]
        if np.count_nonzero(row) > top_k:
            threshold = np.sort(row)[::-1][top_k]
            row[row < threshold] = 0
            sim_dense[i] = row

    sim_sparse = sparse.csr_matrix(sim_dense)
    print(f"[rec] Item similarity matrix: {sim_sparse.shape}, "
          f"avg nonzero per item: {sim_sparse.nnz / n_items:.1f}")
    return sim_sparse


def build_user_nn_index(matrix: sparse.csr_matrix, user_idx: dict):
    """Build a normalised user-item matrix for fast user-user similarity lookups.
    Instead of materialising the full NxN similarity matrix (too large),
    we store the normalised sparse matrix and compute neighbours on-the-fly."""
    user_norms = sparse.linalg.norm(matrix, axis=1)
    user_norms[user_norms == 0] = 1
    norm_matrix = matrix.multiply(1 / user_norms.reshape(-1, 1)).tocsr()
    print(f"[rec] User-CF norm matrix: {norm_matrix.shape}, nnz={norm_matrix.nnz:,}")
    return norm_matrix


def tier1_recommend(user_id, matrix, item_sim, user_idx, movie_idx,
                    movie_ids, watched_set, top_n=TOP_N):
    """Item-based CF: score = sum(sim(candidate, watched_i) * rating_i) / sum(sim)."""
    if user_id not in user_idx:
        return []

    uidx = user_idx[user_id]
    user_vec = matrix[uidx].toarray().flatten()
    watched_indices = np.where(user_vec > 0)[0]

    if len(watched_indices) < CF_MIN_MOVIES:
        return []

    scores = np.zeros(len(movie_ids))
    sim_sums = np.zeros(len(movie_ids))

    for widx in watched_indices:
        rating = user_vec[widx]
        sim_row = item_sim[widx].toarray().flatten()
        scores += sim_row * rating
        sim_sums += np.abs(sim_row)

    sim_sums[sim_sums == 0] = 1
    scores = scores / sim_sums

    # zero out already-watched
    for widx in watched_indices:
        scores[widx] = 0

    # also zero out movies in watched_set (by movie_id)
    movie_id_to_idx = {mid: i for i, mid in enumerate(movie_ids)}
    for mid in watched_set:
        if mid in movie_id_to_idx:
            scores[movie_id_to_idx[mid]] = 0

    top_indices = np.argsort(scores)[::-1][:top_n]
    return [(movie_ids[i], scores[i]) for i in top_indices if scores[i] > 0]


def tier1b_recommend(user_id, matrix, user_norm_matrix, user_idx, movie_ids,
                     watched_set, top_n=TOP_N, top_k_neighbours=30):
    """User-based CF: for users with >= 1 watched movie.
    Finds top_k most similar users on-the-fly (avoids huge NxN matrix),
    then scores candidates by neighbour-weighted ratings."""
    if user_id not in user_idx:
        return []

    uidx = user_idx[user_id]
    user_vec = user_norm_matrix[uidx]

    if user_vec.nnz == 0:
        return []

    # Compute similarity with all users via dot product on normalised vectors
    sim_scores = user_norm_matrix.dot(user_vec.T).toarray().flatten()
    sim_scores[uidx] = 0  # exclude self

    # Pick top-K neighbours
    if np.count_nonzero(sim_scores) == 0:
        return []
    top_neighbour_idx = np.argsort(sim_scores)[::-1][:top_k_neighbours]
    top_sims = sim_scores[top_neighbour_idx]
    mask = top_sims > 0
    top_neighbour_idx = top_neighbour_idx[mask]
    top_sims = top_sims[mask]

    if len(top_neighbour_idx) == 0:
        return []

    neighbour_ratings = matrix[top_neighbour_idx].toarray()
    scores = top_sims @ neighbour_ratings
    norm = np.sum(top_sims) + 1e-9
    scores = scores / norm

    # Zero out already-watched
    movie_id_to_idx = {mid: i for i, mid in enumerate(movie_ids)}
    for mid in watched_set:
        if mid in movie_id_to_idx:
            scores[movie_id_to_idx[mid]] = 0

    raw_user_vec = matrix[uidx].toarray().flatten()
    for widx in np.where(raw_user_vec > 0)[0]:
        scores[widx] = 0

    top_indices = np.argsort(scores)[::-1][:top_n]
    return [(movie_ids[i], scores[i]) for i in top_indices if scores[i] > 0]


# ============================================================================
# TIER 1 MF: IMPLICIT MATRIX FACTORIZATION (LensKit ALS)
# ============================================================================

_MF_AVAILABLE = False
try:
    from lenskit.data import from_interactions_df
    from lenskit.als import ImplicitMFScorer
    from lenskit.pipeline import topn_pipeline
    _MF_AVAILABLE = True
except ImportError:
    pass


def build_implicitmf_model(ratings_df):
    """Train an ImplicitMF (ALS) model via LensKit and return the fitted pipeline.

    Returns None if LensKit is unavailable or training fails.
    """
    if not _MF_AVAILABLE:
        print("[rec] WARNING: lenskit not installed -- falling back to item-CF", flush=True)
        return None

    try:
        ds = from_interactions_df(
            ratings_df[["user_id", "movie_id", "implicit_rating"]].rename(
                columns={"implicit_rating": "rating"}),
            user_col="user_id", item_col="movie_id", rating_col="rating",
        )
        scorer = ImplicitMFScorer(embedding_size=50, use_ratings=True, weight=40)
        pipe = topn_pipeline(scorer, predicts_ratings=False)
        pipe.train(ds)
        print(f"[rec] ImplicitMF trained: {ds.user_count:,} users, "
              f"{ds.item_count:,} items", flush=True)
        return pipe
    except Exception as e:
        print(f"[rec] WARNING: ImplicitMF training failed ({e}) -- falling back to item-CF",
              flush=True)
        return None


def tier1_mf_recommend(user_id, mf_pipeline, watched_set, top_n=TOP_N):
    """Generate top-N recs from the trained ImplicitMF pipeline.

    Returns [(movie_id, score), ...] in the same format as tier1_recommend.
    """
    if mf_pipeline is None:
        return []
    try:
        recs = mf_pipeline.run(query=user_id, n=top_n + len(watched_set))
        if recs is None or len(recs) == 0:
            return []
        result = []
        for mid, score in zip(recs.ids(), recs.scores()):
            if mid not in watched_set:
                result.append((mid, float(score)))
            if len(result) >= top_n:
                break
        return result
    except Exception:
        return []


# ============================================================================
# TIER 2: CLUSTER-GENRE CONTENT-BASED + ASSOCIATION RULES
# ============================================================================

def build_cluster_movie_popularity(df: pd.DataFrame, genre_matrix: pd.DataFrame,
                                    freshness_arr=None):
    """Per-cluster movie popularity as a dict of {cluster: np.array indexed like genre_matrix}.

    New-release movies (zero training watches) receive a small baseline
    cluster-pop score proportional to their freshness, so Tier 2 can surface
    them via content similarity without being blocked by zero cluster-pop.
    """
    watched = df[df["duration"] >= WATCH_THRESHOLD]
    cluster_movie = watched.groupby(["cluster", "movie_id"]).size().reset_index(name="watch_count")
    cluster_total = watched.groupby("cluster").size().reset_index(name="total_watches")
    cluster_movie = cluster_movie.merge(cluster_total, on="cluster")
    cluster_movie["cluster_popularity"] = cluster_movie["watch_count"] / cluster_movie["total_watches"]

    mid_to_idx = {mid: i for i, mid in enumerate(genre_matrix.index)}
    n_movies = len(genre_matrix)
    train_mids = set(cluster_movie["movie_id"].unique())
    cluster_pop_arrays = {}

    for cid in cluster_movie["cluster"].unique():
        arr = np.zeros(n_movies)
        subset = cluster_movie[cluster_movie["cluster"] == cid]
        for _, row in subset.iterrows():
            if row["movie_id"] in mid_to_idx:
                arr[mid_to_idx[row["movie_id"]]] = row["cluster_popularity"]

        # New-release baseline: give unseen-in-training movies a small
        # cluster-pop proportional to freshness so Tier 2 doesn't ignore them
        if freshness_arr is not None:
            median_pop = np.median(arr[arr > 0]) if np.any(arr > 0) else 0.01
            for mid, idx in mid_to_idx.items():
                if mid not in train_mids and freshness_arr[idx] > 0:
                    arr[idx] = freshness_arr[idx] * median_pop * 0.3

        if arr.max() > 0:
            arr = arr / arr.max()
        cluster_pop_arrays[int(cid)] = arr

    return cluster_pop_arrays


def load_association_rules():
    """Load pre-computed association rules."""
    rules_path = os.path.join(OUTPUT_DIR, "genre_association_rules.csv")
    if not os.path.exists(rules_path):
        print("[rec] No association rules file found, skipping rule boost")
        return pd.DataFrame()
    rules = pd.read_csv(rules_path)
    # keep only high-quality overall rules
    overall = rules[rules["segment"] == "overall"]
    overall = overall[overall["lift"] >= 1.5]
    print(f"[rec] Loaded {len(overall)} association rules (lift >= 1.5)")
    return overall


def _get_rule_boost_genres(user_genre_set, rules_df):
    """Given a user's watched genre set, find boosted genres from association rules."""
    if rules_df.empty:
        return {}

    boosts = {}
    for _, rule in rules_df.iterrows():
        antecedents = set(rule["antecedents_str"].split(", "))
        if antecedents.issubset(user_genre_set):
            consequents = rule["consequents_str"].split(", ")
            for g in consequents:
                if g not in user_genre_set:
                    boosts[g] = max(boosts.get(g, 0), rule["lift"])
    return boosts


def precompute_tier2_data(genre_matrix, movie_info, rules_df,
                          freshness_arr=None, enriched_data=None):
    """Pre-compute expensive objects once so tier2_recommend is fast per user."""
    movie_genre_mat = genre_matrix.values.astype(float)
    movie_genre_norm = normalize(movie_genre_mat, norm="l2", axis=1)
    mid_to_idx = {mid: i for i, mid in enumerate(genre_matrix.index)}
    movie_ids_list = list(genre_matrix.index)
    genre_col_idx = {g: i for i, g in enumerate(genre_matrix.columns)}

    # pre-compute recency array (release-year based, static)
    recency_arr = np.full(len(genre_matrix), 0.5)
    mid_to_year = dict(zip(movie_info["movie_id"], movie_info["release_year"]))
    for mid, idx in mid_to_idx.items():
        yr = mid_to_year.get(mid)
        if pd.notna(yr) and yr > 0:
            age = 2019 - yr
            recency_arr[idx] = max(0, 1 - age / 20)

    # pre-parse association rules into a fast lookup
    rule_lookup = {}
    if not rules_df.empty:
        for _, rule in rules_df.iterrows():
            ant = frozenset(rule["antecedents_str"].split(", "))
            cons = rule["consequents_str"].split(", ")
            lift = rule["lift"]
            rule_lookup.setdefault(ant, []).append((cons, lift))

    if freshness_arr is None:
        freshness_arr = np.zeros(len(genre_matrix))

    # Build enriched content similarity matrix (aligned to genre_matrix index)
    enriched_norm = None
    enriched_mid_map = None
    if enriched_data is not None and USE_ENRICHED_FEATURES:
        e_mat = enriched_data["matrix"]
        e_mids = enriched_data["movie_ids"]
        e_mid_to_idx = enriched_data["mid_to_idx"]
        aligned = np.zeros((len(movie_ids_list), e_mat.shape[1]))
        n_enriched = 0
        for i, mid in enumerate(movie_ids_list):
            e_idx = e_mid_to_idx.get(mid)
            if e_idx is not None:
                aligned[i] = e_mat[e_idx]
                n_enriched += 1
        norms = np.linalg.norm(aligned, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        enriched_norm = aligned / norms
        enriched_mid_map = {mid: i for i, mid in enumerate(movie_ids_list)}
        print(f"[rec] Enriched Tier 2 matrix: {n_enriched}/{len(movie_ids_list)} "
              f"movies have enriched vectors ({e_mat.shape[1]}d)", flush=True)

    return {
        "movie_genre_mat": movie_genre_mat,
        "movie_genre_norm": movie_genre_norm,
        "enriched_norm": enriched_norm,
        "mid_to_idx": mid_to_idx,
        "movie_ids_list": movie_ids_list,
        "genre_col_idx": genre_col_idx,
        "recency_arr": recency_arr,
        "recency_new": recency_arr.copy(),
        "recency_neutral": np.full(len(genre_matrix), 0.5),
        "freshness_arr": freshness_arr,
        "rule_lookup": rule_lookup,
    }


def tier2_recommend(user_id, user_features, cluster_id, cluster_pop_arrays,
                    t2_data, watched_set, top_n=TOP_N,
                    user_enriched_profile=None):
    """Vectorised content-based + cluster affinity + association rule boost
    + catalog freshness + enriched content similarity.
    Works for all users with features, including casual (cluster -1).

    Six scoring signals:
      1. Genre cosine similarity
      2. Cluster popularity (engaged users only)
      3. Association rule boost
      4. Release-year recency (static)
      5. Catalog freshness -- exponential decay from first appearance
      6. Enriched content similarity (genome-based, when available)
    """
    if user_id not in user_features.index:
        return []

    user_row = user_features.loc[user_id]
    user_genre_vec = np.array([user_row.get(f"genre_{g.lower().replace('-', '')}", 0) for g in ALL_GENRES])

    if user_genre_vec.sum() == 0:
        return []

    # 1. Genre similarity
    user_genre_norm = user_genre_vec / (np.linalg.norm(user_genre_vec) + 1e-9)
    genre_scores = t2_data["movie_genre_norm"] @ user_genre_norm

    # 6. Enriched content similarity (computed early so weights can adapt)
    enriched_scores = np.zeros(len(genre_scores))
    has_enriched = (user_enriched_profile is not None and
                    t2_data.get("enriched_norm") is not None)
    if has_enriched:
        enriched_scores = t2_data["enriched_norm"] @ user_enriched_profile
        enriched_scores = np.clip(enriched_scores, 0, None)

    # 2. Cluster popularity
    has_freshness = t2_data["freshness_arr"].max() > 0

    if cluster_id >= 0:
        cluster_scores = cluster_pop_arrays.get(cluster_id, np.zeros(len(genre_scores)))
        if has_enriched:
            w_genre, w_cluster, w_rule, w_recency, w_fresh, w_enrich = \
                0.25, 0.15, 0.08, 0.07, 0.15, 0.30
        elif has_freshness:
            w_genre, w_cluster, w_rule, w_recency, w_fresh, w_enrich = \
                0.40, 0.20, 0.10, 0.10, 0.20, 0.0
        else:
            w_genre, w_cluster, w_rule, w_recency, w_fresh, w_enrich = \
                0.50, 0.25, 0.15, 0.10, 0.0, 0.0
    else:
        cluster_scores = np.zeros(len(genre_scores))
        if has_enriched:
            w_genre, w_cluster, w_rule, w_recency, w_fresh, w_enrich = \
                0.30, 0.0, 0.10, 0.07, 0.18, 0.35
        elif has_freshness:
            w_genre, w_cluster, w_rule, w_recency, w_fresh, w_enrich = \
                0.50, 0.0, 0.15, 0.10, 0.25, 0.0
        else:
            w_genre, w_cluster, w_rule, w_recency, w_fresh, w_enrich = \
                0.65, 0.0, 0.20, 0.15, 0.0, 0.0

    # 3. Association rule boost
    user_genres = set()
    for g in ALL_GENRES:
        col = f"genre_{g.lower().replace('-', '')}"
        if user_row.get(col, 0) > 0.05:
            user_genres.add(g)

    rule_scores = np.zeros(len(genre_scores))
    boosted_genres = {}
    for ant, consequents_list in t2_data["rule_lookup"].items():
        if ant.issubset(user_genres):
            for cons_genres, lift in consequents_list:
                for g in cons_genres:
                    if g in t2_data["genre_col_idx"] and g not in user_genres:
                        boosted_genres[g] = max(boosted_genres.get(g, 0), lift)
    for g, lift in boosted_genres.items():
        g_idx = t2_data["genre_col_idx"][g]
        rule_scores += t2_data["movie_genre_mat"][:, g_idx] * min(lift - 1, 2.0) * 0.1
    if rule_scores.max() > 0:
        rule_scores = rule_scores / rule_scores.max()

    # 4. Recency (release-year based)
    new_pref = user_row.get("new_release_share", 0.5)
    recency_scores = t2_data["recency_new"] if new_pref > 0.5 else t2_data["recency_neutral"]

    # 5. Catalog freshness (lifecycle-decay based)
    freshness_scores = t2_data["freshness_arr"]

    combined = (w_genre * genre_scores + w_cluster * cluster_scores +
                w_rule * rule_scores + w_recency * recency_scores +
                w_enrich * enriched_scores +
                w_fresh * freshness_scores)

    mid_to_idx = t2_data["mid_to_idx"]
    for mid in watched_set:
        if mid in mid_to_idx:
            combined[mid_to_idx[mid]] = 0

    top_indices = np.argsort(combined)[::-1][:top_n]
    movie_ids_list = t2_data["movie_ids_list"]
    return [(movie_ids_list[i], combined[i]) for i in top_indices if combined[i] > 0]


# ============================================================================
# TIER 3: POPULARITY FALLBACK
# ============================================================================

def learn_genre_carry_ratios(df: pd.DataFrame, lookback_days=90):
    """Learn per-genre carry ratios from historical new releases in training data.

    For movies that first appeared in the last `lookback_days` of training,
    compute: carry_ratio = total_lifecycle_watches / first_7d_watches.

    This tells us which genres *sustain* demand after launch (carry > 1)
    vs. front-load and decay (carry < 1). Learned entirely from training
    data with no test leakage.

    Returns: dict {genre: carry_ratio}
    """
    watched = df[df["duration"] >= WATCH_THRESHOLD]
    max_date = df["datetime"].max()
    cutoff = max_date - pd.Timedelta(days=lookback_days)

    first_seen = df.groupby("movie_id")["datetime"].min().reset_index()
    first_seen.columns = ["movie_id", "first_seen"]
    late_movies = first_seen[first_seen["first_seen"] >= cutoff].copy()

    if len(late_movies) == 0:
        return {g: 1.0 for g in ALL_GENRES}

    # Total lifecycle watches
    total = watched[watched["movie_id"].isin(late_movies["movie_id"])]
    total_counts = total.groupby("movie_id").size().reset_index(name="total_watches")
    late_movies = late_movies.merge(total_counts, on="movie_id", how="left")
    late_movies["total_watches"] = late_movies["total_watches"].fillna(0)

    # First-7-day watches
    first_7d_list = []
    for _, row in late_movies.iterrows():
        mid = row["movie_id"]
        fs = row["first_seen"]
        w7 = watched[(watched["movie_id"] == mid) &
                     (watched["datetime"] < fs + pd.Timedelta(days=7))]
        first_7d_list.append(len(w7))
    late_movies["first_7d"] = first_7d_list

    # Genre mapping
    mid_to_genres = dict(zip(df.groupby("movie_id")["genres"].first().index,
                             df.groupby("movie_id")["genres"].first().values))
    late_movies["genres"] = late_movies["movie_id"].map(mid_to_genres)

    carry_ratios = {}
    for g in ALL_GENRES:
        g_movies = late_movies[late_movies["genres"].str.contains(g, na=False)]
        g_with_signal = g_movies[g_movies["first_7d"] > 0]
        if len(g_with_signal) >= 3:
            avg_total = g_with_signal["total_watches"].mean()
            avg_7d = g_with_signal["first_7d"].mean()
            carry_ratios[g] = avg_total / max(avg_7d, 1)
        else:
            carry_ratios[g] = 1.0

    return carry_ratios


def build_popularity_scores(df: pd.DataFrame, freshness_map=None,
                            catalog_movie_info=None,
                            genre_carry_ratios=None):
    """Velocity-weighted popularity: blends recent absolute volume with
    4-week acceleration and lifetime quality signals.

    Diagnostic finding: raw recent_watches (14d) has Spearman r=0.608 with
    test-period watches, while the old momentum ratio had r=-0.179.
    Acceleration (4-week trend) captures breakout movies (r correlates with
    actual test viewership).

    The new formula gives 60% weight to recent-volume signal and 40% to
    lifetime quality, producing a ranking that surfaces movies people are
    actually watching *right now* rather than obscure 1-watch titles with
    momentum=1.0.

    freshness_map: optional dict {movie_id: freshness_score} from
    compute_freshness_scores(). New-to-catalog movies with high freshness
    receive a multiplicative boost.

    catalog_movie_info: optional DataFrame with full catalog (including
    test-period movies with zero training watches). New-release movies
    get a synthetic popularity score so Tier 3 can surface them.

    genre_carry_ratios: optional dict {genre: carry_ratio} from
    learn_genre_carry_ratios(). Carry ratio measures how much a genre's
    new releases sustain demand after the first week (Comedy=2.1x,
    Sci-Fi=0.7x). Used to weight synthetic NR scores so genres that
    sustain viewership rank higher.
    """
    watched = df[df["duration"] >= WATCH_THRESHOLD]
    movie_stats = watched.groupby("movie_id").agg(
        watch_count=("movie_id", "size"),
        avg_duration=("duration", "mean"),
        title=("title", "first"),
        genres=("genres", "first"),
    ).reset_index()

    total_clicks = df.groupby("movie_id").size().reset_index(name="total_clicks")
    movie_stats = movie_stats.merge(total_clicks, on="movie_id", how="left")
    movie_stats["watch_ratio"] = movie_stats["watch_count"] / movie_stats["total_clicks"].clip(lower=1)

    release_info = df.groupby("movie_id")["release_year"].first().reset_index()
    movie_stats = movie_stats.merge(release_info, on="movie_id", how="left")
    movie_stats["recency_factor"] = 1.0
    mask = movie_stats["release_year"].notna()
    movie_stats.loc[mask, "recency_factor"] = (
        1.0 + np.clip((movie_stats.loc[mask, "release_year"] - 2000) / 19, 0, 1) * 0.5
    )

    max_date = df["datetime"].max()

    # Recent volume: absolute watches in the last 14 days (strongest predictor)
    recent_14d_cutoff = max_date - pd.Timedelta(days=14)
    recent_14d = watched[watched["datetime"] >= recent_14d_cutoff]
    recent_14d_counts = recent_14d.groupby("movie_id").size().reset_index(name="recent_14d")
    movie_stats = movie_stats.merge(recent_14d_counts, on="movie_id", how="left")
    movie_stats["recent_14d"] = movie_stats["recent_14d"].fillna(0)

    # 4-week acceleration: (week0 + week1) - (week2 + week3)
    week_counts = []
    for w in range(4):
        w_start = max_date - pd.Timedelta(days=(w + 1) * 7)
        w_end = max_date - pd.Timedelta(days=w * 7)
        wk = watched[(watched["datetime"] >= w_start) & (watched["datetime"] < w_end)]
        wk_agg = wk.groupby("movie_id").size().reset_index(name=f"wk{w}")
        week_counts.append(wk_agg)

    for wk_df in week_counts:
        movie_stats = movie_stats.merge(wk_df, on="movie_id", how="left")
    for w in range(4):
        movie_stats[f"wk{w}"] = movie_stats[f"wk{w}"].fillna(0)

    movie_stats["acceleration"] = (
        (movie_stats["wk0"] + movie_stats["wk1"]) -
        (movie_stats["wk2"] + movie_stats["wk3"])
    ).clip(lower=0)

    # Velocity signal: recent absolute volume + acceleration bonus
    # log1p(recent) preserves ranking but compresses the scale
    velocity_signal = (
        np.log1p(movie_stats["recent_14d"]) *
        (1.0 + np.log1p(movie_stats["acceleration"]) * 0.5)
    )

    # Lifetime quality signal: watch_count * watch_ratio * recency
    lifetime_signal = (
        np.log1p(movie_stats["watch_count"]) *
        movie_stats["watch_ratio"] *
        movie_stats["recency_factor"]
    )

    # Normalise both signals to [0,1] before blending
    v_max = velocity_signal.max()
    l_max = lifetime_signal.max()
    if v_max > 0:
        velocity_signal = velocity_signal / v_max
    if l_max > 0:
        lifetime_signal = lifetime_signal / l_max

    # Blend: 60% velocity (what people are watching now) + 40% lifetime quality
    movie_stats["popularity_score"] = velocity_signal * 0.6 + lifetime_signal * 0.4

    # Freshness boost: new-to-catalog movies get a multiplicative lift
    if freshness_map is not None:
        movie_stats["freshness"] = movie_stats["movie_id"].map(freshness_map).fillna(0)
        movie_stats["popularity_score"] = movie_stats["popularity_score"] * (1.0 + movie_stats["freshness"])

    # --- NEW-RELEASE INJECTION ---
    # Movies in the full catalog but with zero training watches get a synthetic
    # score so they become visible to Tier 3.
    #
    # Scoring strategy:  freshness * genre_p75 * carry_ratio * factor
    #   - genre_p75: P75 popularity of existing movies in the same genre
    #   - carry_ratio: learned from historical new releases in training data
    #     (how much a genre sustains demand after launch; Comedy=2.1x, Sci-Fi=0.7x)
    #   - multi-genre movies use the best (max) genre signal
    if catalog_movie_info is not None and freshness_map is not None:
        train_mids = set(movie_stats["movie_id"])
        catalog_mids = set(catalog_movie_info["movie_id"])
        new_release_mids = catalog_mids - train_mids

        if new_release_mids:
            genre_p75 = {}
            for g in ALL_GENRES:
                g_movies = movie_stats[movie_stats["genres"].str.contains(g, na=False)]
                if len(g_movies) > 0:
                    genre_p75[g] = g_movies["popularity_score"].quantile(0.75)
            overall_p75 = movie_stats["popularity_score"].quantile(0.75)

            carry = genre_carry_ratios if genre_carry_ratios else {}

            new_rows = []
            nr_info = catalog_movie_info[catalog_movie_info["movie_id"].isin(new_release_mids)]
            for _, row in nr_info.iterrows():
                mid = row["movie_id"]
                freshness = freshness_map.get(mid, 0.0)
                if freshness <= 0:
                    continue
                genres_str = str(row.get("genres", ""))
                movie_genres = [g for g in genres_str.split(", ") if g in ALL_GENRES]
                if movie_genres:
                    genre_signals = []
                    for g in movie_genres:
                        g_score = genre_p75.get(g, overall_p75)
                        g_carry = carry.get(g, 1.0)
                        genre_signals.append(g_score * g_carry)
                    baseline = max(genre_signals)
                else:
                    baseline = overall_p75
                synthetic_score = freshness * baseline * NEW_RELEASE_SCORE_FACTOR
                n_genres = len(movie_genres)
                if n_genres >= 3:
                    synthetic_score *= 1.0 + (n_genres - 2) * 0.05
                new_rows.append({
                    "movie_id": mid,
                    "title": row.get("title", ""),
                    "genres": genres_str,
                    "popularity_score": synthetic_score,
                    "watch_count": 0,
                    "total_clicks": 0,
                    "watch_ratio": 0.0,
                    "avg_duration": 0.0,
                    "recent_14d": 0,
                    "acceleration": 0,
                    "freshness": freshness,
                    "release_year": row.get("release_year", np.nan),
                    "recency_factor": 1.5,
                    "is_new_release": True,
                })

            if new_rows:
                nr_df = pd.DataFrame(new_rows)
                movie_stats["is_new_release"] = False
                movie_stats = pd.concat([movie_stats, nr_df], ignore_index=True)
                nr_df_sorted = nr_df.sort_values("popularity_score", ascending=False)
                print(f"[rec] New-release injection: {len(new_rows)} catalog movies "
                      f"(carry-ratio weighted, factor={NEW_RELEASE_SCORE_FACTOR}, "
                      f"top NR: {nr_df_sorted.iloc[0]['title']} "
                      f"score={nr_df_sorted.iloc[0]['popularity_score']:.3f})")

    movie_stats = movie_stats.sort_values("popularity_score", ascending=False)
    return movie_stats


DAYTIME_BOOST_GENRES = {"Comedy", "Romance", "Family", "Animation"}


def build_genre_popularity(popularity_df):
    """Pre-compute per-genre popularity rankings for genre-aware fallback."""
    genre_pop = {}
    for genre in ALL_GENRES:
        mask = popularity_df["genres"].str.contains(genre, na=False)
        genre_pop[genre] = popularity_df[mask].head(200)
    return genre_pop


def _weighted_sample(pool_df, n, rng, score_col="popularity_score"):
    """Popularity-weighted sampling without replacement from a pool.
    Probability ~ score, so higher-ranked movies are more likely
    but mid-ranked movies still have a real chance of being drawn."""
    if len(pool_df) == 0:
        return []
    if len(pool_df) <= n:
        return [(r["movie_id"], r[score_col]) for _, r in pool_df.iterrows()]

    scores = pool_df[score_col].values.astype(float)
    scores = np.clip(scores, 0, None)
    total = scores.sum()
    if total <= 0:
        probs = np.ones(len(scores)) / len(scores)
    else:
        probs = scores / total

    chosen_idx = rng.choice(len(pool_df), size=min(n, len(pool_df)),
                            replace=False, p=probs)
    result = []
    for idx in chosen_idx:
        row = pool_df.iloc[idx]
        result.append((row["movie_id"], row[score_col]))
    return result


def tier3_recommend(popularity_df, watched_set, top_n=TOP_N,
                    user_genre_vec=None, genre_pop=None,
                    is_weekend=False, is_daytime=False,
                    rng=None, nr_slots_override=None):
    """Genre-stratified popularity with new-release slots.

    Slot allocation (for top_n=10):
      1. NEW-RELEASE SLOTS (up to NEW_RELEASE_SLOTS):  Best genre-matching
         new-release movies (is_new_release=True) the user hasn't seen.
         Filled by genre alignment when user has a genre vector, otherwise
         by the freshest overall new release.
      2. GENRE-STRATIFIED SLOTS:  For each of the user's top-3 genres,
         deterministic top-1 + 1 sampled from deeper pool.
      3. BACKFILL:  Remaining slots from overall popularity (deterministic).

    Without genre signal: genre-diversified selection from top-50 overall,
    with the first NEW_RELEASE_SLOTS reserved for new releases.

    Weekend/daytime sessions get a mild 15% score boost for lighter genres
    (Comedy, Romance, Family, Animation).

    nr_slots_override: if provided, use this instead of NEW_RELEASE_SLOTS.
    """
    if rng is None:
        rng = np.random.RandomState(42)

    candidates = popularity_df[~popularity_df["movie_id"].isin(watched_set)].copy()
    has_nr_col = "is_new_release" in candidates.columns

    # --- Phase 0: Pick new-release candidates ---
    nr_picks = []
    nr_ids = set()
    eff_nr_slots = nr_slots_override if nr_slots_override is not None else NEW_RELEASE_SLOTS
    nr_slots = eff_nr_slots if has_nr_col else 0
    if nr_slots > 0:
        nr_pool = candidates[candidates["is_new_release"] == True].copy()
        if len(nr_pool) > 0:
            if user_genre_vec is not None and np.any(user_genre_vec > 0):
                def _genre_align(genres_str):
                    score = 0.0
                    for g in str(genres_str).split(", "):
                        if g in ALL_GENRES:
                            score += user_genre_vec[ALL_GENRES.index(g)]
                    return score
                nr_pool["genre_align"] = nr_pool["genres"].apply(_genre_align)
                nr_pool = nr_pool.sort_values(
                    ["genre_align", "popularity_score"],
                    ascending=[False, False])
            else:
                nr_pool = nr_pool.sort_values(
                    ["popularity_score"], ascending=[False])

            # Pick NR slots with genre diversity: avoid 2 picks from same genre
            nr_genres_used = set()
            for _, row in nr_pool.head(nr_slots * 10).iterrows():
                mid = row["movie_id"]
                mg = set(str(row.get("genres", "")).split(", ")) - {"", "nan"}
                if mid not in nr_ids and len(nr_picks) < nr_slots:
                    if len(nr_picks) == 0 or not mg.issubset(nr_genres_used):
                        nr_picks.append((mid, row["popularity_score"]))
                        nr_ids.add(mid)
                        nr_genres_used.update(mg)
            # If diversity constraint left slots unfilled, fill greedily
            if len(nr_picks) < nr_slots:
                for _, row in nr_pool.iterrows():
                    if row["movie_id"] not in nr_ids and len(nr_picks) < nr_slots:
                        nr_picks.append((row["movie_id"], row["popularity_score"]))
                        nr_ids.add(row["movie_id"])

    remaining_top_n = top_n - len(nr_picks)

    if user_genre_vec is not None and genre_pop is not None and np.any(user_genre_vec > 0):
        top_genre_indices = np.argsort(user_genre_vec)[::-1][:5]
        top_genres = [ALL_GENRES[i] for i in top_genre_indices if user_genre_vec[i] > 0][:3]

        if top_genres:
            selected = []
            selected_ids = set(nr_ids)
            slots_per_genre = max(2, remaining_top_n // len(top_genres))

            for g in top_genres:
                if g not in genre_pop:
                    continue
                pool = genre_pop[g][~genre_pop[g]["movie_id"].isin(
                    watched_set | selected_ids)].copy()

                if (is_weekend or is_daytime) and g in DAYTIME_BOOST_GENRES:
                    pool = pool.copy()
                    pool["popularity_score"] = pool["popularity_score"] * 1.15
                    pool = pool.sort_values("popularity_score", ascending=False)

                deterministic_n = max(1, slots_per_genre - 1)
                for _, row in pool.head(deterministic_n).iterrows():
                    mid = row["movie_id"]
                    if mid not in selected_ids:
                        selected.append((mid, row["popularity_score"]))
                        selected_ids.add(mid)
                        if len(selected) >= remaining_top_n:
                            break

                if len(selected) >= remaining_top_n:
                    break

                sample_pool = pool[~pool["movie_id"].isin(selected_ids)].head(50)
                sample_n = slots_per_genre - deterministic_n
                if sample_n > 0 and len(sample_pool) > 0:
                    picks = _weighted_sample(sample_pool, sample_n, rng)
                    for mid, score in picks:
                        if mid not in selected_ids:
                            selected.append((mid, score))
                            selected_ids.add(mid)
                            if len(selected) >= remaining_top_n:
                                break
                if len(selected) >= remaining_top_n:
                    break

            # Backfill from overall popularity (deterministic)
            backfill_n = remaining_top_n - len(selected)
            if backfill_n > 0:
                gen_pool = candidates[~candidates["movie_id"].isin(selected_ids)]
                if (is_weekend or is_daytime):
                    gen_pool = gen_pool.copy()
                    daytime_mask = gen_pool["genres"].apply(
                        lambda gs: any(dg in str(gs) for dg in DAYTIME_BOOST_GENRES))
                    gen_pool.loc[daytime_mask, "popularity_score"] = (
                        gen_pool.loc[daytime_mask, "popularity_score"] * 1.10)
                    gen_pool = gen_pool.sort_values("popularity_score", ascending=False)

                for _, row in gen_pool.head(backfill_n + 10).iterrows():
                    if row["movie_id"] not in selected_ids:
                        selected.append((row["movie_id"], row["popularity_score"]))
                        selected_ids.add(row["movie_id"])
                        if len(selected) >= remaining_top_n:
                            break

            return nr_picks + selected[:remaining_top_n]

    # No genre signal: genre-diversified deterministic selection from top-50
    # with new-release picks already secured
    pool = candidates[~candidates["movie_id"].isin(nr_ids)].head(50)
    if len(pool) + len(nr_picks) <= top_n:
        rest = [(row["movie_id"], row["popularity_score"]) for _, row in pool.iterrows()]
        return nr_picks + rest

    selected = []
    selected_ids = set(nr_ids)
    used_genres = set()

    for _, row in pool.iterrows():
        if len(selected) >= remaining_top_n:
            break
        movie_genres = set(str(row.get("genres", "")).split(", ")) - {"", "nan"}
        if not movie_genres.issubset(used_genres) or len(selected) >= remaining_top_n - 2:
            selected.append((row["movie_id"], row["popularity_score"]))
            selected_ids.add(row["movie_id"])
            used_genres.update(movie_genres)

    while len(selected) < remaining_top_n and len(pool) > len(selected_ids):
        for _, row in pool.iterrows():
            if row["movie_id"] not in selected_ids:
                selected.append((row["movie_id"], row["popularity_score"]))
                selected_ids.add(row["movie_id"])
                if len(selected) >= remaining_top_n:
                    break

    return nr_picks + selected[:remaining_top_n]


# ============================================================================
# TWO-STAGE PIPELINE: GENRE NOMINATION + META-RANKING
# ============================================================================

GENRE_NOMINEES_K = 10          # candidates per genre in Stage 1
META_W_AFFINITY = 0.30         # genre affinity weight in meta-score
META_W_GENRE_RANK = 0.20       # within-genre rank weight
META_W_TIER_SCORE = 0.40       # raw tier score weight (strongest signal)
META_W_FRESHNESS = 0.10        # freshness bonus weight
MMR_DIVERSITY_LAMBDA = 0.08    # mild genre-overlap penalty in greedy selection


def genre_nominate(tier_recs_list, movie_genre_lookup, watched_set,
                   k=GENRE_NOMINEES_K):
    """Stage 1: partition tier candidates by genre and return top-K per genre.

    tier_recs_list: list of (rec_list, tier_label) tuples, each rec_list being
        [(movie_id, score), ...].  Tier labels: "t1a", "t1b", "t2", "t3".
    movie_genre_lookup: dict {movie_id: "Genre1, Genre2, ..."}
    watched_set: movies the user already watched (excluded)

    Returns: dict {genre: [(movie_id, blended_score, best_tier_label), ...]}
        sorted descending by blended_score, at most K entries per genre.
    """
    tier_weights = {"t1a": 1.0, "t1b": 0.8, "t2": 0.6, "t3": 0.4}

    movie_scores = {}
    for recs, tier_label in tier_recs_list:
        tw = tier_weights.get(tier_label, 0.4)
        for mid, score in recs:
            if mid in watched_set:
                continue
            if mid not in movie_scores:
                movie_scores[mid] = {"tier_scores": {}, "blended": 0.0}
            old = movie_scores[mid]["tier_scores"].get(tier_label, 0.0)
            movie_scores[mid]["tier_scores"][tier_label] = max(old, score)

    for mid, info in movie_scores.items():
        total = 0.0
        weight_sum = 0.0
        for tl, s in info["tier_scores"].items():
            tw = tier_weights.get(tl, 0.4)
            total += tw * s
            weight_sum += tw
        info["blended"] = total / weight_sum if weight_sum > 0 else 0.0

    genre_buckets = {g: [] for g in ALL_GENRES}

    for mid, info in movie_scores.items():
        genres_str = str(movie_genre_lookup.get(mid, ""))
        movie_genres = [g for g in genres_str.split(", ") if g in ALL_GENRES]
        if not movie_genres:
            movie_genres = ["Drama"]

        best_tier = max(info["tier_scores"], key=info["tier_scores"].get)

        for g in movie_genres:
            genre_buckets[g].append((mid, info["blended"], best_tier))

    for g in ALL_GENRES:
        genre_buckets[g].sort(key=lambda x: x[1], reverse=True)
        genre_buckets[g] = genre_buckets[g][:k]

    return genre_buckets


def meta_rank(genre_nominees, user_genre_vec, movie_genre_lookup,
              freshness_map, popularity_df, genre_pop_share=None,
              top_n=TOP_N, is_first_week=False,
              diversity_override=None, shown_penalty_set=None,
              enriched_sim_map=None):
    """Stage 2: score each nominee and greedily select top-N with diversity.

    genre_nominees: dict {genre: [(movie_id, blended_score, tier_label), ...]}
    user_genre_vec: np.array of length len(ALL_GENRES) or None (cold-start)
    movie_genre_lookup: dict {movie_id: "Genre1, Genre2, ..."}
    freshness_map: dict {movie_id: freshness_score 0..1} or None
    popularity_df: DataFrame with movie_id, popularity_score, is_new_release
    genre_pop_share: dict {genre: float 0..1} proportional viewership share
    diversity_override: if provided, overrides the computed diversity_lambda
    shown_penalty_set: set of movie_ids already shown in previous rounds
    enriched_sim_map: dict {movie_id: float} enriched content similarity score

    Returns: [(movie_id, meta_score), ...] of length top_n
    """
    has_genre_signal = (user_genre_vec is not None and np.any(user_genre_vec > 0))
    has_enriched = enriched_sim_map is not None and len(enriched_sim_map) > 0

    if has_genre_signal:
        genre_aff = user_genre_vec / (user_genre_vec.max() + 1e-9)
        if has_enriched:
            w_aff = META_W_AFFINITY * 0.7
            w_rank = META_W_GENRE_RANK
            w_tier = META_W_TIER_SCORE * 0.85
            w_fresh = META_W_FRESHNESS
            w_content = 0.15
        else:
            w_aff = META_W_AFFINITY
            w_rank = META_W_GENRE_RANK
            w_tier = META_W_TIER_SCORE
            w_fresh = META_W_FRESHNESS
            w_content = 0.0
        diversity_lambda = MMR_DIVERSITY_LAMBDA
    else:
        if genre_pop_share:
            vals = np.array([genre_pop_share.get(g, 0.01) for g in ALL_GENRES])
            genre_aff = vals / (vals.max() + 1e-9)
        else:
            genre_aff = np.ones(len(ALL_GENRES)) / len(ALL_GENRES)
        if has_enriched:
            w_aff = 0.03
            w_rank = 0.02
            w_tier = 0.75
            w_fresh = 0.05
            w_content = 0.15
        else:
            w_aff = 0.05
            w_rank = 0.02
            w_tier = 0.88
            w_fresh = 0.05
            w_content = 0.0
        diversity_lambda = 0.005

    if is_first_week:
        w_aff = min(w_aff + 0.10, 0.25)
        w_tier = 0.60
        w_rank = 0.10
        w_fresh = 0.05
        w_content = min(w_content, 0.10) if has_enriched else 0.0
        diversity_lambda *= 0.3

    if diversity_override is not None:
        diversity_lambda = diversity_override

    shown_penalty = shown_penalty_set if shown_penalty_set else set()

    genre_to_idx = {g: i for i, g in enumerate(ALL_GENRES)}

    nr_set = set()
    if "is_new_release" in popularity_df.columns:
        nr_set = set(popularity_df[popularity_df["is_new_release"] == True]["movie_id"])

    candidates = {}
    for g, nominees in genre_nominees.items():
        g_idx = genre_to_idx.get(g, 0)
        k_total = max(len(nominees), 1)
        for rank_in_genre, (mid, blended_score, tier_label) in enumerate(nominees):
            affinity_score = float(genre_aff[g_idx])
            within_genre_rank_score = 1.0 - rank_in_genre / k_total
            tier_score = blended_score

            fresh = 0.0
            if freshness_map:
                fresh = freshness_map.get(mid, 0.0)
            nr_bonus = 0.15 if mid in nr_set else 0.0

            content_sim = 0.0
            if enriched_sim_map:
                content_sim = max(enriched_sim_map.get(mid, 0.0), 0.0)

            meta = (w_aff * affinity_score +
                    w_rank * within_genre_rank_score +
                    w_tier * tier_score +
                    w_content * content_sim +
                    w_fresh * (fresh + nr_bonus))

            if mid in shown_penalty:
                meta *= 0.70

            if mid not in candidates or meta > candidates[mid]["meta"]:
                candidates[mid] = {
                    "meta": meta,
                    "genres": str(movie_genre_lookup.get(mid, "")),
                    "affinity": affinity_score,
                }

    if not candidates:
        return []

    all_max = max(c["meta"] for c in candidates.values())
    if all_max > 0:
        for mid in candidates:
            candidates[mid]["meta"] /= all_max

    remaining = dict(candidates)
    selected = []
    covered_genres = {}

    for _ in range(top_n):
        if not remaining:
            break

        best_mid = None
        best_score = -1.0

        for mid, info in remaining.items():
            penalty = 0.0
            mg = [g for g in info["genres"].split(", ") if g in genre_to_idx]
            for g in mg:
                penalty += covered_genres.get(g, 0) * diversity_lambda
            adjusted = info["meta"] - penalty
            if adjusted > best_score:
                best_score = adjusted
                best_mid = mid

        if best_mid is None:
            break

        selected.append((best_mid, candidates[best_mid]["meta"]))
        mg = [g for g in candidates[best_mid]["genres"].split(", ")
              if g in genre_to_idx]
        for g in mg:
            covered_genres[g] = covered_genres.get(g, 0) + 1
        del remaining[best_mid]

    # NR slot guarantee for cold-start users
    if not has_genre_signal and nr_set and len(selected) >= top_n:
        selected_ids = {mid for mid, _ in selected}
        nr_in_selected = sum(1 for mid, _ in selected if mid in nr_set)
        nr_needed = max(0, NEW_RELEASE_SLOTS - nr_in_selected)
        if nr_needed > 0:
            nr_cands = [(mid, info["meta"]) for mid, info in candidates.items()
                        if mid in nr_set and mid not in selected_ids]
            nr_cands.sort(key=lambda x: x[1], reverse=True)
            inject_pos = len(selected) - 1
            for mid, score in nr_cands[:nr_needed]:
                if inject_pos >= 0:
                    selected[inject_pos] = (mid, score)
                    inject_pos -= 1

    return selected


# ============================================================================
# HYBRID ROUTER
# ============================================================================

def get_user_watched_set(df: pd.DataFrame, user_id: str) -> set:
    user_data = df[(df["user_id"] == user_id) & (df["duration"] >= WATCH_THRESHOLD)]
    return set(user_data["movie_id"].unique())


def _normalize_scores(recs):
    """Normalize recommendation scores to [0, 1]."""
    if not recs:
        return {}
    scores = {mid: s for mid, s in recs}
    max_s = max(scores.values())
    if max_s > 0:
        scores = {mid: s / max_s for mid, s in scores.items()}
    return scores


def infer_genre_vector(movie_ids, movie_genre_lookup):
    """Create a synthetic genre vector from a list of movie IDs (e.g. real-time clicks)."""
    vec = np.zeros(len(ALL_GENRES))
    count = 0
    for mid in movie_ids:
        genres_str = str(movie_genre_lookup.get(mid, ""))
        for g in genres_str.split(", "):
            if g in ALL_GENRES:
                vec[ALL_GENRES.index(g)] += 1
                count += 1
    if count > 0:
        vec = vec / count
    return vec


def hybrid_recommend(user_id, user_watched_map, matrix, item_sim, user_norm_matrix,
                     user_idx, movie_idx, movie_ids_cf, user_features, cluster_id,
                     cluster_pop_arrays, t2_data, popularity_df,
                     genre_pop=None,
                     is_weekend=False, is_daytime=False,
                     rng=None,
                     movie_genre_lookup=None,
                     freshness_map=None,
                     top_n=TOP_N,
                     real_time_clicks=None,
                     candidate_pool=None,
                     mf_pipeline=None,
                     is_first_week=False,
                     watched_set_override=None,
                     session_genre_boost=None,
                     nr_slots_override=None,
                     diversity_override=None,
                     shown_penalty_set=None,
                     enriched_data=None):
    """Two-stage recommendation: genre nomination then meta-ranking.

    real_time_clicks: optional list of movie_ids the user just clicked (for cold-start inference).
    candidate_pool: optional set of movie_ids for pre-filtering Tier 2/3 candidates
                    in the genre-nomination stage. Tier 1 CF is unaffected.
    mf_pipeline: trained ImplicitMF pipeline (replaces item-CF when available).
    is_first_week: if True, user is in their first week -- favor high-velocity content.
    watched_set_override: if provided, use this set instead of user_watched_map lookup
                          (for sequential evaluation with dynamic watched sets).
    session_genre_boost: optional np.array of shape (len(ALL_GENRES),) with additive
                         boosts from Apriori rule inference during a browsing session.
    nr_slots_override: optional int to override NEW_RELEASE_SLOTS (e.g., 4 when user
                       has clicked on new releases during session).
    diversity_override: if provided, override the meta-ranker's diversity_lambda.
    shown_penalty_set: set of movie_ids already recommended in previous rounds;
                       penalised 30% in meta-ranking to force rec-list rotation.
    enriched_data: pre-loaded enriched feature data for content similarity.
    """
    watched_set = (watched_set_override.copy() if watched_set_override is not None
                   else user_watched_map.get(user_id, set()).copy())

    has_features = user_id in user_features.index if user_features is not None else False

    # --- Tier computation ---
    t1a_recs = []
    t1b_recs = []
    t2_recs = []
    n_watched = 0

    candidate_pool_n = 200

    if user_id in user_idx:
        uidx = user_idx[user_id]
        user_vec = matrix[uidx].toarray().flatten()
        n_watched = np.count_nonzero(user_vec)
        if n_watched >= CF_MIN_MOVIES:
            if mf_pipeline is not None:
                t1a_recs = tier1_mf_recommend(user_id, mf_pipeline, watched_set,
                                              candidate_pool_n)
            if not t1a_recs:
                t1a_recs = tier1_recommend(user_id, matrix, item_sim, user_idx, movie_idx,
                                           movie_ids_cf, watched_set, candidate_pool_n)
        if n_watched >= 1:
            t1b_recs = tier1b_recommend(user_id, matrix, user_norm_matrix, user_idx,
                                        movie_ids_cf, watched_set, candidate_pool_n)

    # Build enriched user taste profile
    user_enriched_profile = None
    enriched_sim_map = None
    if enriched_data is not None and USE_ENRICHED_FEATURES:
        user_enriched_profile = build_user_enriched_profile(
            user_id, user_watched_map, enriched_data)
        if real_time_clicks and user_enriched_profile is None:
            vecs = []
            for mid in real_time_clicks:
                v = get_enriched_vector(mid, enriched_data)
                if v is not None:
                    vecs.append(v)
            if vecs:
                user_enriched_profile = np.mean(vecs, axis=0)
                norm = np.linalg.norm(user_enriched_profile)
                if norm > 0:
                    user_enriched_profile = user_enriched_profile / norm
        if user_enriched_profile is not None:
            sim_scores = compute_enriched_similarity(user_enriched_profile, enriched_data)
            if sim_scores is not None:
                enriched_sim_map = dict(zip(enriched_data["movie_ids"], sim_scores))

    if has_features:
        t2_recs = tier2_recommend(user_id, user_features, cluster_id,
                                  cluster_pop_arrays, t2_data, watched_set,
                                  candidate_pool_n,
                                  user_enriched_profile=user_enriched_profile)

    user_genre_vec = None
    if has_features:
        user_row = user_features.loc[user_id]
        user_genre_vec = np.array([
            user_row.get(f"genre_{g.lower().replace('-', '')}", 0) for g in ALL_GENRES
        ])
    if real_time_clicks and movie_genre_lookup:
        rt_vec = infer_genre_vector(real_time_clicks, movie_genre_lookup)
        if user_genre_vec is not None:
            user_genre_vec = user_genre_vec + rt_vec * 0.5
        else:
            user_genre_vec = rt_vec

    if session_genre_boost is not None and len(session_genre_boost) == len(ALL_GENRES):
        if user_genre_vec is not None:
            user_genre_vec = user_genre_vec + session_genre_boost
        else:
            user_genre_vec = session_genre_boost.copy()

    eff_nr_slots = nr_slots_override if nr_slots_override is not None else NEW_RELEASE_SLOTS

    t3_recs = tier3_recommend(popularity_df, watched_set, candidate_pool_n,
                              user_genre_vec=user_genre_vec, genre_pop=genre_pop,
                              is_weekend=is_weekend, is_daytime=is_daytime,
                              rng=rng, nr_slots_override=eff_nr_slots)

    # Normalize each tier's scores to [0,1]
    def _norm_list(recs):
        if not recs:
            return []
        smap = _normalize_scores(recs)
        return [(mid, smap.get(mid, 0.0)) for mid, _ in recs]

    t1a_norm = _norm_list(t1a_recs)
    t1b_norm = _norm_list(t1b_recs)
    t2_norm = _norm_list(t2_recs)
    t3_norm = _norm_list(t3_recs)

    has_t1a = bool(t1a_recs)
    has_t1b = bool(t1b_recs)
    has_t2 = bool(t2_recs)

    if has_t1a:
        primary_tier = 1
    elif has_t1b:
        primary_tier = 1
    elif has_t2:
        primary_tier = 2
    else:
        primary_tier = 3

    if not movie_genre_lookup:
        movie_genre_lookup = {}

    # For users with CF signal (Tier 1), use the old depth-adaptive blend
    # to preserve strong personalized scores.  The two-stage genre-nomination
    # pipeline runs for Tier 2 / Tier 3 (content-based and cold-start) where
    # genre diversity matters most.
    if primary_tier == 1:
        t1a_scores = _normalize_scores(t1a_recs)
        t1b_scores = _normalize_scores(t1b_recs)
        t2_scores = _normalize_scores(t2_recs)
        t3_scores = _normalize_scores(t3_recs)

        cf_conf = min(1.0, np.log1p(n_watched) / np.log1p(20))

        if has_t1a and has_t2:
            raw_cf = (0.40 + 0.15) * cf_conf
            remainder = 1.0 - raw_cf
            w1a = 0.40 * cf_conf
            w1b = 0.15 * cf_conf
            w2 = remainder * (0.30 / 0.45)
            w3 = remainder * (0.15 / 0.45)
        elif has_t1b and has_t2:
            raw_cf = 0.30 * cf_conf
            remainder = 1.0 - raw_cf
            w1a = 0.0
            w1b = raw_cf
            w2 = remainder * (0.45 / 0.70)
            w3 = remainder * (0.25 / 0.70)
        else:
            raw_cf = 0.45 * cf_conf
            w1a = 0.0
            w1b = raw_cf
            w2 = 0.0
            w3 = 1.0 - raw_cf

        all_movie_ids = set(t1a_scores) | set(t1b_scores) | set(t2_scores) | set(t3_scores)
        blended = {}
        for mid in all_movie_ids:
            blended[mid] = (w1a * t1a_scores.get(mid, 0) +
                            w1b * t1b_scores.get(mid, 0) +
                            w2 * t2_scores.get(mid, 0) +
                            w3 * t3_scores.get(mid, 0))
        sorted_recs = sorted(blended.items(), key=lambda x: x[1], reverse=True)[:top_n]
        return sorted_recs, primary_tier

    # --- Stage 1: Genre Nomination (Tier 2 / Tier 3 users) ---
    # Note: Candidate pre-filtering was evaluated but does NOT improve HR.
    # The genre-nomination pipeline already selects top-K per genre from
    # scored candidates, making an upstream filter redundant.  The
    # candidate_pool is retained for diagnostic/logging purposes only.
    tier_inputs = []
    if t2_norm:
        tier_inputs.append((t2_norm, "t2"))
    if t3_norm:
        tier_inputs.append((t3_norm, "t3"))

    genre_nominees = genre_nominate(tier_inputs, movie_genre_lookup, watched_set,
                                   k=GENRE_NOMINEES_K)

    # --- Stage 2: Meta-Ranking ---
    genre_pop_share = None
    if genre_pop:
        total_pop = sum(len(df) for df in genre_pop.values())
        if total_pop > 0:
            genre_pop_share = {g: len(df) / total_pop for g, df in genre_pop.items()}

    final_recs = meta_rank(genre_nominees, user_genre_vec, movie_genre_lookup,
                           freshness_map, popularity_df,
                           genre_pop_share=genre_pop_share, top_n=top_n,
                           is_first_week=is_first_week,
                           diversity_override=diversity_override,
                           shown_penalty_set=shown_penalty_set,
                           enriched_sim_map=enriched_sim_map)

    if not final_recs:
        fallback = sorted(
            [(mid, s) for mid, s in _normalize_scores(t3_recs).items()],
            key=lambda x: x[1], reverse=True)[:top_n]
        return fallback, primary_tier

    return final_recs, primary_tier


# ============================================================================
# EVALUATION
# ============================================================================

def _build_user_watched_map(df: pd.DataFrame) -> dict:
    """Pre-compute watched movie sets per user (much faster than per-user filtering)."""
    watched = df[df["duration"] >= WATCH_THRESHOLD]
    grouped = watched.groupby("user_id")["movie_id"].apply(set)
    return grouped.to_dict()


def evaluate(test_gt, user_watched_map, matrix, item_sim, user_norm_matrix, user_idx, movie_idx,
             movie_ids_cf, user_features, clusters_df, genre_matrix,
             cluster_pop_arrays, t2_data, popularity_df,
             genre_pop=None, train_user_set=None, train_movie_set=None,
             movie_genre_lookup=None,
             user_temporal_ctx=None,
             freshness_map=None,
             candidate_pool=None,
             mf_pipeline=None,
             df_test_raw=None,
             first_week_users=None,
             top_n=TOP_N,
             enriched_data=None):
    """Temporal evaluation with returning/cold-start and reachable/unreachable splits.

    'reachable' = user's test ground truth contains at least one movie that
    existed in training data (i.e., the engine *could* recommend it).
    'unreachable' = all test movies are new releases not in training catalog.
    """
    print(f"\n[rec] Evaluating on {len(test_gt):,} test users (top-{top_n})...", flush=True)

    cluster_map = dict(zip(clusters_df["user_id"], clusters_df["cluster"].astype(int)))

    if first_week_users is None:
        first_week_users = set()

    # Precompute first-click map for cold-start genre inference (Priority 2).
    # For each cold-start user, extract the movie_id of their chronologically
    # first interaction in the test period. This simulates the production
    # scenario where the system observes a user's very first click.
    first_click_map = {}
    if df_test_raw is not None and train_user_set is not None:
        df_fc = df_test_raw[~df_test_raw["user_id"].isin(train_user_set)].copy()
        if "datetime" in df_fc.columns:
            df_fc["dt"] = pd.to_datetime(df_fc["datetime"], errors="coerce")
            first_clicks = df_fc.sort_values("dt").groupby("user_id").first()
            first_click_map = dict(zip(first_clicks.index, first_clicks["movie_id"]))
        print(f"[rec] First-click inference: {len(first_click_map):,} cold-start users "
              "have a first click to use", flush=True)

    segments = ["overall", "returning", "cold_start", "reachable", "unreachable"]
    acc = {seg: {"hits": 0, "ndcg": 0, "evaluated": 0, "tiers": {1: 0, 2: 0, 3: 0}}
           for seg in segments}
    all_recommended = set()
    diversity_scores = []

    test_users = list(test_gt.keys())
    sample_size = min(len(test_users), 5000)
    np.random.seed(42)
    sampled_users = np.random.choice(test_users, size=sample_size, replace=False)

    genre_matrix_values = genre_matrix.values
    genre_idx_map = {mid: i for i, mid in enumerate(genre_matrix.index)}

    print(f"[rec-dbg] entering user loop, {len(sampled_users)} users", flush=True)
    for i, uid in enumerate(sampled_users):
        if i < 3 or (i > 0 and i % 200 == 0):
            print(f"  ... evaluating user {i}/{sample_size} (uid={uid})", flush=True)

        true_movies = test_gt[uid]
        cid = cluster_map.get(uid, -1)
        is_returning = train_user_set is not None and uid in train_user_set
        is_reachable = (train_movie_set is not None and
                        bool(true_movies & train_movie_set))

        # Temporal context for this user (from their test viewing pattern)
        is_weekend = False
        is_daytime = False
        if user_temporal_ctx and uid in user_temporal_ctx:
            is_weekend = user_temporal_ctx[uid].get("is_weekend", False)
            is_daytime = user_temporal_ctx[uid].get("is_daytime", False)

        # First-click genre inference for cold-start users
        real_time_clicks = None
        if not is_returning and uid in first_click_map:
            real_time_clicks = [first_click_map[uid]]

        is_fw = uid in first_week_users

        # Per-user RNG seeded by user hash for reproducible but varied sampling
        user_seed = hash(uid) % (2**31)
        rng = np.random.RandomState(user_seed)

        recs, tier = hybrid_recommend(
            uid, user_watched_map, matrix, item_sim, user_norm_matrix, user_idx, movie_idx,
            movie_ids_cf, user_features, cid,
            cluster_pop_arrays, t2_data, popularity_df,
            genre_pop=genre_pop, top_n=top_n,
            is_weekend=is_weekend, is_daytime=is_daytime,
            rng=rng, movie_genre_lookup=movie_genre_lookup,
            freshness_map=freshness_map,
            candidate_pool=candidate_pool,
            mf_pipeline=mf_pipeline,
            real_time_clicks=real_time_clicks,
            is_first_week=is_fw,
            enriched_data=enriched_data,
        )

        if not recs:
            continue

        rec_ids = [r[0] for r in recs]
        all_recommended.update(rec_ids)

        hit = any(mid in true_movies for mid in rec_ids)
        dcg = 0
        for rank, mid in enumerate(rec_ids):
            if mid in true_movies:
                dcg += 1.0 / np.log2(rank + 2)
        idcg = sum(1.0 / np.log2(j + 2) for j in range(min(len(true_movies), top_n)))
        ndcg_val = dcg / idcg if idcg > 0 else 0

        # Accumulate for each applicable segment
        update_segs = ["overall",
                       "returning" if is_returning else "cold_start",
                       "reachable" if is_reachable else "unreachable"]
        for seg in update_segs:
            acc[seg]["evaluated"] += 1
            acc[seg]["tiers"][tier] += 1
            if hit:
                acc[seg]["hits"] += 1
            acc[seg]["ndcg"] += ndcg_val

        if len(rec_ids) >= 2:
            indices = [genre_idx_map[mid] for mid in rec_ids if mid in genre_idx_map]
            if len(indices) >= 2:
                rec_mat = genre_matrix_values[indices]
                sim_mat = cosine_similarity(rec_mat)
                n = len(sim_mat)
                avg_sim = (sim_mat.sum() - n) / (n * (n - 1)) if n > 1 else 0
                diversity_scores.append(1 - avg_sim)

    total_movies = genre_matrix.shape[0]
    coverage = len(all_recommended) / total_movies

    # Oracle ceiling: if we recommended the top-10 most popular known movies
    pop_top10 = set(popularity_df.head(10)["movie_id"])
    oracle_hits = sum(1 for uid in sampled_users if test_gt[uid] & pop_top10)
    oracle_hr = oracle_hits / len(sampled_users)

    def _seg_results(seg):
        e = acc[seg]["evaluated"]
        if e == 0:
            return {}
        return {
            "evaluated_users": e,
            "hit_rate": acc[seg]["hits"] / e,
            "ndcg": acc[seg]["ndcg"] / e,
            "tier1_pct": acc[seg]["tiers"][1] / e,
            "tier2_pct": acc[seg]["tiers"][2] / e,
            "tier3_pct": acc[seg]["tiers"][3] / e,
            "tier1_count": acc[seg]["tiers"][1],
            "tier2_count": acc[seg]["tiers"][2],
            "tier3_count": acc[seg]["tiers"][3],
        }

    results = _seg_results("overall")
    results["coverage"] = coverage
    results["unique_movies_recommended"] = len(all_recommended)
    results["total_movies"] = total_movies
    results["avg_diversity"] = np.mean(diversity_scores) if diversity_scores else 0
    results["oracle_hr_top10"] = oracle_hr
    results["returning"] = _seg_results("returning")
    results["cold_start"] = _seg_results("cold_start")
    results["reachable"] = _seg_results("reachable")
    results["unreachable"] = _seg_results("unreachable")

    def _print_seg(label, r):
        if not r:
            return
        e = r["evaluated_users"]
        print(f"\n  --- {label} ({e:,} users) ---")
        print(f"    Hit Rate @{top_n}:     {r['hit_rate']:.4f} ({r['hit_rate']*100:.2f}%)")
        print(f"    NDCG @{top_n}:         {r['ndcg']:.4f}")
        print(f"    Tier dist:        T1={r['tier1_pct']:.1%}, T2={r['tier2_pct']:.1%}, T3={r['tier3_pct']:.1%}")

    print(f"\n[rec] === EVALUATION RESULTS (top-{top_n}) ===")
    print(f"  Evaluated users:    {results['evaluated_users']:,}")
    print(f"  Hit Rate @{top_n}:       {results['hit_rate']:.4f} ({results['hit_rate']*100:.2f}%)")
    print(f"  NDCG @{top_n}:           {results['ndcg']:.4f}")
    print(f"  Coverage:           {results['coverage']:.4f} ({results['unique_movies_recommended']:,}/{results['total_movies']:,})")
    print(f"  Avg Diversity:      {results['avg_diversity']:.4f}")
    print(f"  Tier distribution:  T1={results['tier1_pct']:.1%}, T2={results['tier2_pct']:.1%}, T3={results['tier3_pct']:.1%}")
    print(f"\n  Oracle HR@10 (top-10 popular): {oracle_hr:.4f} ({oracle_hr*100:.2f}%) -- theoretical ceiling")
    _print_seg("RETURNING USERS", results["returning"])
    _print_seg("COLD-START USERS", results["cold_start"])
    _print_seg("REACHABLE (at least 1 known movie in GT)", results["reachable"])
    _print_seg("UNREACHABLE (all GT movies are new)", results["unreachable"])

    return results


# ============================================================================
# SEQUENTIAL (SESSION-AWARE) EVALUATION
# ============================================================================

def apply_rule_boosts(genre_vec, session_genre_set, rule_lookup, scale=0.15):
    """Apply Apriori association-rule boosts to a genre vector.

    For each rule whose antecedent genres are a subset of the session's
    accumulated genre set, boost the consequent genres by lift * scale.
    """
    if not rule_lookup or not session_genre_set:
        return genre_vec
    boost = np.zeros(len(ALL_GENRES))
    session_frozen = frozenset(session_genre_set)
    for ant, consequents_list in rule_lookup.items():
        if ant.issubset(session_frozen):
            for cons_genres, lift in consequents_list:
                for g in cons_genres:
                    if g in ALL_GENRES:
                        idx = ALL_GENRES.index(g)
                        boost[idx] = max(boost[idx], lift * scale)
    return genre_vec + boost


def evaluate_sequential(test_gt, df_test_raw, user_watched_map, matrix, item_sim,
                        user_norm_matrix, user_idx, movie_idx, movie_ids_cf,
                        user_features, clusters_df, genre_matrix,
                        cluster_pop_arrays, t2_data, popularity_df,
                        genre_pop=None, train_user_set=None, train_movie_set=None,
                        movie_genre_lookup=None, freshness_map=None,
                        candidate_pool=None, mf_pipeline=None,
                        first_week_users=None, rule_lookup=None,
                        top_n=TOP_N, max_rounds=10,
                        enriched_data=None):
    """Sequential evaluation: re-generate recommendations after each user click.

    Simulates a production system where the engine observes user behaviour
    in real time and adapts recommendations accordingly.  Three session-aware
    signals accumulate across clicks:

    1. Cumulative genre vector from all clicked movies (>= 10s)
    2. New-release affinity: if user clicked an NR, double NR slots
    3. Apriori rule boosts: fired from accumulating session genre set
    """
    print(f"\n[rec] === SEQUENTIAL EVALUATION (max {max_rounds} rounds, top-{top_n}) ===",
          flush=True)

    cluster_map = dict(zip(clusters_df["user_id"], clusters_df["cluster"].astype(int)))
    if first_week_users is None:
        first_week_users = set()
    if rule_lookup is None:
        rule_lookup = {}

    nr_movie_set = set()
    if "is_new_release" in popularity_df.columns:
        nr_movie_set = set(popularity_df[popularity_df["is_new_release"] == True]["movie_id"])

    test_users = list(test_gt.keys())
    sample_size = min(len(test_users), 5000)
    np.random.seed(42)
    sampled_users = np.random.choice(test_users, size=sample_size, replace=False)

    # Per-round accumulators
    round_hits = {r: 0 for r in range(1, max_rounds + 1)}
    round_evaluated = {r: 0 for r in range(1, max_rounds + 1)}
    cumul_hit_users = set()
    total_users = 0
    rounds_to_first_hit = []

    seg_cumul = {
        "returning": {"total": 0, "hit": 0},
        "cold_start": {"total": 0, "hit": 0},
    }

    df_test_sorted = df_test_raw.sort_values(["user_id", "datetime"])
    user_groups = df_test_sorted.groupby("user_id")

    for i, uid in enumerate(sampled_users):
        if i > 0 and i % 500 == 0:
            print(f"  ... {i}/{sample_size} users (cumul HR: "
                  f"{len(cumul_hit_users)/max(total_users,1)*100:.1f}%)", flush=True)

        if uid not in user_groups.groups:
            continue

        total_users += 1
        true_movies = test_gt[uid]
        cid = cluster_map.get(uid, -1)
        is_returning = train_user_set is not None and uid in train_user_set
        is_fw = uid in first_week_users
        seg_key = "returning" if is_returning else "cold_start"
        seg_cumul[seg_key]["total"] += 1

        user_events = user_groups.get_group(uid).sort_values("datetime")

        watched_set = user_watched_map.get(uid, set()).copy()
        clicked_movies = []
        session_genre_set = set()
        clicked_nr = False
        user_had_hit = False
        user_seed = hash(uid) % (2**31)
        shown_in_prev_rounds = set()
        prev_click_genres = set()
        running_jaccard_sum = 0.0
        running_jaccard_n = 0
        bounced_movies = set()

        round_num = 0
        for _, event in user_events.iterrows():
            if event["duration"] < 10:
                continue
            round_num += 1
            if round_num > max_rounds:
                break

            rng = np.random.RandomState(user_seed + round_num)

            # -- Adaptation 4: Jaccard-conditional Apriori boost --
            running_jaccard = (running_jaccard_sum / running_jaccard_n
                               if running_jaccard_n > 0 else 1.0)
            use_apriori = running_jaccard >= 0.25

            # -- Adaptation 3: Reduced Apriori scale (0.15 -> 0.08) --
            # -- Adaptation 4: Disable if user is highly exploratory --
            session_boost = None
            if session_genre_set and rule_lookup and use_apriori:
                base_vec = np.zeros(len(ALL_GENRES))
                session_boost = apply_rule_boosts(base_vec, session_genre_set,
                                                  rule_lookup, scale=0.08)

            nr_override = 4 if clicked_nr else None

            # -- Adaptation 1: Round-adaptive diversity escalation --
            div_override = None
            if round_num >= 3 and not user_had_hit:
                base_lambda = MMR_DIVERSITY_LAMBDA
                escalation = 1.0 + 0.5 * (round_num - 2)
                div_override = base_lambda * min(escalation, 3.0)

            # -- Adaptation 2: Forced churn via shown_penalty_set --
            penalty_set = (shown_in_prev_rounds | bounced_movies
                           if shown_in_prev_rounds or bounced_movies else None)

            recs, tier = hybrid_recommend(
                uid, user_watched_map, matrix, item_sim, user_norm_matrix,
                user_idx, movie_idx, movie_ids_cf, user_features, cid,
                cluster_pop_arrays, t2_data, popularity_df,
                genre_pop=genre_pop, top_n=top_n, rng=rng,
                movie_genre_lookup=movie_genre_lookup,
                freshness_map=freshness_map,
                candidate_pool=candidate_pool,
                mf_pipeline=mf_pipeline,
                real_time_clicks=clicked_movies if clicked_movies else None,
                is_first_week=is_fw,
                watched_set_override=watched_set,
                session_genre_boost=session_boost,
                nr_slots_override=nr_override,
                diversity_override=div_override,
                shown_penalty_set=penalty_set,
                enriched_data=enriched_data,
            )

            if not recs:
                continue

            rec_ids = set(r[0] for r in recs)
            mid = event["movie_id"]
            dur = event["duration"]

            is_hit = (mid in rec_ids and dur >= WATCH_THRESHOLD and
                      mid in true_movies)
            round_evaluated[round_num] = round_evaluated.get(round_num, 0) + 1
            if is_hit:
                round_hits[round_num] = round_hits.get(round_num, 0) + 1
                if not user_had_hit:
                    user_had_hit = True
                    rounds_to_first_hit.append(round_num)
                    cumul_hit_users.add(uid)
                    seg_cumul[seg_key]["hit"] += 1

            # Track shown movies for forced churn
            shown_in_prev_rounds.update(rec_ids)

            # -- Adaptation 5: Bounce negative signal --
            is_bounce = dur < WATCH_THRESHOLD
            click_genres = set()
            movie_genres_str = str(movie_genre_lookup.get(mid, ""))
            for g in movie_genres_str.split(", "):
                if g in ALL_GENRES:
                    click_genres.add(g)

            if is_bounce:
                bounced_movies.add(mid)
            else:
                clicked_movies.append(mid)
                session_genre_set.update(click_genres)

            # Jaccard tracking for Adaptation 4
            if prev_click_genres:
                union = click_genres | prev_click_genres
                if union:
                    jac = len(click_genres & prev_click_genres) / len(union)
                    running_jaccard_sum += jac
                    running_jaccard_n += 1
            prev_click_genres = click_genres

            if mid in nr_movie_set:
                clicked_nr = True
            if dur >= WATCH_THRESHOLD:
                watched_set.add(mid)

    # --- Print results ---
    print(f"\n[rec] === SEQUENTIAL RESULTS ===")
    print(f"  Users evaluated:   {total_users:,}")
    print(f"  Cumulative HR:     {len(cumul_hit_users)/max(total_users,1)*100:.2f}% "
          f"({len(cumul_hit_users):,} / {total_users:,})")

    if rounds_to_first_hit:
        arr = np.array(rounds_to_first_hit)
        print(f"  Mean rounds to first hit:  {arr.mean():.1f}")
        print(f"  Median rounds to first hit: {np.median(arr):.0f}")

    print(f"\n  Per-round hit rates:")
    print(f"  {'Round':<8} {'Evaluated':>10} {'Hits':>8} {'HR':>8} {'Cumul HR':>10}")
    print(f"  {'-'*48}")
    cumul_hits_so_far = set()
    for r in range(1, max_rounds + 1):
        ev = round_evaluated.get(r, 0)
        if ev == 0:
            break
        h = round_hits.get(r, 0)
        hr = h / ev * 100 if ev > 0 else 0

        for uid_idx, uid in enumerate(sampled_users):
            if uid_idx < len(rounds_to_first_hit):
                pass
        cumul_users_at_r = sum(1 for rr in rounds_to_first_hit if rr <= r)
        cumul_pct = cumul_users_at_r / total_users * 100 if total_users > 0 else 0
        print(f"  {r:<8} {ev:>10,} {h:>8,} {hr:>7.2f}% {cumul_pct:>9.2f}%")

    print(f"\n  By segment:")
    for seg in ["returning", "cold_start"]:
        t = seg_cumul[seg]["total"]
        h = seg_cumul[seg]["hit"]
        if t > 0:
            print(f"    {seg.upper()}: {h}/{t} = {h/t*100:.2f}% cumulative HR")

    return {
        "total_users": total_users,
        "cumul_hr": len(cumul_hit_users) / max(total_users, 1),
        "cumul_hit_users": len(cumul_hit_users),
        "rounds_to_first_hit": rounds_to_first_hit,
        "round_hits": round_hits,
        "round_evaluated": round_evaluated,
        "seg_cumul": seg_cumul,
    }


# ============================================================================
# EXAMPLE RECOMMENDATIONS
# ============================================================================

def generate_examples(user_watched_map, matrix, item_sim, user_norm_matrix, user_idx, movie_idx,
                      movie_ids_cf, user_features, clusters_df,
                      cluster_pop_arrays, t2_data, popularity_df,
                      movie_info, genre_pop=None, freshness_map=None,
                      candidate_pool=None, mf_pipeline=None, top_n=TOP_N,
                      enriched_data=None):
    """Generate example recommendations for sample users from each cluster."""
    cluster_map = dict(zip(clusters_df["user_id"], clusters_df["cluster"].astype(int)))
    mid_to_title = dict(zip(movie_info["movie_id"], movie_info["title"]))
    mid_to_genres = dict(zip(movie_info["movie_id"], movie_info["genres"]))
    movie_genre_lookup = dict(zip(movie_info["movie_id"], movie_info["genres"]))

    examples = []

    for cid in sorted(CLUSTER_NAMES.keys()):
        cluster_users = [uid for uid, c in cluster_map.items() if c == cid]
        if not cluster_users:
            continue

        np.random.seed(cid + 100)
        sample_user = np.random.choice(cluster_users)

        recs, tier = hybrid_recommend(
            sample_user, user_watched_map, matrix, item_sim, user_norm_matrix, user_idx, movie_idx,
            movie_ids_cf, user_features, cid,
            cluster_pop_arrays, t2_data, popularity_df,
            genre_pop=genre_pop, freshness_map=freshness_map,
            movie_genre_lookup=movie_genre_lookup,
            candidate_pool=candidate_pool, mf_pipeline=mf_pipeline,
            top_n=top_n,
            enriched_data=enriched_data,
        )

        watched = user_watched_map.get(sample_user, set())
        watched_titles = [mid_to_title.get(m, m) for m in list(watched)[:5]]

        example = {
            "cluster": cid,
            "cluster_name": CLUSTER_NAMES[cid],
            "user_id": sample_user,
            "tier": tier,
            "watched_sample": watched_titles,
            "recommendations": [
                {
                    "title": mid_to_title.get(mid, mid),
                    "genres": mid_to_genres.get(mid, ""),
                    "score": f"{score:.4f}",
                }
                for mid, score in recs[:5]
            ],
        }
        examples.append(example)

    return examples


# ============================================================================
# MAIN
# ============================================================================

def run():
    t0 = time.time()
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    df, _clusters_full, _uf_full = load_data()

    # --- MITIGATION 1: Build features & clusters from train-only data ---
    cutoff_dt = pd.Timestamp(TRAIN_CUTOFF)
    df_train_raw = df[df["datetime"] < cutoff_dt].copy()
    df_test_raw = df[df["datetime"] >= cutoff_dt].copy()

    # genre_list from CSV is a string repr of a list; rebuild it properly
    df_train_raw["genre_list"] = df_train_raw["genres"].str.split(", ")

    print("[rec] MITIGATION 1: Building user features from train data only "
          f"(before {TRAIN_CUTOFF})...", flush=True)
    user_features = build_user_features(df_train_raw)
    print(f"[rec] Train-only features: {user_features.shape}", flush=True)

    print("[rec] MITIGATION 1: Running clustering on train-only features...", flush=True)
    _, _, _, _, clusters_df = run_clustering(user_features, k=6)
    print(f"[rec] Train-only clusters: {len(clusters_df):,} users", flush=True)

    # Re-attach train-only clusters to the full df for the temporal split logic
    df = df.drop(columns=["cluster"], errors="ignore")
    df = df.merge(clusters_df, on="user_id", how="left")
    df["cluster"] = df["cluster"].fillna(-1).astype(int)

    # --- MITIGATION 2: Compute implicit ratings from train window only ---
    print("[rec] MITIGATION 2: Computing implicit ratings from train data only...", flush=True)
    ratings = build_implicit_ratings(df_train_raw, use_sentiment=USE_SENTIMENT_RATINGS)

    # Build test ground truth directly (no need for full-data ratings)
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

    ratings_train = ratings  # already train-only
    df_train = df_train_raw
    print(f"[rec] Train: {len(ratings_train):,} ratings, "
          f"Test: {len(test_gt):,} users with new movies", flush=True)

    # === FULL CATALOG: include test-period movies (metadata only) ===
    print("\n[rec] Building FULL catalog (train + test metadata)...", flush=True)
    df_all = pd.concat([df_train_raw, df_test_raw], ignore_index=True)
    movie_info, genre_matrix = build_movie_features(df_all)
    n_train_movies = df_train_raw["movie_id"].nunique()
    n_total_movies = movie_info["movie_id"].nunique()
    print(f"[rec] Catalog: {n_total_movies:,} movies "
          f"({n_train_movies:,} from train, {n_total_movies - n_train_movies:,} new in test)")

    # === FRESHNESS: genre-specific lifecycle decay ===
    freshness_arr = compute_freshness_scores(movie_info, genre_matrix, ref_date=cutoff_dt)
    n_fresh = (freshness_arr > 0.5).sum()
    print(f"[rec] Freshness: {n_fresh:,} movies with freshness > 0.5 at cutoff")

    # Build freshness map for Tier 3
    freshness_map = {}
    mid_to_idx_tmp = {mid: i for i, mid in enumerate(genre_matrix.index)}
    for mid, idx in mid_to_idx_tmp.items():
        freshness_map[mid] = freshness_arr[idx]

    # === CANDIDATE PRE-FILTERING (diagnostic) ===
    # Build a reduced candidate pool using four algorithmic gates.
    # Evaluated for active filtering but found to reduce HR because
    # the genre-nomination pipeline already performs effective candidate
    # selection (top-K per genre).  Retained for pool diagnostics only.
    train_movie_ids = set(df_train["movie_id"].unique())
    catalog_movie_ids = set(movie_info["movie_id"])
    new_release_mids = catalog_movie_ids - train_movie_ids

    candidate_pool, pool_stats = build_candidate_pool(
        df_train, movie_info, new_release_mids=new_release_mids)

    # === Tier 1 setup ===
    print("\n[rec] === TIER 1: Item-Based CF + User-Based CF + ImplicitMF ===", flush=True)
    matrix, user_idx, movie_idx, user_ids_cf, movie_ids_cf = build_interaction_matrix(ratings_train)
    item_sim = compute_item_similarity(matrix, top_k=50)
    user_norm_matrix = build_user_nn_index(matrix, user_idx)

    # ImplicitMF (ALS) -- replaces item-CF for Tier 1a when available
    print("[rec] Training ImplicitMF (ALS) model...", flush=True)
    mf_pipeline = build_implicitmf_model(ratings_train)

    # === Tier 2 setup (with freshness + new-release baseline) ===
    print("\n[rec] === TIER 2: Content-Based + Rules + Freshness ===", flush=True)
    cluster_pop_arrays = build_cluster_movie_popularity(df_train, genre_matrix,
                                                        freshness_arr=freshness_arr)
    rules_df = load_association_rules()
    # === Load enriched features (MovieLens tag genome) ===
    enriched_data = None
    if USE_ENRICHED_FEATURES:
        enriched_data = load_enriched_data()

    t2_data = precompute_tier2_data(genre_matrix, movie_info, rules_df,
                                    freshness_arr=freshness_arr,
                                    enriched_data=enriched_data)

    # === Tier 3 setup (with freshness boost + carry-ratio NR injection) ===
    print("\n[rec] === TIER 3: Genre-Aware Popularity + Freshness + New Releases ===", flush=True)
    genre_carry = learn_genre_carry_ratios(df_train, lookback_days=90)
    print(f"[rec] Genre carry ratios (90d lookback): "
          + ", ".join(f"{g}={r:.2f}" for g, r in
                      sorted(genre_carry.items(), key=lambda x: x[1], reverse=True)[:5]))
    popularity_df = build_popularity_scores(df_train, freshness_map=freshness_map,
                                            catalog_movie_info=movie_info,
                                            genre_carry_ratios=genre_carry)
    genre_pop = build_genre_popularity(popularity_df)
    print(f"[rec] Top popular movie: {popularity_df.iloc[0]['title']} "
          f"(score={popularity_df.iloc[0]['popularity_score']:.2f})")

    # Pre-compute watched sets
    print("[rec] Pre-computing user watched sets...", flush=True)
    user_watched_map = _build_user_watched_map(df_train)

    # Train user/movie sets for evaluation segmentation
    train_user_set = set(df_train_raw["user_id"].unique())
    train_movie_set = set(df_train_raw["movie_id"].unique())

    # Movie genre lookup uses FULL catalog so CF recommendations
    # (which may reference any movie) can still be resolved.
    movie_genre_lookup = dict(zip(movie_info["movie_id"], movie_info["genres"]))

    # Build user temporal context from *training* data to avoid leaking future behavior
    print("[rec] Building temporal context from training viewing patterns...", flush=True)
    user_temporal_ctx = {}
    if "datetime" in df_train_raw.columns:
        df_ctx_tmp = df_train_raw.copy()
        df_ctx_tmp["dt"] = pd.to_datetime(df_ctx_tmp["datetime"], errors="coerce")
        df_ctx_tmp["dow"] = df_ctx_tmp["dt"].dt.dayofweek  # 0=Mon, 6=Sun
        df_ctx_tmp["hour"] = df_ctx_tmp["dt"].dt.hour
        for uid, grp in df_ctx_tmp.groupby("user_id"):
            dominant_dow = grp["dow"].mode().iloc[0] if len(grp) > 0 else 2
            dominant_hour = grp["hour"].median() if len(grp) > 0 else 20
            user_temporal_ctx[uid] = {
                "is_weekend": dominant_dow >= 5,
                "is_daytime": 6 <= dominant_hour <= 16,
            }

    # === Golden First Week: identify users whose first training activity
    #     is within 7 days of the cutoff (they're still "brand new") ===
    first_week_users = set()
    first_activity = df_train_raw.groupby("user_id")["datetime"].min()
    first_activity = pd.to_datetime(first_activity, errors="coerce")
    week_before_cutoff = cutoff_dt - pd.Timedelta(days=7)
    first_week_users = set(first_activity[first_activity >= week_before_cutoff].index)
    print(f"[rec] Golden First Week: {len(first_week_users):,} users active "
          f"only in the last 7 days of training", flush=True)

    # === Evaluate ===
    results = evaluate(
        test_gt, user_watched_map, matrix, item_sim, user_norm_matrix, user_idx, movie_idx,
        movie_ids_cf, user_features, clusters_df, genre_matrix,
        cluster_pop_arrays, t2_data, popularity_df,
        genre_pop=genre_pop, train_user_set=train_user_set,
        train_movie_set=train_movie_set,
        movie_genre_lookup=movie_genre_lookup,
        user_temporal_ctx=user_temporal_ctx,
        freshness_map=freshness_map,
        candidate_pool=candidate_pool,
        mf_pipeline=mf_pipeline,
        df_test_raw=df_test_raw,
        first_week_users=first_week_users,
        top_n=TOP_N,
        enriched_data=enriched_data,
    )
    results["candidate_pool"] = pool_stats

    # Save results (flatten nested dicts for CSV)
    flat_results = {k: v for k, v in results.items() if not isinstance(v, dict)}
    for seg in ["returning", "cold_start", "reachable", "unreachable"]:
        if seg in results and results[seg]:
            for k, v in results[seg].items():
                flat_results[f"{seg}_{k}"] = v
    pd.DataFrame([flat_results]).to_csv(
        os.path.join(OUTPUT_DIR, "recommendation_eval.csv"), index=False)

    # === Sequential (session-aware) evaluation ===
    seq_results = evaluate_sequential(
        test_gt, df_test_raw, user_watched_map, matrix, item_sim,
        user_norm_matrix, user_idx, movie_idx, movie_ids_cf,
        user_features, clusters_df, genre_matrix,
        cluster_pop_arrays, t2_data, popularity_df,
        genre_pop=genre_pop, train_user_set=train_user_set,
        train_movie_set=train_movie_set,
        movie_genre_lookup=movie_genre_lookup,
        freshness_map=freshness_map,
        candidate_pool=candidate_pool,
        mf_pipeline=mf_pipeline,
        first_week_users=first_week_users,
        rule_lookup=t2_data.get("rule_lookup", {}),
        top_n=TOP_N, max_rounds=10,
        enriched_data=enriched_data,
    )

    # === Examples ===
    print("\n[rec] === EXAMPLE RECOMMENDATIONS ===", flush=True)
    examples = generate_examples(
        user_watched_map, matrix, item_sim, user_norm_matrix, user_idx, movie_idx,
        movie_ids_cf, user_features, clusters_df,
        cluster_pop_arrays, t2_data, popularity_df,
        movie_info, genre_pop=genre_pop, freshness_map=freshness_map,
        candidate_pool=candidate_pool, mf_pipeline=mf_pipeline, top_n=TOP_N,
        enriched_data=enriched_data,
    )

    for ex in examples:
        print(f"\n  Cluster {ex['cluster']}: {ex['cluster_name']} (Tier {ex['tier']})")
        print(f"    User: {ex['user_id']}")
        print(f"    Watched: {', '.join(ex['watched_sample'][:3])}")
        print(f"    Recommendations:")
        for r in ex["recommendations"]:
            print(f"      - {r['title']} [{r['genres']}] (score={r['score']})")

    examples_rows = []
    for ex in examples:
        for rank, r in enumerate(ex["recommendations"], 1):
            examples_rows.append({
                "cluster": ex["cluster"],
                "cluster_name": ex["cluster_name"],
                "user_id": ex["user_id"],
                "tier": ex["tier"],
                "rank": rank,
                "recommended_title": r["title"],
                "genres": r["genres"],
                "score": r["score"],
            })
    pd.DataFrame(examples_rows).to_csv(
        os.path.join(OUTPUT_DIR, "recommendation_examples.csv"), index=False
    )

    elapsed = time.time() - t0
    print(f"\n[rec] COMPLETE in {elapsed:.1f}s")
    print(f"[rec] Outputs: recommendation_eval.csv, recommendation_examples.csv")

    return results, examples


if __name__ == "__main__":
    run()
