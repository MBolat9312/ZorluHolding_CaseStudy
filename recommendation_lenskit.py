"""
LensKit Recommendation Engine -- Side-by-Side Comparison (Task 1.1)
===================================================================
Runs multiple LensKit algorithms (ItemKNN, UserKNN, ImplicitMF, PopScore)
with the same temporal split and evaluation protocol as our hand-built
engine, producing a direct metric comparison.

Usage:
    python recommendation_lenskit.py
"""

import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

warnings.filterwarnings("ignore", category=FutureWarning)

OUTPUT_DIR = "outputs"
WATCH_THRESHOLD = 60
MEDIAN_MOVIE_DURATION = 6300
TRAIN_CUTOFF = "2019-04-01"
TOP_N = 10

ALL_GENRES = [
    "Drama", "Comedy", "Action", "Thriller", "Adventure",
    "Romance", "Sci-Fi", "Crime", "Fantasy", "Mystery",
    "Documentary", "Family", "Horror", "Biography", "Animation",
    "History", "Music", "War", "Musical", "Sport", "Western",
]


def load_and_split():
    """Load data, build implicit ratings, and perform temporal split."""
    sys.stdout.reconfigure(line_buffering=True)
    print("[lk] Loading cleaned_data.csv...", flush=True)
    df = pd.read_csv(
        os.path.join(OUTPUT_DIR, "cleaned_data.csv"),
        usecols=["datetime", "duration", "title", "genres", "movie_id",
                 "user_id", "release_year", "watched"],
    )
    df["datetime"] = pd.to_datetime(df["datetime"])
    print(f"[lk] Loaded {len(df):,} rows, {df['user_id'].nunique():,} users, "
          f"{df['movie_id'].nunique():,} movies", flush=True)

    cutoff = pd.Timestamp(TRAIN_CUTOFF)
    df_train = df[df["datetime"] < cutoff]
    df_test = df[df["datetime"] >= cutoff]

    # Implicit ratings from train data only
    watched_train = df_train[df_train["duration"] >= WATCH_THRESHOLD].copy()
    ratings = watched_train.groupby(["user_id", "movie_id"]).agg(
        total_duration=("duration", "sum"),
    ).reset_index()
    ratings["rating"] = (ratings["total_duration"] / MEDIAN_MOVIE_DURATION).clip(upper=1.0)
    ratings_df = ratings[["user_id", "movie_id", "rating"]].copy()

    # Test ground truth: (user, movie) pairs watched in test but not in train
    watched_test = df_test[df_test["duration"] >= WATCH_THRESHOLD]
    test_keys = watched_test[["user_id", "movie_id"]].drop_duplicates()
    train_keys = watched_train[["user_id", "movie_id"]].drop_duplicates()
    test_only = test_keys.merge(train_keys, on=["user_id", "movie_id"],
                                how="left", indicator=True)
    test_only = test_only[test_only["_merge"] == "left_only"][["user_id", "movie_id"]]

    test_gt = {}
    for uid, mid in zip(test_only["user_id"], test_only["movie_id"]):
        test_gt.setdefault(uid, set()).add(mid)

    train_user_set = set(df_train["user_id"].unique())
    train_movie_set = set(df_train["movie_id"].unique())

    # Genre matrix for diversity calculation
    movie_info = df_train.groupby("movie_id").agg(
        genres=("genres", "first"),
    ).reset_index()
    genre_matrix = pd.DataFrame(0, index=movie_info["movie_id"], columns=ALL_GENRES)
    for _, row in movie_info.iterrows():
        if pd.notna(row["genres"]):
            for g in str(row["genres"]).split(", "):
                if g in ALL_GENRES:
                    genre_matrix.loc[row["movie_id"], g] = 1

    print(f"[lk] Train: {len(ratings_df):,} ratings, "
          f"Test: {len(test_gt):,} users with new movies", flush=True)

    return (ratings_df, test_gt, train_user_set, train_movie_set,
            genre_matrix, df_train)


def build_lenskit_dataset(ratings_df):
    """Convert ratings DataFrame to a LensKit Dataset."""
    from lenskit.data import from_interactions_df

    ds = from_interactions_df(
        ratings_df.copy(),
        user_col="user_id",
        item_col="movie_id",
        rating_col="rating",
    )
    print(f"[lk] LensKit Dataset: {ds.user_count:,} users, "
          f"{ds.item_count:,} items, {ds.interaction_count:,} interactions", flush=True)
    return ds


def define_models():
    """Define all LensKit models to evaluate."""
    from lenskit.knn import ItemKNNScorer, UserKNNScorer
    from lenskit.als import ImplicitMFScorer
    from lenskit.basic import PopScorer

    models = {
        "ItemKNN_k20": ItemKNNScorer(feedback="implicit", max_nbrs=20),
        "ItemKNN_k50": ItemKNNScorer(feedback="implicit", max_nbrs=50),
        "UserKNN_k30": UserKNNScorer(feedback="implicit", max_nbrs=30),
        "ImplicitMF_f50": ImplicitMFScorer(embedding_size=50, use_ratings=True, weight=40),
        "ImplicitMF_f100": ImplicitMFScorer(embedding_size=100, use_ratings=True, weight=40),
        "PopScore": PopScorer(score="quantile"),
    }
    return models


def train_and_recommend(model_name, scorer, train_ds, test_users, top_n=TOP_N):
    """Train a model and generate top-N recommendations for test users."""
    from lenskit.pipeline import topn_pipeline
    from lenskit.batch import recommend

    print(f"[lk] Training {model_name}...", flush=True)
    t0 = time.time()

    pipe = topn_pipeline(scorer, predicts_ratings=False)
    pipe.train(train_ds)
    train_time = time.time() - t0
    print(f"[lk]   Trained in {train_time:.1f}s", flush=True)

    print(f"[lk]   Generating recommendations for {len(test_users):,} users...", flush=True)
    t1 = time.time()
    recs = recommend(pipe, test_users, n=top_n)
    rec_time = time.time() - t1
    print(f"[lk]   Recommended in {rec_time:.1f}s", flush=True)

    return recs, train_time, rec_time


def evaluate_model(model_name, recs, test_gt, train_user_set, train_movie_set,
                   genre_matrix, top_n=TOP_N):
    """Evaluate a single model's recommendations with segmented metrics."""
    genre_matrix_values = genre_matrix.values
    genre_idx_map = {mid: i for i, mid in enumerate(genre_matrix.index)}

    segments = ["overall", "returning", "cold_start", "reachable", "unreachable"]
    acc = {seg: {"hits": 0, "ndcg": 0, "evaluated": 0}
           for seg in segments}
    all_recommended = set()
    diversity_scores = []

    # LensKit returns an ItemListCollection; iterate over user keys
    for key, item_list in recs:
        uid = key.user_id
        if uid not in test_gt:
            continue

        true_movies = test_gt[uid]
        is_returning = uid in train_user_set
        is_reachable = bool(true_movies & train_movie_set)

        rec_ids = list(item_list.ids())
        if not rec_ids:
            continue

        all_recommended.update(rec_ids)

        hit = any(mid in true_movies for mid in rec_ids)
        dcg = 0
        for rank, mid in enumerate(rec_ids):
            if mid in true_movies:
                dcg += 1.0 / np.log2(rank + 2)
        idcg = sum(1.0 / np.log2(j + 2) for j in range(min(len(true_movies), top_n)))
        ndcg_val = dcg / idcg if idcg > 0 else 0

        update_segs = ["overall",
                       "returning" if is_returning else "cold_start",
                       "reachable" if is_reachable else "unreachable"]
        for seg in update_segs:
            acc[seg]["evaluated"] += 1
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
    coverage = len(all_recommended) / total_movies if total_movies > 0 else 0

    def _seg_results(seg):
        e = acc[seg]["evaluated"]
        if e == 0:
            return {"evaluated": 0, "hit_rate": 0, "ndcg": 0}
        return {
            "evaluated": e,
            "hit_rate": acc[seg]["hits"] / e,
            "ndcg": acc[seg]["ndcg"] / e,
        }

    results = {
        "model": model_name,
        "overall_evaluated": acc["overall"]["evaluated"],
        "overall_hr": _seg_results("overall")["hit_rate"],
        "overall_ndcg": _seg_results("overall")["ndcg"],
        "returning_evaluated": _seg_results("returning")["evaluated"],
        "returning_hr": _seg_results("returning")["hit_rate"],
        "returning_ndcg": _seg_results("returning")["ndcg"],
        "cold_start_evaluated": _seg_results("cold_start")["evaluated"],
        "cold_start_hr": _seg_results("cold_start")["hit_rate"],
        "cold_start_ndcg": _seg_results("cold_start")["ndcg"],
        "reachable_evaluated": _seg_results("reachable")["evaluated"],
        "reachable_hr": _seg_results("reachable")["hit_rate"],
        "reachable_ndcg": _seg_results("reachable")["ndcg"],
        "unreachable_evaluated": _seg_results("unreachable")["evaluated"],
        "unreachable_hr": _seg_results("unreachable")["hit_rate"],
        "coverage": coverage,
        "unique_recommended": len(all_recommended),
        "diversity": np.mean(diversity_scores) if diversity_scores else 0,
    }

    return results


def print_results(all_results):
    """Print a formatted comparison table."""
    print("\n" + "=" * 100)
    print("LENSKIT MODEL COMPARISON")
    print("=" * 100)
    header = (f"{'Model':<20} {'Overall HR@10':>14} {'Returning HR':>14} "
              f"{'Cold-Start HR':>14} {'Reachable HR':>14} "
              f"{'NDCG@10':>10} {'Coverage':>10} {'Diversity':>10}")
    print(header)
    print("-" * 100)

    for r in all_results:
        row = (f"{r['model']:<20} "
               f"{r['overall_hr']:>13.2%} "
               f"{r['returning_hr']:>13.2%} "
               f"{r['cold_start_hr']:>13.2%} "
               f"{r['reachable_hr']:>13.2%} "
               f"{r['overall_ndcg']:>9.4f} "
               f"{r['coverage']:>9.2%} "
               f"{r['diversity']:>9.4f}")
        print(row)

    # Add our hand-built engine results for comparison
    handbuilt_path = os.path.join(OUTPUT_DIR, "recommendation_eval.csv")
    if os.path.exists(handbuilt_path):
        hb = pd.read_csv(handbuilt_path)
        if len(hb) > 0:
            h = hb.iloc[0]
            print("-" * 100)
            row = (f"{'Hand-Built (ours)':<20} "
                   f"{h.get('hit_rate', 0):>13.2%} "
                   f"{h.get('returning_hit_rate', 0):>13.2%} "
                   f"{h.get('cold_start_hit_rate', 0):>13.2%} "
                   f"{h.get('reachable_hit_rate', 0):>13.2%} "
                   f"{h.get('ndcg', 0):>9.4f} "
                   f"{h.get('coverage', 0):>9.2%} "
                   f"{h.get('avg_diversity', 0):>9.4f}")
            print(row)
    print("=" * 100)


def run():
    t_start = time.time()
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Step 1: Load and split data
    (ratings_df, test_gt, train_user_set, train_movie_set,
     genre_matrix, df_train) = load_and_split()

    # Step 2: Build LensKit dataset
    train_ds = build_lenskit_dataset(ratings_df)

    # Step 3: Define models
    models = define_models()

    # Step 4: Get test user list
    test_users = list(test_gt.keys())
    print(f"[lk] Test users to evaluate: {len(test_users):,}", flush=True)

    # Step 5: Train, recommend, evaluate each model
    all_results = []
    timings = []

    for model_name, scorer in models.items():
        print(f"\n{'=' * 60}", flush=True)
        print(f"[lk] MODEL: {model_name}", flush=True)
        print(f"{'=' * 60}", flush=True)

        try:
            recs, train_time, rec_time = train_and_recommend(
                model_name, scorer, train_ds, test_users, TOP_N
            )

            results = evaluate_model(
                model_name, recs, test_gt, train_user_set, train_movie_set,
                genre_matrix, TOP_N
            )
            results["train_time"] = train_time
            results["rec_time"] = rec_time

            all_results.append(results)
            timings.append({
                "model": model_name,
                "train_s": train_time,
                "recommend_s": rec_time,
            })

            print(f"[lk]   HR@10={results['overall_hr']:.4f}, "
                  f"NDCG={results['overall_ndcg']:.4f}, "
                  f"Coverage={results['coverage']:.4f}", flush=True)

        except Exception as e:
            print(f"[lk] ERROR with {model_name}: {e}", flush=True)
            import traceback
            traceback.print_exc()

    # Step 6: Print comparison table
    print_results(all_results)

    # Step 7: Save results
    results_df = pd.DataFrame(all_results)
    results_df.to_csv(os.path.join(OUTPUT_DIR, "lenskit_eval_comparison.csv"), index=False)
    print(f"\n[lk] Saved: outputs/lenskit_eval_comparison.csv", flush=True)

    elapsed = time.time() - t_start
    print(f"[lk] COMPLETE in {elapsed:.1f}s", flush=True)

    return all_results


if __name__ == "__main__":
    run()
