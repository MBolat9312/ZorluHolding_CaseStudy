"""
Catalog Reduction Analysis
===========================
Can we reduce the candidate pool to improve hit rates?
Analyzes how viewing concentrates across the catalog.
"""

import os
import pandas as pd
import numpy as np
from collections import Counter

OUTPUT_DIR = "outputs"
WATCH_THRESHOLD = 60
TRAIN_CUTOFF = "2019-04-01"


def main():
    print("=" * 70)
    print("CATALOG REDUCTION ANALYSIS")
    print("=" * 70)

    df = pd.read_csv(os.path.join(OUTPUT_DIR, "cleaned_data.csv"),
                     usecols=["datetime", "duration", "title", "genres",
                              "movie_id", "user_id"])
    df["datetime"] = pd.to_datetime(df["datetime"])

    cutoff = pd.Timestamp(TRAIN_CUTOFF)
    df_train = df[df["datetime"] < cutoff]
    df_test = df[df["datetime"] >= cutoff]

    watched_train = df_train[df_train["duration"] >= WATCH_THRESHOLD]
    watched_test = df_test[df_test["duration"] >= WATCH_THRESHOLD]

    train_users = set(df_train["user_id"].unique())

    # Test ground truth (new watches only)
    test_keys = watched_test[["user_id", "movie_id"]].drop_duplicates()
    train_keys = watched_train[["user_id", "movie_id"]].drop_duplicates()
    test_only = test_keys.merge(train_keys, on=["user_id", "movie_id"],
                                how="left", indicator=True)
    test_only = test_only[test_only["_merge"] == "left_only"][["user_id", "movie_id"]]

    all_movies = df["movie_id"].nunique()
    train_movies = df_train["movie_id"].nunique()
    test_movies = df_test["movie_id"].nunique()

    gt_movies = test_only["movie_id"].unique()
    gt_users = test_only["user_id"].unique()

    print(f"\nCatalog: {all_movies:,} total movies")
    print(f"Train period movies: {train_movies:,}")
    print(f"Test period movies: {test_movies:,}")
    print(f"GT movies (actually watched in test, new): {len(gt_movies):,}")
    print(f"GT users: {len(gt_users):,}")

    # ====================================================================
    # PART 1: Movie popularity concentration in test period
    # ====================================================================
    print("\n" + "=" * 70)
    print("PART 1: How Concentrated Is Test-Period Viewing?")
    print("=" * 70)

    test_movie_counts = watched_test.groupby("movie_id")["user_id"].count().sort_values(ascending=False)
    total_test_watches = test_movie_counts.sum()

    gt_movie_counts = test_only.groupby("movie_id")["user_id"].count().sort_values(ascending=False)
    total_gt = len(test_only)

    for threshold in [50, 100, 200, 300, 500, 750, 1000, 1500, 2000, 2500]:
        top_n_movies = set(test_movie_counts.head(threshold).index)
        watches_covered = test_movie_counts.head(threshold).sum()
        pct_watches = watches_covered / total_test_watches

        gt_hits = test_only[test_only["movie_id"].isin(top_n_movies)]
        gt_users_hit = gt_hits["user_id"].nunique()
        gt_coverage = gt_users_hit / len(gt_users)

        users_with_any_hit = gt_hits.groupby("user_id").size()
        hr_ceiling = gt_users_hit / len(gt_users)

        print(f"Top-{threshold:>5} movies: covers {pct_watches:>6.1%} of test watches, "
              f"GT user coverage: {gt_coverage:>6.1%} ({gt_users_hit:,}/{len(gt_users):,}), "
              f"HR@10 ceiling: ~{hr_ceiling*100:.1f}%")

    # ====================================================================
    # PART 2: What if we only consider movies watched in training?
    # ====================================================================
    print("\n" + "=" * 70)
    print("PART 2: Train-Period Movies vs. New Movies in GT")
    print("=" * 70)

    train_movie_set = set(df_train["movie_id"].unique())
    gt_in_train = test_only[test_only["movie_id"].isin(train_movie_set)]
    gt_not_in_train = test_only[~test_only["movie_id"].isin(train_movie_set)]

    print(f"GT interactions from train-period movies: {len(gt_in_train):,} ({len(gt_in_train)/total_gt:.1%})")
    print(f"GT interactions from new movies: {len(gt_not_in_train):,} ({len(gt_not_in_train)/total_gt:.1%})")
    print(f"GT unique train movies: {gt_in_train['movie_id'].nunique():,}")
    print(f"GT unique new movies: {gt_not_in_train['movie_id'].nunique():,}")

    users_with_train_hit = gt_in_train["user_id"].nunique()
    users_only_new = set(gt_not_in_train["user_id"].unique()) - set(gt_in_train["user_id"].unique())
    print(f"\nUsers reachable via train movies: {users_with_train_hit:,} ({users_with_train_hit/len(gt_users):.1%})")
    print(f"Users ONLY watching new movies: {len(users_only_new):,} ({len(users_only_new)/len(gt_users):.1%})")

    # ====================================================================
    # PART 3: Popularity-based pool reduction with HR simulation
    # ====================================================================
    print("\n" + "=" * 70)
    print("PART 3: Simulated HR@10 with Reduced Candidate Pools")
    print("=" * 70)

    # Build popularity ranking from training data
    train_pop = watched_train.groupby("movie_id").agg(
        watches=("user_id", "count"),
        title=("title", "first")
    ).sort_values("watches", ascending=False)

    # Also include test-period watches for movies that exist in training
    # (simulating velocity signal)
    recent_window = df_train[df_train["datetime"] >= (cutoff - pd.Timedelta(days=30))]
    recent_watched = recent_window[recent_window["duration"] >= WATCH_THRESHOLD]
    recent_pop = recent_watched.groupby("movie_id")["user_id"].count().sort_values(ascending=False)

    print("\nIf we restrict candidate pool to top-N by training popularity:")
    print(f"{'Pool Size':>10} {'GT Movies Found':>16} {'GT Users Coverable':>20} "
          f"{'Theoretical HR@10':>18} {'Pool/Catalog':>13}")
    print("-" * 80)

    test_gt = {}
    for uid, mid in zip(test_only["user_id"], test_only["movie_id"]):
        test_gt.setdefault(uid, set()).add(mid)

    for pool_size in [100, 200, 300, 500, 750, 1000, 1500, 2000, 3000, 5000, 8418]:
        pool = set(train_pop.head(pool_size).index)
        
        gt_in_pool = 0
        users_coverable = 0
        for uid, gt_set in test_gt.items():
            overlap = gt_set & pool
            if overlap:
                users_coverable += 1
                gt_in_pool += len(overlap)

        pct_catalog = pool_size / all_movies
        hr_ceiling = users_coverable / len(test_gt)

        print(f"{pool_size:>10,} {gt_in_pool:>16,} {users_coverable:>20,} "
              f"{hr_ceiling:>17.1%} {pct_catalog:>12.1%}")

    # ====================================================================
    # PART 4: Recency-based pool (last 30 days of training + recent velocity)
    # ====================================================================
    print("\n" + "=" * 70)
    print("PART 4: Recency-Based Pool (Last 30/60/90 Days of Training)")
    print("=" * 70)

    for window_days in [30, 60, 90, 180]:
        window_start = cutoff - pd.Timedelta(days=window_days)
        recent = df_train[(df_train["datetime"] >= window_start) & 
                          (df_train["duration"] >= WATCH_THRESHOLD)]
        
        recent_movies = set(recent["movie_id"].unique())
        
        users_coverable = 0
        for uid, gt_set in test_gt.items():
            if gt_set & recent_movies:
                users_coverable += 1
        
        hr_ceiling = users_coverable / len(test_gt)
        print(f"Last {window_days:>3}d: {len(recent_movies):,} movies, "
              f"GT user coverage: {hr_ceiling:.1%} ({users_coverable:,}/{len(test_gt):,})")

    # ====================================================================
    # PART 5: Hybrid pool -- top popularity + recent + new releases
    # ====================================================================
    print("\n" + "=" * 70)
    print("PART 5: Hybrid Pool Strategies")
    print("=" * 70)

    # Get movies that are new in test period (for NR injection)
    new_in_test = set(df_test["movie_id"].unique()) - set(df_train["movie_id"].unique())
    
    # Recent 90 days
    recent_90 = df_train[(df_train["datetime"] >= (cutoff - pd.Timedelta(days=90))) & 
                          (df_train["duration"] >= WATCH_THRESHOLD)]
    recent_90_movies = set(recent_90["movie_id"].unique())

    strategies = {
        "Top-500 popularity only": set(train_pop.head(500).index),
        "Top-500 + recent 90d": set(train_pop.head(500).index) | recent_90_movies,
        "Top-500 + recent 90d + NR": set(train_pop.head(500).index) | recent_90_movies | new_in_test,
        "Top-1000 popularity only": set(train_pop.head(1000).index),
        "Top-1000 + recent 90d": set(train_pop.head(1000).index) | recent_90_movies,
        "Top-1000 + recent 90d + NR": set(train_pop.head(1000).index) | recent_90_movies | new_in_test,
        "Recent 90d only": recent_90_movies,
        "Recent 90d + NR": recent_90_movies | new_in_test,
        "Full catalog (current)": set(train_pop.index) | new_in_test,
    }

    print(f"\n{'Strategy':<35} {'Pool Size':>10} {'GT Coverage':>12} "
          f"{'HR Ceiling':>11} {'Reduction':>10}")
    print("-" * 82)

    for name, pool in strategies.items():
        users_coverable = sum(1 for uid, gt_set in test_gt.items() if gt_set & pool)
        hr_ceiling = users_coverable / len(test_gt)
        reduction = 1 - len(pool) / all_movies

        print(f"{name:<35} {len(pool):>10,} {users_coverable:>10,} "
              f"{hr_ceiling:>11.1%} {reduction:>9.1%}")

    # ====================================================================
    # PART 6: The long-tail problem -- how many movies matter?
    # ====================================================================
    print("\n" + "=" * 70)
    print("PART 6: Long-Tail Analysis")
    print("=" * 70)

    gt_movie_watch_counts = test_only.groupby("movie_id")["user_id"].count().sort_values(ascending=False)
    
    print(f"\nGT movies total: {len(gt_movie_watch_counts):,}")
    print(f"GT movies watched by 1 user only: {(gt_movie_watch_counts == 1).sum():,} "
          f"({(gt_movie_watch_counts == 1).mean():.1%})")
    print(f"GT movies watched by 2+ users: {(gt_movie_watch_counts >= 2).sum():,}")
    print(f"GT movies watched by 5+ users: {(gt_movie_watch_counts >= 5).sum():,}")
    print(f"GT movies watched by 10+ users: {(gt_movie_watch_counts >= 10).sum():,}")
    print(f"GT movies watched by 50+ users: {(gt_movie_watch_counts >= 50).sum():,}")

    cumulative = gt_movie_watch_counts.cumsum() / gt_movie_watch_counts.sum()
    for pct in [0.5, 0.7, 0.8, 0.9, 0.95]:
        n_movies = (cumulative <= pct).sum() + 1
        print(f"  {pct:.0%} of GT watches covered by top {n_movies:,} movies")

    print("\nTop-20 GT movies (what users actually watched in test):")
    gt_with_titles = gt_movie_watch_counts.reset_index()
    gt_with_titles.columns = ["movie_id", "gt_watches"]
    title_map = dict(zip(df["movie_id"], df["title"]))
    gt_with_titles["title"] = gt_with_titles["movie_id"].map(title_map)
    gt_with_titles["in_train"] = gt_with_titles["movie_id"].isin(train_movie_set)
    
    for _, row in gt_with_titles.head(20).iterrows():
        flag = "TRAIN" if row["in_train"] else "NEW"
        print(f"  {row['title']:<50} {row['gt_watches']:>5} watches [{flag}]")

    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
