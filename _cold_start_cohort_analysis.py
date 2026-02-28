"""
Cold-Start Cohort Analysis
===========================
Examines whether cold-start users follow predictable patterns
when grouped into quarterly (3-month) cohorts across the full dataset.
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
    print("COLD-START COHORT ANALYSIS")
    print("=" * 70)

    df = pd.read_csv(os.path.join(OUTPUT_DIR, "cleaned_data.csv"),
                     usecols=["datetime", "duration", "title", "genres",
                              "movie_id", "user_id", "release_year"])
    df["datetime"] = pd.to_datetime(df["datetime"])
    print(f"Loaded {len(df):,} rows, {df['user_id'].nunique():,} users")
    print(f"Date range: {df['datetime'].min().date()} to {df['datetime'].max().date()}")

    cutoff = pd.Timestamp(TRAIN_CUTOFF)

    train_users = set(df[df["datetime"] < cutoff]["user_id"].unique())
    all_users = set(df["user_id"].unique())
    test_users = all_users - train_users

    print(f"\nTrain users: {len(train_users):,}")
    print(f"Cold-start users (never seen before cutoff): {len(test_users):,}")

    # ---- Assign every user to a quarterly cohort based on first activity ----
    first_activity = df.groupby("user_id")["datetime"].min().reset_index()
    first_activity.columns = ["user_id", "first_dt"]
    first_activity["quarter"] = first_activity["first_dt"].dt.to_period("Q")

    df = df.merge(first_activity[["user_id", "quarter"]], on="user_id", how="left")

    watched = df[df["duration"] >= WATCH_THRESHOLD].copy()

    # ====================================================================
    # PART 1: Full-dataset quarterly cohort analysis (all users)
    # ====================================================================
    print("\n" + "=" * 70)
    print("PART 1: ALL USERS -- Quarterly Cohort Behavior")
    print("=" * 70)

    cohort_stats = []
    for q, grp in first_activity.groupby("quarter"):
        uids = set(grp["user_id"])
        cohort_watched = watched[watched["user_id"].isin(uids)]

        n_users = len(uids)
        if n_users == 0:
            continue

        movies_per_user = cohort_watched.groupby("user_id")["movie_id"].nunique()
        total_watches = len(cohort_watched)
        unique_movies = cohort_watched["movie_id"].nunique()

        genre_counts = Counter()
        for g_str in cohort_watched["genres"].dropna():
            for g in str(g_str).split(", "):
                genre_counts[g] += 1
        top3_genres = genre_counts.most_common(3)

        top_movies = cohort_watched.groupby("movie_id").agg(
            watches=("user_id", "count"),
            title=("title", "first")
        ).sort_values("watches", ascending=False).head(5)

        cohort_stats.append({
            "quarter": str(q),
            "n_users": n_users,
            "median_movies": movies_per_user.median() if len(movies_per_user) > 0 else 0,
            "mean_movies": movies_per_user.mean() if len(movies_per_user) > 0 else 0,
            "unique_movies": unique_movies,
            "total_watches": total_watches,
            "top3_genres": ", ".join(f"{g}({c})" for g, c in top3_genres),
            "top_movie": top_movies.iloc[0]["title"] if len(top_movies) > 0 else "N/A",
            "top_movie_watches": int(top_movies.iloc[0]["watches"]) if len(top_movies) > 0 else 0,
        })

    print(f"\n{'Quarter':<10} {'Users':>8} {'Med Movies':>11} {'Mean Movies':>12} "
          f"{'Uniq Movies':>12} {'Top 3 Genres':<50}")
    print("-" * 110)
    for s in cohort_stats:
        print(f"{s['quarter']:<10} {s['n_users']:>8,} {s['median_movies']:>11.1f} "
              f"{s['mean_movies']:>12.1f} {s['unique_movies']:>12,} "
              f"{s['top3_genres']:<50}")

    # ====================================================================
    # PART 2: Genre distribution stability across cohorts
    # ====================================================================
    print("\n" + "=" * 70)
    print("PART 2: Genre Distribution Stability Across Cohorts")
    print("=" * 70)

    ALL_GENRES = [
        "Drama", "Comedy", "Action", "Thriller", "Adventure",
        "Romance", "Sci-Fi", "Crime", "Fantasy", "Mystery",
        "Documentary", "Family", "Horror", "Biography", "Animation",
    ]

    cohort_genre_shares = {}
    for q, grp in first_activity.groupby("quarter"):
        uids = set(grp["user_id"])
        cohort_watched = watched[watched["user_id"].isin(uids)]
        genre_counts = Counter()
        for g_str in cohort_watched["genres"].dropna():
            for g in str(g_str).split(", "):
                if g in ALL_GENRES:
                    genre_counts[g] += 1
        total = sum(genre_counts.values()) or 1
        shares = {g: genre_counts.get(g, 0) / total for g in ALL_GENRES}
        cohort_genre_shares[str(q)] = shares

    quarters = sorted(cohort_genre_shares.keys())
    print(f"\n{'Genre':<15}", end="")
    for q in quarters:
        print(f" {q:>8}", end="")
    print(f" {'Std Dev':>8}  {'Stable?':>8}")
    print("-" * (15 + 9 * len(quarters) + 20))

    for g in ALL_GENRES:
        vals = [cohort_genre_shares[q][g] for q in quarters]
        std = np.std(vals)
        stable = "YES" if std < 0.02 else ("~" if std < 0.04 else "NO")
        print(f"{g:<15}", end="")
        for v in vals:
            print(f" {v:>7.1%}", end="")
        print(f" {std:>8.4f}  {stable:>8}")

    # ====================================================================
    # PART 3: Cold-start specific -- do CS users in each quarter
    # converge on the same movies?
    # ====================================================================
    print("\n" + "=" * 70)
    print("PART 3: Cold-Start Users -- Movie Concentration by Quarter")
    print("=" * 70)

    cs_first = first_activity[first_activity["user_id"].isin(test_users)].copy()
    cs_first["quarter"] = cs_first["first_dt"].dt.to_period("Q")

    cs_watched = watched[watched["user_id"].isin(test_users)]

    for q, grp in cs_first.groupby("quarter"):
        uids = set(grp["user_id"])
        cw = cs_watched[cs_watched["user_id"].isin(uids)]
        if len(cw) == 0:
            continue

        n_users = len(uids)
        n_watches = len(cw)
        n_unique = cw["movie_id"].nunique()

        top10 = cw.groupby("movie_id").agg(
            watches=("user_id", "count"),
            title=("title", "first")
        ).sort_values("watches", ascending=False).head(10)

        top10_watches = top10["watches"].sum()
        concentration = top10_watches / n_watches if n_watches > 0 else 0

        print(f"\n--- {q} ({n_users:,} CS users, {n_watches:,} watches, "
              f"{n_unique:,} unique movies) ---")
        print(f"Top-10 movie concentration: {concentration:.1%} of all watches")
        for _, row in top10.iterrows():
            print(f"  {row['title']:<50} {row['watches']:>5} watches "
                  f"({row['watches']/n_watches:.1%})")

    # ====================================================================
    # PART 4: Predictability -- overlap of top movies between cohorts
    # ====================================================================
    print("\n" + "=" * 70)
    print("PART 4: Cross-Cohort Predictability (Top-50 Movie Overlap)")
    print("=" * 70)

    cohort_top50 = {}
    for q, grp in first_activity.groupby("quarter"):
        uids = set(grp["user_id"])
        cw = watched[watched["user_id"].isin(uids)]
        if len(cw) == 0:
            continue
        top50 = set(cw.groupby("movie_id")["user_id"].count()
                     .sort_values(ascending=False).head(50).index)
        cohort_top50[str(q)] = top50

    quarters = sorted(cohort_top50.keys())
    print(f"\n{'':>10}", end="")
    for q in quarters:
        print(f" {q:>8}", end="")
    print()

    for q1 in quarters:
        print(f"{q1:>10}", end="")
        for q2 in quarters:
            overlap = len(cohort_top50[q1] & cohort_top50[q2])
            print(f" {overlap:>8}", end="")
        print()

    # Adjacent quarter overlap
    print("\nAdjacent quarter overlap (top-50):")
    for i in range(len(quarters) - 1):
        q1, q2 = quarters[i], quarters[i + 1]
        overlap = len(cohort_top50[q1] & cohort_top50[q2])
        pct = overlap / 50
        print(f"  {q1} -> {q2}: {overlap}/50 ({pct:.0%})")

    # ====================================================================
    # PART 5: Watch depth pattern -- do CS users watch similar amounts?
    # ====================================================================
    print("\n" + "=" * 70)
    print("PART 5: Watch Depth Distribution Per Cohort")
    print("=" * 70)

    for q, grp in cs_first.groupby("quarter"):
        uids = set(grp["user_id"])
        cw = cs_watched[cs_watched["user_id"].isin(uids)]
        if len(cw) == 0:
            continue

        movies_per_user = cw.groupby("user_id")["movie_id"].nunique()
        n = len(uids)
        watchers = len(movies_per_user)
        pct_1movie = (movies_per_user == 1).sum() / watchers if watchers > 0 else 0
        pct_2plus = (movies_per_user >= 2).sum() / watchers if watchers > 0 else 0
        pct_5plus = (movies_per_user >= 5).sum() / watchers if watchers > 0 else 0

        print(f"{q}: {n:,} users, {watchers:,} watchers, "
              f"median={movies_per_user.median():.0f}, mean={movies_per_user.mean():.1f}, "
              f"1-movie={pct_1movie:.1%}, 2+={pct_2plus:.1%}, 5+={pct_5plus:.1%}")

    # ====================================================================
    # PART 6: Timing patterns -- day of week and hour
    # ====================================================================
    print("\n" + "=" * 70)
    print("PART 6: Timing Patterns (Cold-Start Users)")
    print("=" * 70)

    cs_all = df[df["user_id"].isin(test_users)].copy()
    cs_all["dow"] = cs_all["datetime"].dt.dayofweek
    cs_all["hour"] = cs_all["datetime"].dt.hour

    for q, grp in cs_first.groupby("quarter"):
        uids = set(grp["user_id"])
        cq = cs_all[cs_all["user_id"].isin(uids)]
        if len(cq) == 0:
            continue

        weekend_pct = (cq["dow"] >= 5).mean()
        peak_hour = cq["hour"].mode().iloc[0] if len(cq) > 0 else "N/A"
        evening_pct = ((cq["hour"] >= 18) & (cq["hour"] <= 23)).mean()

        print(f"{q}: weekend={weekend_pct:.1%}, peak_hour={peak_hour}, "
              f"evening(18-23)={evening_pct:.1%}")

    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
