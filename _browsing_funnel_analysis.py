"""
Browsing Funnel Analysis: What do bounces reveal about user preferences?
=========================================================================
Investigates within-session browsing patterns -- when users bounce on
movies A, B, C before watching movie D, what does the bounce sequence
tell us about their taste?

Key questions:
1. How many bounces occur before a "watch" event in the same session?
2. Do bounce genres differ systematically from watch genres?
3. Can a "rejection-aware" genre vector improve recommendation?
4. Does bounce count correlate with niche taste?
"""
import os, sys, time
sys.stdout.reconfigure(line_buffering=True)

import pandas as pd
import numpy as np
from collections import Counter, defaultdict

OUTPUT_DIR = "outputs"
WATCH_THRESHOLD = 60        # seconds
TRAIN_CUTOFF = "2019-04-01"
SESSION_GAP_HOURS = 2       # max gap between events to be in same session

ALL_GENRES = [
    "Drama", "Comedy", "Action", "Thriller", "Adventure",
    "Romance", "Sci-Fi", "Crime", "Fantasy", "Mystery",
    "Documentary", "Family", "Horror", "Biography", "Animation",
    "History", "Music", "War", "Musical", "Sport", "Western",
]

def run():
    t0 = time.time()
    print("=" * 70)
    print("BROWSING FUNNEL ANALYSIS")
    print("=" * 70)

    # --- Load data ---
    print("\n[funnel] Loading data...", flush=True)
    df = pd.read_csv(
        os.path.join(OUTPUT_DIR, "cleaned_data.csv"),
        usecols=["datetime", "duration", "title", "genres", "movie_id",
                 "user_id", "release_year", "watched"],
    )
    df["datetime"] = pd.to_datetime(df["datetime"])

    cutoff = pd.Timestamp(TRAIN_CUTOFF)
    df_train = df[df["datetime"] < cutoff].copy()
    print(f"[funnel] Train data: {len(df_train):,} events, "
          f"{df_train['user_id'].nunique():,} users", flush=True)

    # =====================================================================
    # PART 1: Sessionize the data
    # =====================================================================
    print("\n[funnel] === PART 1: Sessionization ===", flush=True)

    df_train = df_train.sort_values(["user_id", "datetime"])
    df_train["time_gap"] = df_train.groupby("user_id")["datetime"].diff()
    df_train["new_session"] = (
        df_train["time_gap"].isna() |
        (df_train["time_gap"] > pd.Timedelta(hours=SESSION_GAP_HOURS))
    ).astype(int)
    df_train["session_id"] = df_train.groupby("user_id")["new_session"].cumsum()
    df_train["global_session"] = (
        df_train["user_id"].astype(str) + "_" + df_train["session_id"].astype(str)
    )

    df_train["is_watch"] = df_train["duration"] >= WATCH_THRESHOLD
    df_train["is_bounce"] = df_train["duration"] < WATCH_THRESHOLD

    n_sessions = df_train["global_session"].nunique()
    n_users_with_sessions = df_train["user_id"].nunique()
    print(f"[funnel] Sessions: {n_sessions:,} (gap threshold: {SESSION_GAP_HOURS}h)")
    print(f"[funnel] Users with sessions: {n_users_with_sessions:,}")

    # Per-session stats
    session_stats = df_train.groupby("global_session").agg(
        n_events=("movie_id", "count"),
        n_bounces=("is_bounce", "sum"),
        n_watches=("is_watch", "sum"),
        n_unique_movies=("movie_id", "nunique"),
        user_id=("user_id", "first"),
    )
    session_stats["has_watch"] = session_stats["n_watches"] > 0
    session_stats["has_bounce"] = session_stats["n_bounces"] > 0
    session_stats["bounce_then_watch"] = (
        session_stats["has_bounce"] & session_stats["has_watch"]
    )

    print(f"\n  Sessions with at least 1 watch:  {session_stats['has_watch'].sum():,} "
          f"({session_stats['has_watch'].mean()*100:.1f}%)")
    print(f"  Sessions with at least 1 bounce: {session_stats['has_bounce'].sum():,} "
          f"({session_stats['has_bounce'].mean()*100:.1f}%)")
    print(f"  Sessions with bounce THEN watch: {session_stats['bounce_then_watch'].sum():,} "
          f"({session_stats['bounce_then_watch'].mean()*100:.1f}%)")
    print(f"  Avg events per session:          {session_stats['n_events'].mean():.1f}")
    print(f"  Avg bounces per session:         {session_stats['n_bounces'].mean():.1f}")

    # =====================================================================
    # PART 2: Bounce-before-watch sequences
    # =====================================================================
    print("\n[funnel] === PART 2: Bounce-Before-Watch Sequences ===", flush=True)

    bounce_watch_sessions = session_stats[session_stats["bounce_then_watch"]].index
    df_bw = df_train[df_train["global_session"].isin(bounce_watch_sessions)].copy()

    sequences = []
    for sid, grp in df_bw.groupby("global_session"):
        grp = grp.sort_values("datetime")
        events = list(zip(grp["movie_id"], grp["genres"], grp["is_watch"], grp["duration"]))

        pre_watch_bounces = []
        first_watch = None
        for mid, genres, is_w, dur in events:
            if not is_w:
                pre_watch_bounces.append((mid, genres))
            else:
                first_watch = (mid, genres)
                break

        if first_watch and pre_watch_bounces:
            sequences.append({
                "session_id": sid,
                "user_id": grp["user_id"].iloc[0],
                "n_bounces_before_watch": len(pre_watch_bounces),
                "bounce_movies": [b[0] for b in pre_watch_bounces],
                "bounce_genres_raw": [str(b[1]) for b in pre_watch_bounces],
                "watch_movie": first_watch[0],
                "watch_genres_raw": str(first_watch[1]),
            })

    df_seq = pd.DataFrame(sequences)
    print(f"[funnel] Sequences with bounces before first watch: {len(df_seq):,}")

    # Distribution of bounce count before watch
    bounce_dist = df_seq["n_bounces_before_watch"].value_counts().sort_index()
    print(f"\n  Bounces before first watch:")
    for n, cnt in bounce_dist.head(10).items():
        pct = cnt / len(df_seq) * 100
        print(f"    {n} bounce(s): {cnt:,} ({pct:.1f}%)")
    if len(bounce_dist) > 10:
        rest = bounce_dist.iloc[10:].sum()
        print(f"    10+ bounces:  {rest:,} ({rest/len(df_seq)*100:.1f}%)")

    # =====================================================================
    # PART 3: Genre analysis -- bounced vs watched
    # =====================================================================
    print("\n[funnel] === PART 3: Genre Comparison (Bounced vs Watched) ===", flush=True)

    bounce_genre_counts = Counter()
    watch_genre_counts = Counter()
    genre_match_count = 0
    genre_partial_match = 0
    genre_no_match = 0

    for _, row in df_seq.iterrows():
        w_genres = set(g for g in str(row["watch_genres_raw"]).split(", ") if g in ALL_GENRES)
        watch_genre_counts.update(w_genres)

        all_bounce_genres = set()
        for bg_raw in row["bounce_genres_raw"]:
            b_genres = set(g for g in str(bg_raw).split(", ") if g in ALL_GENRES)
            bounce_genre_counts.update(b_genres)
            all_bounce_genres.update(b_genres)

        overlap = w_genres & all_bounce_genres
        if overlap == w_genres and len(w_genres) > 0:
            genre_match_count += 1
        elif len(overlap) > 0:
            genre_partial_match += 1
        else:
            genre_no_match += 1

    total = genre_match_count + genre_partial_match + genre_no_match
    print(f"\n  Genre overlap between bounced and watched movies:")
    print(f"    Full match (all watch genres in bounces):  {genre_match_count:,} ({genre_match_count/total*100:.1f}%)")
    print(f"    Partial match (some genre overlap):        {genre_partial_match:,} ({genre_partial_match/total*100:.1f}%)")
    print(f"    No match (completely different genres):    {genre_no_match:,} ({genre_no_match/total*100:.1f}%)")

    # Genre over/under-representation in bounces vs watches
    all_bounce = sum(bounce_genre_counts.values())
    all_watch = sum(watch_genre_counts.values())

    print(f"\n  Genre distribution: Bounced vs Watched")
    print(f"  {'Genre':<15} {'Bounce %':>10} {'Watch %':>10} {'Ratio':>8}  Interpretation")
    print(f"  {'-'*65}")

    genre_ratios = {}
    for g in ALL_GENRES:
        b_pct = bounce_genre_counts[g] / all_bounce * 100 if all_bounce > 0 else 0
        w_pct = watch_genre_counts[g] / all_watch * 100 if all_watch > 0 else 0
        ratio = b_pct / w_pct if w_pct > 0 else 0
        genre_ratios[g] = ratio
        label = ""
        if ratio > 1.3:
            label = "REJECTED (bounced more than watched)"
        elif ratio < 0.7:
            label = "SOUGHT (watched more than bounced)"
        else:
            label = "neutral"
        print(f"  {g:<15} {b_pct:>9.1f}% {w_pct:>9.1f}% {ratio:>7.2f}x  {label}")

    # =====================================================================
    # PART 4: Per-user rejection profiles
    # =====================================================================
    print("\n[funnel] === PART 4: Per-User Rejection Profiles ===", flush=True)

    user_bounce_genres = defaultdict(Counter)
    user_watch_genres = defaultdict(Counter)

    for _, row in df_seq.iterrows():
        uid = row["user_id"]
        w_genres = [g for g in str(row["watch_genres_raw"]).split(", ") if g in ALL_GENRES]
        user_watch_genres[uid].update(w_genres)

        for bg_raw in row["bounce_genres_raw"]:
            b_genres = [g for g in str(bg_raw).split(", ") if g in ALL_GENRES]
            user_bounce_genres[uid].update(b_genres)

    users_with_both = set(user_bounce_genres.keys()) & set(user_watch_genres.keys())
    print(f"  Users with both bounce and watch genre data: {len(users_with_both):,}")

    rejection_vectors = {}
    for uid in users_with_both:
        b_total = sum(user_bounce_genres[uid].values())
        w_total = sum(user_watch_genres[uid].values())
        if b_total < 3 or w_total < 1:
            continue

        vec = np.zeros(len(ALL_GENRES))
        for i, g in enumerate(ALL_GENRES):
            b_share = user_bounce_genres[uid][g] / b_total
            w_share = user_watch_genres[uid][g] / w_total
            # Positive = genre sought (watched > bounced)
            # Negative = genre rejected (bounced > watched)
            vec[i] = w_share - b_share
        rejection_vectors[uid] = vec

    print(f"  Users with rejection vectors (>=3 bounces): {len(rejection_vectors):,}")

    # Aggregate rejection pattern
    if rejection_vectors:
        avg_rejection = np.mean(list(rejection_vectors.values()), axis=0)
        print(f"\n  Average rejection signal (watch_share - bounce_share):")
        sorted_idx = np.argsort(avg_rejection)
        print(f"  {'Genre':<15} {'Signal':>8}  Interpretation")
        print(f"  {'-'*45}")
        for i in sorted_idx:
            g = ALL_GENRES[i]
            v = avg_rejection[i]
            label = "most rejected" if v < -0.01 else ("most sought" if v > 0.01 else "neutral")
            print(f"  {g:<15} {v:>+7.3f}   {label}")

    # =====================================================================
    # PART 5: Bounce count vs taste nicheness
    # =====================================================================
    print("\n[funnel] === PART 5: Bounce Count vs Taste Nicheness ===", flush=True)

    user_avg_bounces = df_seq.groupby("user_id")["n_bounces_before_watch"].mean()

    # Nicheness = entropy of their watch genres (lower = more focused/niche)
    user_genre_entropy = {}
    for uid, counts in user_watch_genres.items():
        total = sum(counts.values())
        if total < 2:
            continue
        probs = np.array([counts[g] / total for g in ALL_GENRES])
        probs = probs[probs > 0]
        entropy = -np.sum(probs * np.log2(probs))
        user_genre_entropy[uid] = entropy

    common_users = set(user_avg_bounces.index) & set(user_genre_entropy.keys())
    if len(common_users) > 100:
        bounces_arr = np.array([user_avg_bounces[u] for u in common_users])
        entropy_arr = np.array([user_genre_entropy[u] for u in common_users])

        corr = np.corrcoef(bounces_arr, entropy_arr)[0, 1]
        print(f"  Users with both signals: {len(common_users):,}")
        print(f"  Correlation (avg bounces vs genre entropy): r = {corr:.3f}")

        # Bin by bounce count
        bins = [0, 1, 2, 3, 5, 100]
        labels = ["0-1", "2", "3", "4-5", "6+"]
        bounce_bins = pd.cut(bounces_arr, bins=bins, labels=labels, right=True)
        print(f"\n  {'Avg Bounces':<12} {'Count':>8} {'Avg Entropy':>12} {'Interpretation'}")
        print(f"  {'-'*55}")
        for lab in labels:
            mask = bounce_bins == lab
            if mask.sum() > 0:
                avg_e = entropy_arr[mask].mean()
                interp = "focused taste" if avg_e < 2.0 else "diverse taste"
                print(f"  {lab:<12} {mask.sum():>8,} {avg_e:>11.2f}   {interp}")

    # =====================================================================
    # PART 6: Do bounced movies predict what users eventually watch?
    # =====================================================================
    print("\n[funnel] === PART 6: Predictive Power of Bounces ===", flush=True)

    # For users in test period: do their training-period bounce genres
    # predict their test-period watch genres better than their
    # training-period watch genres?
    df_test = df[df["datetime"] >= cutoff].copy()
    test_watches = df_test[df_test["duration"] >= WATCH_THRESHOLD]

    test_user_genres = defaultdict(Counter)
    for _, row in test_watches.iterrows():
        uid = row["user_id"]
        genres = [g for g in str(row["genres"]).split(", ") if g in ALL_GENRES]
        test_user_genres[uid].update(genres)

    # Compare: for users with train bounce data and test watch data
    eval_users = set(user_bounce_genres.keys()) & set(test_user_genres.keys())
    eval_users_watch = set(user_watch_genres.keys()) & set(test_user_genres.keys())

    print(f"  Users with train bounces AND test watches: {len(eval_users):,}")
    print(f"  Users with train watches AND test watches: {len(eval_users_watch):,}")

    if eval_users:
        # Cosine similarity between train bounce profile and test watch profile
        def _genre_vec(counter):
            vec = np.array([counter.get(g, 0) for g in ALL_GENRES], dtype=float)
            total = vec.sum()
            return vec / total if total > 0 else vec

        bounce_sims = []
        watch_sims = []
        combined_sims = []

        common_eval = eval_users & eval_users_watch
        for uid in common_eval:
            test_vec = _genre_vec(test_user_genres[uid])
            bounce_vec = _genre_vec(user_bounce_genres[uid])
            watch_vec = _genre_vec(user_watch_genres[uid])

            # Combined: watch signal + inverted bounce signal
            combined_vec = watch_vec - 0.3 * bounce_vec
            combined_vec = np.clip(combined_vec, 0, None)
            c_sum = combined_vec.sum()
            if c_sum > 0:
                combined_vec = combined_vec / c_sum

            def _cos_sim(a, b):
                dot = np.dot(a, b)
                na = np.linalg.norm(a)
                nb = np.linalg.norm(b)
                return dot / (na * nb) if na > 0 and nb > 0 else 0

            bounce_sims.append(_cos_sim(bounce_vec, test_vec))
            watch_sims.append(_cos_sim(watch_vec, test_vec))
            combined_sims.append(_cos_sim(combined_vec, test_vec))

        print(f"\n  Genre vector similarity to test-period watches ({len(common_eval):,} users):")
        print(f"    From train WATCH profile:    {np.mean(watch_sims):.4f} avg cosine sim")
        print(f"    From train BOUNCE profile:   {np.mean(bounce_sims):.4f} avg cosine sim")
        print(f"    Combined (watch - 0.3*bounce): {np.mean(combined_sims):.4f} avg cosine sim")

        improvement = (np.mean(combined_sims) - np.mean(watch_sims)) / np.mean(watch_sims) * 100
        print(f"    Improvement from adding bounce signal: {improvement:+.2f}%")

    # =====================================================================
    # PART 7: Summary
    # =====================================================================
    print(f"\n{'='*70}")
    print("SUMMARY")
    print(f"{'='*70}")
    print(f"  Total bounce-then-watch sequences: {len(df_seq):,}")
    print(f"  Genre overlap (full+partial):      {(genre_match_count+genre_partial_match)/total*100:.1f}%")
    print(f"  Users with rejection vectors:      {len(rejection_vectors):,}")
    if eval_users:
        print(f"  Watch profile -> test similarity:  {np.mean(watch_sims):.4f}")
        print(f"  Bounce profile -> test similarity: {np.mean(bounce_sims):.4f}")
        print(f"  Combined profile improvement:      {improvement:+.2f}%")

    elapsed = time.time() - t0
    print(f"\n[funnel] COMPLETE in {elapsed:.1f}s")


if __name__ == "__main__":
    run()
