"""
Browsing Funnel Recency Analysis
=================================
When users bounce on movies before settling on one, is the movie they
finally watch older or newer than the ones they rejected?

Key questions:
1. Are bounced movies newer/older than the movie eventually watched?
2. Do users "settle" for older, familiar titles after rejecting newer ones?
3. Is there a recency gap between bounced and watched movies?
4. Does this pattern differ by user segment (heavy vs light users)?
"""
import os, sys, time
sys.stdout.reconfigure(line_buffering=True)

import pandas as pd
import numpy as np
from collections import defaultdict

OUTPUT_DIR = "outputs"
WATCH_THRESHOLD = 60
SESSION_GAP_HOURS = 2

def run():
    t0 = time.time()
    print("=" * 70)
    print("BROWSING FUNNEL: RECENCY ANALYSIS")
    print("=" * 70)

    print("\n[recency] Loading data...", flush=True)
    df = pd.read_csv(
        os.path.join(OUTPUT_DIR, "cleaned_data.csv"),
        usecols=["datetime", "duration", "title", "genres", "movie_id",
                 "user_id", "release_year", "watched"],
    )
    df["datetime"] = pd.to_datetime(df["datetime"])
    cutoff = pd.Timestamp("2019-04-01")
    df_train = df[df["datetime"] < cutoff].copy()

    # Build movie release year lookup
    movie_year = df.groupby("movie_id")["release_year"].first().to_dict()

    # Sessionize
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

    # Find bounce-then-watch sessions
    session_stats = df_train.groupby("global_session").agg(
        n_bounces=("is_bounce", "sum"),
        n_watches=("is_watch", "sum"),
    )
    session_stats["bounce_then_watch"] = (session_stats["n_bounces"] > 0) & (session_stats["n_watches"] > 0)
    bw_sessions = session_stats[session_stats["bounce_then_watch"]].index
    df_bw = df_train[df_train["global_session"].isin(bw_sessions)].copy()

    # Extract sequences
    sequences = []
    for sid, grp in df_bw.groupby("global_session"):
        grp = grp.sort_values("datetime")
        events = list(zip(grp["movie_id"], grp["release_year"], grp["is_watch"],
                          grp["duration"], grp["datetime"]))

        pre_watch_bounces = []
        first_watch = None
        for mid, ry, is_w, dur, dt in events:
            if not is_w:
                pre_watch_bounces.append((mid, ry, dur))
            else:
                first_watch = (mid, ry, dur, dt)
                break

        if first_watch and pre_watch_bounces:
            bounce_years = [b[1] for b in pre_watch_bounces if pd.notna(b[1]) and b[1] > 0]
            watch_year = first_watch[1]

            if bounce_years and pd.notna(watch_year) and watch_year > 0:
                event_year = first_watch[3].year
                sequences.append({
                    "session_id": sid,
                    "user_id": grp["user_id"].iloc[0],
                    "n_bounces": len(pre_watch_bounces),
                    "bounce_years": bounce_years,
                    "avg_bounce_year": np.mean(bounce_years),
                    "max_bounce_year": max(bounce_years),
                    "min_bounce_year": min(bounce_years),
                    "watch_year": watch_year,
                    "watch_movie": first_watch[0],
                    "event_year": event_year,
                    "watch_age": event_year - watch_year,
                    "avg_bounce_age": event_year - np.mean(bounce_years),
                })

    df_seq = pd.DataFrame(sequences)
    print(f"[recency] Sequences with valid release years: {len(df_seq):,}")

    # =====================================================================
    # PART 1: Overall recency comparison
    # =====================================================================
    print(f"\n{'='*70}")
    print("PART 1: Release Year -- Bounced vs Watched")
    print(f"{'='*70}")

    print(f"\n  Avg release year of BOUNCED movies: {df_seq['avg_bounce_year'].mean():.1f}")
    print(f"  Avg release year of WATCHED movie:  {df_seq['watch_year'].mean():.1f}")
    diff = df_seq['watch_year'].mean() - df_seq['avg_bounce_year'].mean()
    print(f"  Difference (watch - bounce):        {diff:+.2f} years")

    print(f"\n  Avg age of BOUNCED movies:  {df_seq['avg_bounce_age'].mean():.1f} years old")
    print(f"  Avg age of WATCHED movie:   {df_seq['watch_age'].mean():.1f} years old")
    age_diff = df_seq['watch_age'].mean() - df_seq['avg_bounce_age'].mean()
    print(f"  Difference (watch - bounce): {age_diff:+.2f} years")

    # Direction counts
    df_seq["settled_older"] = df_seq["watch_year"] < df_seq["avg_bounce_year"]
    df_seq["settled_newer"] = df_seq["watch_year"] > df_seq["avg_bounce_year"]
    df_seq["settled_same"] = np.abs(df_seq["watch_year"] - df_seq["avg_bounce_year"]) < 1

    n = len(df_seq)
    print(f"\n  Direction of settlement:")
    print(f"    Settled on OLDER title:   {df_seq['settled_older'].sum():>6,} ({df_seq['settled_older'].mean()*100:.1f}%)")
    print(f"    Settled on NEWER title:   {df_seq['settled_newer'].sum():>6,} ({df_seq['settled_newer'].mean()*100:.1f}%)")
    print(f"    Settled on SAME era (±1y):{df_seq['settled_same'].sum():>6,} ({df_seq['settled_same'].mean()*100:.1f}%)")

    # =====================================================================
    # PART 2: Recency distribution
    # =====================================================================
    print(f"\n{'='*70}")
    print("PART 2: Age Distribution of Bounced vs Watched")
    print(f"{'='*70}")

    age_bins = [0, 1, 2, 3, 5, 10, 20, 100]
    age_labels = ["<1y", "1-2y", "2-3y", "3-5y", "5-10y", "10-20y", "20y+"]

    watch_ages = pd.cut(df_seq["watch_age"], bins=age_bins, labels=age_labels, right=True)
    bounce_ages_flat = []
    for _, row in df_seq.iterrows():
        for by in row["bounce_years"]:
            bounce_ages_flat.append(row["event_year"] - by)
    bounce_ages = pd.cut(pd.Series(bounce_ages_flat), bins=age_bins, labels=age_labels, right=True)

    watch_dist = watch_ages.value_counts(normalize=True).reindex(age_labels)
    bounce_dist = bounce_ages.value_counts(normalize=True).reindex(age_labels)

    print(f"\n  {'Age Bucket':<10} {'Bounce %':>10} {'Watch %':>10} {'Ratio':>8}  Interpretation")
    print(f"  {'-'*60}")
    for lab in age_labels:
        b_pct = bounce_dist.get(lab, 0) * 100
        w_pct = watch_dist.get(lab, 0) * 100
        ratio = b_pct / w_pct if w_pct > 0 else 0
        label = ""
        if ratio > 1.15:
            label = "MORE bounced (rejected)"
        elif ratio < 0.85:
            label = "MORE watched (settled on)"
        else:
            label = "similar"
        print(f"  {lab:<10} {b_pct:>9.1f}% {w_pct:>9.1f}% {ratio:>7.2f}x  {label}")

    # =====================================================================
    # PART 3: New releases specifically
    # =====================================================================
    print(f"\n{'='*70}")
    print("PART 3: New Releases (<2y old) in Bounces vs Watches")
    print(f"{'='*70}")

    df_seq["bounce_has_new"] = df_seq.apply(
        lambda r: any((r["event_year"] - y) <= 2 for y in r["bounce_years"]), axis=1
    )
    df_seq["watch_is_new"] = df_seq["watch_age"] <= 2

    n = len(df_seq)
    print(f"\n  Sessions where bounce includes a new release: {df_seq['bounce_has_new'].sum():,} ({df_seq['bounce_has_new'].mean()*100:.1f}%)")
    print(f"  Sessions where user settles on a new release:  {df_seq['watch_is_new'].sum():,} ({df_seq['watch_is_new'].mean()*100:.1f}%)")

    # Cross-tabulation
    ct = pd.crosstab(
        df_seq["bounce_has_new"].map({True: "Bounced on new release", False: "No new release in bounces"}),
        df_seq["watch_is_new"].map({True: "Settled on new", False: "Settled on older"}),
    )
    ct_pct = ct.div(ct.sum(axis=1), axis=0) * 100
    print(f"\n  Cross-tabulation (row %):")
    print(f"  {'':40} {'Settled NEW':>14} {'Settled OLDER':>14}")
    print(f"  {'-'*70}")
    for idx in ct_pct.index:
        row = ct_pct.loc[idx]
        print(f"  {idx:<40} {row.iloc[0]:>13.1f}% {row.iloc[1]:>13.1f}%")

    # =====================================================================
    # PART 4: By user depth (heavy vs light users)
    # =====================================================================
    print(f"\n{'='*70}")
    print("PART 4: Recency Gap by User Depth")
    print(f"{'='*70}")

    user_watch_count = df_train[df_train["is_watch"]].groupby("user_id")["movie_id"].count()
    df_seq["user_total_watches"] = df_seq["user_id"].map(user_watch_count).fillna(0)

    depth_bins = [0, 3, 10, 30, 1000]
    depth_labels = ["1-3 watches", "4-10 watches", "11-30 watches", "30+ watches"]
    df_seq["user_depth"] = pd.cut(df_seq["user_total_watches"], bins=depth_bins,
                                   labels=depth_labels, right=True)

    print(f"\n  {'User Segment':<16} {'Count':>7} {'Avg Bounce Age':>15} {'Avg Watch Age':>14} {'Gap':>6}  Pattern")
    print(f"  {'-'*75}")
    for lab in depth_labels:
        sub = df_seq[df_seq["user_depth"] == lab]
        if len(sub) > 10:
            b_age = sub["avg_bounce_age"].mean()
            w_age = sub["watch_age"].mean()
            gap = w_age - b_age
            pattern = "settles OLDER" if gap > 0.5 else ("settles NEWER" if gap < -0.5 else "similar age")
            print(f"  {lab:<16} {len(sub):>7,} {b_age:>14.1f}y {w_age:>13.1f}y {gap:>+5.1f}y  {pattern}")

    # =====================================================================
    # PART 5: Temporal sequence within session
    # =====================================================================
    print(f"\n{'='*70}")
    print("PART 5: Within-Session Recency Trajectory")
    print(f"{'='*70}")
    print("  (Do users explore newer titles first, then settle on older ones?)")

    multi_bounce = df_seq[df_seq["n_bounces"] >= 2].copy()
    print(f"\n  Sessions with 2+ bounces: {len(multi_bounce):,}")

    if len(multi_bounce) > 100:
        first_bounce_newer = 0
        last_bounce_newer = 0
        trend_toward_older = 0
        trend_toward_newer = 0

        for _, row in multi_bounce.iterrows():
            years = row["bounce_years"]
            if len(years) >= 2:
                if years[0] > years[-1]:
                    trend_toward_older += 1
                elif years[0] < years[-1]:
                    trend_toward_newer += 1

            # Compare first bounce to watch
            first_bounce_age = row["event_year"] - years[0]
            watch_age = row["watch_age"]
            if first_bounce_age < watch_age:
                first_bounce_newer += 1
            last_bounce_age = row["event_year"] - years[-1]
            if last_bounce_age < watch_age:
                last_bounce_newer += 1

        n_multi = len(multi_bounce)
        print(f"\n  Bounce trajectory (first bounce -> last bounce):")
        print(f"    Trend toward older titles: {trend_toward_older:,} ({trend_toward_older/n_multi*100:.1f}%)")
        print(f"    Trend toward newer titles: {trend_toward_newer:,} ({trend_toward_newer/n_multi*100:.1f}%)")

        print(f"\n  First bounce vs final watch:")
        print(f"    First bounce was newer than watch: {first_bounce_newer:,} ({first_bounce_newer/n_multi*100:.1f}%)")
        print(f"    Last bounce was newer than watch:  {last_bounce_newer:,} ({last_bounce_newer/n_multi*100:.1f}%)")

    # =====================================================================
    # PART 6: Top "settled" movies -- most commonly watched after bouncing
    # =====================================================================
    print(f"\n{'='*70}")
    print("PART 6: Most Common 'Settled On' Movies After Bouncing")
    print(f"{'='*70}")

    title_map = df.groupby("movie_id")["title"].first().to_dict()
    settled_counts = df_seq["watch_movie"].value_counts().head(20)
    print(f"\n  {'#':<4} {'Movie':<45} {'Settled On':>10} {'Year':>6}")
    print(f"  {'-'*70}")
    for i, (mid, cnt) in enumerate(settled_counts.items(), 1):
        title = title_map.get(mid, f"movie_{mid}")[:44]
        year = movie_year.get(mid, "?")
        print(f"  {i:<4} {title:<45} {cnt:>10} {year:>6}")

    # =====================================================================
    # Summary
    # =====================================================================
    print(f"\n{'='*70}")
    print("SUMMARY")
    print(f"{'='*70}")
    print(f"  Avg watched movie age:        {df_seq['watch_age'].mean():.1f}y")
    print(f"  Avg bounced movie age:        {df_seq['avg_bounce_age'].mean():.1f}y")
    print(f"  Recency gap (watch - bounce): {age_diff:+.2f}y")
    print(f"  Settled on older title:       {df_seq['settled_older'].mean()*100:.1f}%")
    print(f"  Settled on newer title:       {df_seq['settled_newer'].mean()*100:.1f}%")

    elapsed = time.time() - t0
    print(f"\n[recency] COMPLETE in {elapsed:.1f}s")

if __name__ == "__main__":
    run()
