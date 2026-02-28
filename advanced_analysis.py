"""
Advanced Analyses for Task 1
=============================
1. Churn & Retention Profiling
2. Content Lifecycle Decay
3. User Behavioural Evolution (within-period + cohort comparison)
4. User Lifetime Value & Projected Watch-Time

Usage:
    python advanced_analysis.py
"""

import os, sys, time, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.optimize import curve_fit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(line_buffering=True)

OUTPUT_DIR = "outputs"
WATCH_THRESHOLD = 60
CHURN_CUTOFF = "2019-04-01"
OBSERVATION_START = "2018-01-01"

ALL_GENRES = [
    "Drama", "Comedy", "Action", "Thriller", "Adventure",
    "Romance", "Sci-Fi", "Crime", "Fantasy", "Mystery",
]

CLUSTER_NAMES = {
    -1: "Casual/Bouncers", 0: "Prestige Drama", 1: "Doc & Niche",
    2: "Thriller/Crime", 3: "Family/Anim", 4: "Rom-Com/Light",
    5: "Action/Sci-Fi",
}


def load_all():
    print("[adv] Loading data...", flush=True)
    df = pd.read_csv(os.path.join(OUTPUT_DIR, "cleaned_data.csv"))
    df["datetime"] = pd.to_datetime(df["datetime"])
    cl = pd.read_csv(os.path.join(OUTPUT_DIR, "user_clusters.csv"))
    uf = pd.read_csv(os.path.join(OUTPUT_DIR, "user_features.csv"), index_col=0)
    df = df.merge(cl, on="user_id", how="left")
    df["cluster"] = df["cluster"].fillna(-1).astype(int)
    print(f"[adv] Loaded {len(df):,} events, {df['user_id'].nunique():,} users", flush=True)
    return df, cl, uf


# ============================================================================
# ANALYSIS 1: CHURN & RETENTION
# ============================================================================

def analysis_churn_retention(df, cl, uf):
    print("\n[adv] === ANALYSIS 1: CHURN & RETENTION ===", flush=True)

    user_activity = df.groupby("user_id").agg(
        first_activity=("datetime", "min"),
        last_activity=("datetime", "max"),
        total_events=("datetime", "size"),
    )
    user_activity = user_activity.merge(cl, left_index=True, right_on="user_id").set_index("user_id")
    user_activity["cluster"] = user_activity["cluster"].fillna(-1).astype(int)

    cutoff = pd.Timestamp(CHURN_CUTOFF)
    obs_start = pd.Timestamp(OBSERVATION_START)

    # filter to users who had a chance to be retained (active in 2018+)
    eligible = user_activity[user_activity["first_activity"] >= obs_start].copy()
    eligible["retained"] = (eligible["last_activity"] >= cutoff).astype(int)

    total = len(eligible)
    retained = eligible["retained"].sum()
    churned = total - retained
    print(f"[adv] Eligible users (active from 2018+): {total:,}", flush=True)
    print(f"[adv] Retained (last activity >= {CHURN_CUTOFF}): {retained:,} ({retained/total*100:.1f}%)", flush=True)
    print(f"[adv] Churned: {churned:,} ({churned/total*100:.1f}%)", flush=True)

    # retention by cluster
    cluster_retention = eligible.groupby("cluster").agg(
        n_users=("retained", "size"),
        n_retained=("retained", "sum"),
    )
    cluster_retention["retention_rate"] = cluster_retention["n_retained"] / cluster_retention["n_users"]
    cluster_retention["cluster_name"] = cluster_retention.index.map(CLUSTER_NAMES)
    print("\n[adv] Retention by cluster:", flush=True)
    for cid, row in cluster_retention.iterrows():
        print(f"  Cluster {cid} ({row['cluster_name']}): {row['retention_rate']:.1%} "
              f"({row['n_retained']:,}/{row['n_users']:,})", flush=True)

    # logistic regression for retention predictors
    feature_cols = [c for c in uf.columns if c not in ["user_id"]]
    eligible_features = uf.loc[uf.index.isin(eligible.index)].copy()
    eligible_features = eligible_features[feature_cols].fillna(0)
    y = eligible.loc[eligible_features.index, "retained"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(eligible_features)
    model = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
    model.fit(X_scaled, y)

    coefs = pd.Series(model.coef_[0], index=feature_cols).sort_values()
    top_positive = coefs.nlargest(10)
    top_negative = coefs.nsmallest(10)
    print("\n[adv] Top retention predictors (positive):", flush=True)
    for feat, val in top_positive.items():
        print(f"  {feat}: {val:+.3f}", flush=True)
    print("[adv] Top churn predictors (negative):", flush=True)
    for feat, val in top_negative.items():
        print(f"  {feat}: {val:+.3f}", flush=True)

    # "last seen" distribution
    all_users = user_activity.copy()
    all_users["last_month"] = all_users["last_activity"].dt.to_period("M")
    last_seen_dist = all_users.groupby("last_month").size()

    # --- Plots ---
    fig = plt.figure(figsize=(18, 12))
    gs = gridspec.GridSpec(2, 2, hspace=0.35, wspace=0.3)

    # 1. Retention by cluster
    ax1 = fig.add_subplot(gs[0, 0])
    labels = [f"C{cid}\n{CLUSTER_NAMES.get(cid,'')[:12]}" for cid in cluster_retention.index]
    bars = ax1.bar(labels, cluster_retention["retention_rate"] * 100,
                   color=["#9E9E9E" if cid == -1 else "#2196F3" for cid in cluster_retention.index])
    ax1.set_title("Retention Rate by Cluster", fontsize=13, fontweight="bold")
    ax1.set_ylabel("Retention Rate (%)")
    ax1.axhline(retained/total*100, color="#FF5722", linestyle="--", alpha=0.7, label=f"Overall: {retained/total*100:.1f}%")
    ax1.legend()
    for bar, rate in zip(bars, cluster_retention["retention_rate"]):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                 f"{rate:.1%}", ha="center", fontsize=9)
    ax1.grid(axis="y", alpha=0.3)

    # 2. Top predictors
    ax2 = fig.add_subplot(gs[0, 1])
    top_all = pd.concat([top_negative.head(7), top_positive.tail(8)])
    colors_coef = ["#F44336" if v < 0 else "#4CAF50" for v in top_all.values]
    ax2.barh(top_all.index, top_all.values, color=colors_coef)
    ax2.set_title("Logistic Regression Coefficients\n(Retention Predictors)", fontsize=13, fontweight="bold")
    ax2.set_xlabel("Coefficient (standardised)")
    ax2.axvline(0, color="black", linewidth=0.5)
    ax2.grid(axis="x", alpha=0.3)

    # 3. Last-seen distribution
    ax3 = fig.add_subplot(gs[1, 0])
    ls_idx = last_seen_dist.index.to_timestamp()
    ax3.bar(ls_idx, last_seen_dist.values, width=25, color="#2196F3", alpha=0.7)
    ax3.axvline(pd.Timestamp(CHURN_CUTOFF), color="#FF5722", linestyle="--", linewidth=2, label="Churn cutoff")
    ax3.set_title("Last-Seen Distribution (All Users)", fontsize=13, fontweight="bold")
    ax3.set_ylabel("Number of Users")
    ax3.legend()
    ax3.grid(axis="y", alpha=0.3)

    # 4. Retention by engagement level
    ax4 = fig.add_subplot(gs[1, 1])
    eligible_eng = eligible.merge(uf[["total_clicks"]], left_index=True, right_index=True, how="left")
    bins = [0, 1, 3, 5, 10, 50, 10000]
    labels_eng = ["1", "2-3", "4-5", "6-10", "11-50", "50+"]
    eligible_eng["click_bucket"] = pd.cut(eligible_eng["total_clicks"], bins=bins, labels=labels_eng, right=True)
    eng_ret = eligible_eng.groupby("click_bucket", observed=True)["retained"].agg(["mean", "size"])
    ax4.bar(range(len(eng_ret)), eng_ret["mean"] * 100, color="#4CAF50")
    ax4.set_xticks(range(len(eng_ret)))
    ax4.set_xticklabels([f"{l}\n(n={s:,})" for l, s in zip(eng_ret.index, eng_ret["size"])], fontsize=8)
    ax4.set_title("Retention Rate by Total Clicks", fontsize=13, fontweight="bold")
    ax4.set_ylabel("Retention Rate (%)")
    ax4.set_xlabel("Total Click Events")
    ax4.grid(axis="y", alpha=0.3)

    plt.savefig(os.path.join(OUTPUT_DIR, "churn_retention_analysis.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("[adv] Saved churn_retention_analysis.png", flush=True)

    # save CSV
    cluster_retention.to_csv(os.path.join(OUTPUT_DIR, "churn_retention_by_cluster.csv"))
    coefs.to_csv(os.path.join(OUTPUT_DIR, "churn_retention_coefficients.csv"))

    return {
        "total_eligible": total, "retained": retained, "churned": churned,
        "cluster_retention": cluster_retention,
        "top_positive": top_positive, "top_negative": top_negative,
        "engagement_retention": eng_ret,
    }


# ============================================================================
# ANALYSIS 2: CONTENT LIFECYCLE DECAY
# ============================================================================

def exp_decay(t, A, lam):
    return A * np.exp(-lam * t)


def analysis_content_lifecycle(df):
    print("\n[adv] === ANALYSIS 2: CONTENT LIFECYCLE DECAY ===", flush=True)

    watched = df[df["watched"] == 1].copy()
    watched["watch_hours"] = watched["duration"] / 3600

    first_seen = watched.groupby("movie_id")["datetime"].min().rename("first_seen")
    watched = watched.merge(first_seen, on="movie_id")
    watched["days_since"] = (watched["datetime"] - watched["first_seen"]).dt.days
    watched["week_bucket"] = watched["days_since"] // 7

    # overall decay
    overall_decay = watched.groupby("week_bucket").agg(
        views=("movie_id", "size"),
        watch_hours=("watch_hours", "sum"),
        unique_movies=("movie_id", "nunique"),
    )
    overall_decay = overall_decay[overall_decay.index <= 52]  # cap at 1 year
    overall_decay["views_norm"] = overall_decay["views"] / overall_decay["views"].iloc[0]

    # fit exponential decay
    t = overall_decay.index.values.astype(float)
    y = overall_decay["views_norm"].values
    try:
        popt, _ = curve_fit(exp_decay, t, y, p0=[1.0, 0.3], maxfev=5000)
        half_life_overall = np.log(2) / popt[1]
        print(f"[adv] Overall decay: half-life = {half_life_overall:.1f} weeks", flush=True)
    except Exception:
        half_life_overall = None
        popt = None

    # per-genre decay
    watched["genre_list"] = watched["genres"].str.split(", ")
    exploded = watched.explode("genre_list")
    exploded = exploded[exploded["genre_list"].isin(ALL_GENRES)]

    genre_results = {}
    for genre in ALL_GENRES:
        g_data = exploded[exploded["genre_list"] == genre]
        g_decay = g_data.groupby("week_bucket").size()
        g_decay = g_decay[g_decay.index <= 26]  # 6 months
        if len(g_decay) < 5 or g_decay.iloc[0] == 0:
            continue
        g_norm = g_decay / g_decay.iloc[0]
        t_g = g_norm.index.values.astype(float)
        y_g = g_norm.values
        try:
            popt_g, _ = curve_fit(exp_decay, t_g, y_g, p0=[1.0, 0.3], maxfev=5000)
            hl = np.log(2) / popt_g[1]
            genre_results[genre] = {"half_life_weeks": round(hl, 1), "lambda": round(popt_g[1], 4),
                                    "week0_views": int(g_decay.iloc[0]), "decay_data": g_norm}
            print(f"  {genre}: half-life = {hl:.1f} weeks, week-0 views = {g_decay.iloc[0]:,}", flush=True)
        except Exception:
            genre_results[genre] = {"half_life_weeks": None, "lambda": None,
                                    "week0_views": int(g_decay.iloc[0]), "decay_data": g_norm}

    # --- Plots ---
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))

    # 1. Overall decay curve
    ax = axes[0]
    ax.bar(overall_decay.index, overall_decay["views"], color="#2196F3", alpha=0.6, width=0.8)
    if popt is not None:
        t_fit = np.linspace(0, 52, 200)
        ax.plot(t_fit, exp_decay(t_fit, *popt) * overall_decay["views"].iloc[0],
                color="#FF5722", linewidth=2, label=f"Exp fit (t1/2={half_life_overall:.1f}w)")
    ax.set_title("Content Viewership Decay (Overall)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Weeks Since First Appearance")
    ax.set_ylabel("Views")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    # 2. Per-genre decay (normalised)
    ax = axes[1]
    cmap = plt.cm.tab10
    for i, (genre, info) in enumerate(sorted(genre_results.items(), key=lambda x: x[1].get("half_life_weeks") or 0, reverse=True)):
        if info["decay_data"] is not None and len(info["decay_data"]) >= 3:
            ax.plot(info["decay_data"].index, info["decay_data"].values,
                    marker=".", linewidth=1.5, color=cmap(i % 10), label=genre, markersize=3)
    ax.set_title("Normalised Decay by Genre", fontsize=13, fontweight="bold")
    ax.set_xlabel("Weeks Since First Appearance")
    ax.set_ylabel("Relative Viewership (Week 0 = 1.0)")
    ax.legend(fontsize=7, ncol=2)
    ax.set_xlim(0, 20)
    ax.grid(alpha=0.3)

    # 3. Half-life comparison
    ax = axes[2]
    hl_data = {g: info["half_life_weeks"] for g, info in genre_results.items() if info["half_life_weeks"]}
    if hl_data:
        sorted_hl = sorted(hl_data.items(), key=lambda x: x[1], reverse=True)
        genres_sorted = [x[0] for x in sorted_hl]
        hls = [x[1] for x in sorted_hl]
        bars = ax.barh(genres_sorted, hls, color="#4CAF50")
        ax.set_title("Content Half-Life by Genre", fontsize=13, fontweight="bold")
        ax.set_xlabel("Half-Life (weeks)")
        for bar, hl in zip(bars, hls):
            ax.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height()/2,
                    f"{hl:.1f}w", va="center", fontsize=9)
    ax.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "content_lifecycle_decay.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("[adv] Saved content_lifecycle_decay.png", flush=True)

    # save CSV
    hl_rows = [{"genre": g, **{k: v for k, v in info.items() if k != "decay_data"}}
               for g, info in genre_results.items()]
    pd.DataFrame(hl_rows).to_csv(os.path.join(OUTPUT_DIR, "content_lifecycle_halflife.csv"), index=False)

    return {"overall_half_life": half_life_overall, "genre_results": genre_results}


# ============================================================================
# ANALYSIS 3: USER BEHAVIOURAL EVOLUTION
# ============================================================================

def analysis_behavioural_evolution(df, cl):
    print("\n[adv] === ANALYSIS 3: USER BEHAVIOURAL EVOLUTION ===", flush=True)

    # --- 3a: Within-period evolution ---
    print("[adv] 3a: Within-period evolution", flush=True)

    user_events = df.sort_values(["user_id", "datetime"])
    user_counts = user_events.groupby("user_id").size()
    eligible_users = user_counts[user_counts >= 5].index
    eligible = user_events[user_events["user_id"].isin(eligible_users)].copy()
    print(f"[adv] Users with 5+ events: {len(eligible_users):,}", flush=True)

    # split each user's events into first half and second half
    eligible["event_rank"] = eligible.groupby("user_id").cumcount()
    eligible["event_total"] = eligible.groupby("user_id")["event_rank"].transform("max") + 1
    eligible["half"] = np.where(eligible["event_rank"] < eligible["event_total"] / 2, "early", "late")

    half_metrics = eligible.groupby(["user_id", "half"]).agg(
        n_events=("duration", "size"),
        watch_ratio=("watched", "mean"),
        avg_duration=("duration", "mean"),
        n_genres=("genres", "nunique"),
    ).reset_index()

    early = half_metrics[half_metrics["half"] == "early"].set_index("user_id")
    late = half_metrics[half_metrics["half"] == "late"].set_index("user_id")
    common = early.index.intersection(late.index)

    early_c = early.loc[common]
    late_c = late.loc[common]

    ENGAGE_THRESHOLD = 0.30
    early_c["behaviour"] = np.where(early_c["watch_ratio"] >= ENGAGE_THRESHOLD, "Engaged", "Bouncer")
    late_c["behaviour"] = np.where(late_c["watch_ratio"] >= ENGAGE_THRESHOLD, "Engaged", "Bouncer")

    transitions = pd.crosstab(early_c["behaviour"], late_c["behaviour"], margins=True)
    print("\n[adv] Transition matrix:", flush=True)
    print(transitions.to_string(), flush=True)

    # transition rates
    trans_counts = {}
    for eb in ["Bouncer", "Engaged"]:
        for lb in ["Bouncer", "Engaged"]:
            mask_e = early_c["behaviour"] == eb
            mask_l = late_c.loc[early_c[mask_e].index, "behaviour"] == lb
            trans_counts[f"{eb}->{lb}"] = mask_l.sum()

    total_trans = sum(trans_counts.values())
    print("\n[adv] Transition rates:", flush=True)
    for k, v in trans_counts.items():
        print(f"  {k}: {v:,} ({v/total_trans*100:.1f}%)", flush=True)

    # metric shifts
    metric_shifts = pd.DataFrame({
        "watch_ratio_shift": late_c["watch_ratio"] - early_c["watch_ratio"],
        "avg_duration_shift": late_c["avg_duration"] - early_c["avg_duration"],
        "early_behaviour": early_c["behaviour"],
    })

    # --- 3b: Cohort comparison ---
    print("\n[adv] 3b: Cohort comparison", flush=True)

    df["first_activity"] = df.groupby("user_id")["datetime"].transform("min")
    df["cohort_half"] = df["first_activity"].dt.year.astype(str) + "-" + \
        np.where(df["first_activity"].dt.month <= 6, "H1", "H2")

    cohort_profiles = df.groupby("cohort_half").agg(
        n_users=("user_id", "nunique"),
        avg_watch_ratio=("watched", "mean"),
        avg_duration_sec=("duration", "mean"),
        total_events=("duration", "size"),
        total_watched=("watched", "sum"),
    ).sort_index()
    cohort_profiles["events_per_user"] = cohort_profiles["total_events"] / cohort_profiles["n_users"]
    cohort_profiles["bounce_rate"] = 1 - cohort_profiles["avg_watch_ratio"]

    # cluster composition per cohort
    first_act = df.groupby("user_id").agg(
        cohort_half=("cohort_half", "first"),
        cluster=("cluster", "first"),
    )
    cohort_cluster = pd.crosstab(first_act["cohort_half"], first_act["cluster"], normalize="index") * 100

    # genre preferences per cohort
    watched_df = df[df["watched"] == 1].copy()
    watched_df["genre_list_exp"] = watched_df["genres"].str.split(", ")
    exp = watched_df.explode("genre_list_exp").reset_index(drop=True)
    exp = exp[exp["genre_list_exp"].isin(ALL_GENRES)]
    cohort_genre = pd.crosstab(exp["cohort_half"], exp["genre_list_exp"], normalize="index") * 100

    print("\n[adv] Cohort profiles:", flush=True)
    for cohort, row in cohort_profiles.iterrows():
        print(f"  {cohort}: {row['n_users']:,} users, WR={row['avg_watch_ratio']:.2f}, "
              f"Events/user={row['events_per_user']:.1f}, Bounce={row['bounce_rate']:.1%}", flush=True)

    # --- Plots ---
    fig = plt.figure(figsize=(20, 12))
    gs = gridspec.GridSpec(2, 3, hspace=0.35, wspace=0.3)

    # 1. Transition matrix heatmap
    ax = fig.add_subplot(gs[0, 0])
    trans_pct = pd.DataFrame(
        [[trans_counts.get("Bouncer->Bouncer", 0), trans_counts.get("Bouncer->Engaged", 0)],
         [trans_counts.get("Engaged->Bouncer", 0), trans_counts.get("Engaged->Engaged", 0)]],
        index=["Early: Bouncer", "Early: Engaged"],
        columns=["Late: Bouncer", "Late: Engaged"],
    )
    trans_pct_norm = trans_pct.div(trans_pct.sum(axis=1), axis=0) * 100
    im = ax.imshow(trans_pct_norm.values, cmap="YlGn", aspect="auto", vmin=0, vmax=100)
    ax.set_xticks([0, 1]); ax.set_xticklabels(trans_pct_norm.columns, fontsize=9)
    ax.set_yticks([0, 1]); ax.set_yticklabels(trans_pct_norm.index, fontsize=9)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{trans_pct_norm.values[i,j]:.1f}%\n(n={trans_pct.values[i,j]:,})",
                    ha="center", va="center", fontsize=10, fontweight="bold")
    ax.set_title("Behavioural Transition Matrix", fontsize=13, fontweight="bold")
    plt.colorbar(im, ax=ax, shrink=0.6, label="%")

    # 2. Watch ratio shift distribution
    ax = fig.add_subplot(gs[0, 1])
    for beh, color in [("Bouncer", "#F44336"), ("Engaged", "#4CAF50")]:
        subset = metric_shifts[metric_shifts["early_behaviour"] == beh]["watch_ratio_shift"]
        ax.hist(subset, bins=30, alpha=0.6, color=color, label=f"Started as {beh} (n={len(subset):,})", density=True)
    ax.axvline(0, color="black", linewidth=1, linestyle="--")
    ax.set_title("Watch Ratio Shift (Late - Early)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Change in Watch Ratio")
    ax.set_ylabel("Density")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    # 3. Cohort engagement trend
    ax = fig.add_subplot(gs[0, 2])
    cohorts = cohort_profiles.index.tolist()
    ax.bar(range(len(cohorts)), cohort_profiles["avg_watch_ratio"] * 100, color="#2196F3", alpha=0.7)
    ax.set_xticks(range(len(cohorts)))
    ax.set_xticklabels(cohorts, fontsize=9)
    ax.set_title("Watch Ratio by Cohort", fontsize=13, fontweight="bold")
    ax.set_ylabel("Watch Ratio (%)")
    ax.grid(axis="y", alpha=0.3)

    # 4. Cohort cluster composition
    ax = fig.add_subplot(gs[1, 0])
    bottom = np.zeros(len(cohort_cluster))
    cmap = plt.cm.Set2
    for i, cid in enumerate(sorted(cohort_cluster.columns)):
        vals = cohort_cluster[cid].values
        label = f"C{cid}" if cid >= 0 else "Casual"
        ax.bar(range(len(cohort_cluster)), vals, bottom=bottom, color=cmap(i % 8), label=label)
        bottom += vals
    ax.set_xticks(range(len(cohort_cluster)))
    ax.set_xticklabels(cohort_cluster.index, fontsize=9)
    ax.set_title("Cluster Composition by Cohort", fontsize=13, fontweight="bold")
    ax.set_ylabel("Share (%)")
    ax.legend(fontsize=7, ncol=4, loc="upper right")

    # 5. Cohort genre heatmap
    ax = fig.add_subplot(gs[1, 1:])
    import seaborn as sns
    sns.heatmap(cohort_genre[ALL_GENRES].T, annot=True, fmt=".1f", cmap="YlOrRd",
                ax=ax, cbar_kws={"label": "Share (%)"}, linewidths=0.5)
    ax.set_title("Genre Preferences by Cohort (%)", fontsize=13, fontweight="bold")

    plt.savefig(os.path.join(OUTPUT_DIR, "behavioural_evolution.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("[adv] Saved behavioural_evolution.png", flush=True)

    # save CSVs
    cohort_profiles.to_csv(os.path.join(OUTPUT_DIR, "cohort_profiles.csv"))
    cohort_cluster.to_csv(os.path.join(OUTPUT_DIR, "cohort_cluster_composition.csv"))
    cohort_genre.to_csv(os.path.join(OUTPUT_DIR, "cohort_genre_preferences.csv"))

    return {
        "transitions": trans_counts, "metric_shifts": metric_shifts,
        "cohort_profiles": cohort_profiles, "cohort_cluster": cohort_cluster,
        "n_eligible_evolution": len(common),
    }


# ============================================================================
# ANALYSIS 4: USER LIFETIME VALUE
# ============================================================================

def analysis_user_lifetime(df, cl, uf):
    print("\n[adv] === ANALYSIS 4: USER LIFETIME VALUE ===", flush=True)

    watched = df[df["watched"] == 1].copy()
    watched["watch_hours"] = watched["duration"] / 3600

    # --- 4a: User age & lifespan ---
    print("[adv] 4a: User age & lifespan", flush=True)

    user_life = df.groupby("user_id").agg(
        first_activity=("datetime", "min"),
        last_activity=("datetime", "max"),
        total_events=("datetime", "size"),
        active_days=("click_date", "nunique"),
    )
    user_life["lifespan_days"] = (user_life["last_activity"] - user_life["first_activity"]).dt.days
    user_life["lifespan_weeks"] = user_life["lifespan_days"] / 7
    user_life = user_life.merge(cl, left_index=True, right_on="user_id").set_index("user_id")
    user_life["cluster"] = user_life["cluster"].fillna(-1).astype(int)

    # total watch-hours per user
    wh_per_user = watched.groupby("user_id")["watch_hours"].sum().rename("total_watch_hours")
    user_life = user_life.merge(wh_per_user, left_index=True, right_index=True, how="left")
    user_life["total_watch_hours"] = user_life["total_watch_hours"].fillna(0)

    lifespan_by_cluster = user_life.groupby("cluster").agg(
        n_users=("lifespan_days", "size"),
        avg_lifespan_days=("lifespan_days", "mean"),
        median_lifespan_days=("lifespan_days", "median"),
        avg_active_days=("active_days", "mean"),
        avg_total_wh=("total_watch_hours", "mean"),
        total_wh=("total_watch_hours", "sum"),
    )
    lifespan_by_cluster["wh_per_active_day"] = lifespan_by_cluster["avg_total_wh"] / lifespan_by_cluster["avg_active_days"].clip(lower=0.1)
    lifespan_by_cluster["cluster_name"] = lifespan_by_cluster.index.map(CLUSTER_NAMES)

    print("\n[adv] Lifespan by cluster:", flush=True)
    for cid, row in lifespan_by_cluster.iterrows():
        print(f"  C{cid} ({row['cluster_name']}): avg={row['avg_lifespan_days']:.0f}d, "
              f"med={row['median_lifespan_days']:.0f}d, active={row['avg_active_days']:.1f}d, "
              f"WH/user={row['avg_total_wh']:.2f}h", flush=True)

    # --- 4b: Watch-time trajectories ---
    print("\n[adv] 4b: Watch-time trajectories", flush=True)

    multi_week = user_life[user_life["lifespan_days"] >= 14].index
    traj_users = watched[watched["user_id"].isin(multi_week)].copy()
    traj_users["user_week"] = ((traj_users["datetime"] - traj_users.groupby("user_id")["datetime"].transform("min")).dt.days // 7)

    # for each user, compute slope of weekly watch-hours
    user_weekly_wh = traj_users.groupby(["user_id", "user_week"])["watch_hours"].sum().reset_index()

    slopes = []
    for uid, grp in user_weekly_wh.groupby("user_id"):
        if len(grp) < 2:
            continue
        x = grp["user_week"].values.astype(float)
        y = grp["watch_hours"].values
        if x.max() == x.min():
            continue
        slope = np.polyfit(x, y, 1)[0]
        avg_wh = y.mean()
        slopes.append({"user_id": uid, "slope": slope, "avg_weekly_wh": avg_wh,
                        "n_weeks": len(grp)})

    slopes_df = pd.DataFrame(slopes)
    if len(slopes_df) > 0:
        slopes_df = slopes_df.merge(cl, on="user_id", how="left")
        slopes_df["cluster"] = slopes_df["cluster"].fillna(-1).astype(int)

        # classify trajectories
        slopes_df["trajectory"] = "Plateau"
        slopes_df.loc[slopes_df["slope"] > 0.05, "trajectory"] = "Ramp-up"
        slopes_df.loc[slopes_df["slope"] < -0.05, "trajectory"] = "Decay"

        # spike detection: high variance relative to mean
        traj_dist = slopes_df["trajectory"].value_counts()
        print("\n[adv] Trajectory distribution:", flush=True)
        for traj, count in traj_dist.items():
            print(f"  {traj}: {count:,} ({count/len(slopes_df)*100:.1f}%)", flush=True)

        traj_by_cluster = pd.crosstab(slopes_df["cluster"], slopes_df["trajectory"], normalize="index") * 100
        print("\n[adv] Trajectories by cluster (%):", flush=True)
        print(traj_by_cluster.round(1).to_string(), flush=True)

    # --- 4c: Remaining lifetime value ---
    print("\n[adv] 4c: Remaining lifetime value estimation", flush=True)

    dataset_end = df["datetime"].max()
    user_life["days_since_last"] = (dataset_end - user_life["last_activity"]).dt.days
    user_life["currently_active"] = (user_life["days_since_last"] <= 90).astype(int)

    active_users = user_life[user_life["currently_active"] == 1]
    active_ltv = active_users.groupby("cluster").agg(
        n_active=("currently_active", "sum"),
        avg_wh_so_far=("total_watch_hours", "mean"),
        avg_lifespan_so_far=("lifespan_days", "mean"),
        avg_active_days=("active_days", "mean"),
    )
    # estimate remaining based on cluster's typical total lifespan
    full_lifespan = lifespan_by_cluster[["avg_lifespan_days", "avg_total_wh"]]
    active_ltv = active_ltv.merge(full_lifespan, left_index=True, right_index=True, suffixes=("", "_cluster"))
    active_ltv["pct_life_used"] = (active_ltv["avg_lifespan_so_far"] / active_ltv["avg_lifespan_days"].clip(lower=1)).clip(upper=1.0)
    active_ltv["remaining_wh_per_user"] = active_ltv["avg_total_wh"] * (1 - active_ltv["pct_life_used"])
    active_ltv["total_remaining_wh"] = active_ltv["remaining_wh_per_user"] * active_ltv["n_active"]
    active_ltv["cluster_name"] = active_ltv.index.map(CLUSTER_NAMES)

    print("\n[adv] Remaining LTV by cluster:", flush=True)
    for cid, row in active_ltv.iterrows():
        print(f"  C{cid} ({row['cluster_name']}): {row['n_active']:,} active, "
              f"remaining WH/user={row['remaining_wh_per_user']:.2f}h, "
              f"total remaining={row['total_remaining_wh']:,.0f}h", flush=True)

    # --- 4d: Lifetime value drivers ---
    print("\n[adv] 4d: Lifetime value drivers", flush=True)

    # first session features
    first_events = df.sort_values("datetime").groupby("user_id").first().reset_index()
    first_events = first_events[["user_id", "duration", "watched", "genres", "click_hour", "is_weekend"]]
    first_events.columns = ["user_id", "first_duration", "first_watched", "first_genre", "first_hour", "first_weekend"]

    # first week engagement
    user_first_act = df.groupby("user_id")["datetime"].min().rename("first_act")
    df_fw = df.merge(user_first_act, on="user_id")
    df_fw["days_since_first"] = (df_fw["datetime"] - df_fw["first_act"]).dt.days
    first_week = df_fw[df_fw["days_since_first"] <= 7]
    fw_eng = first_week.groupby("user_id").agg(
        fw_events=("duration", "size"),
        fw_watch_ratio=("watched", "mean"),
        fw_avg_duration=("duration", "mean"),
    )

    ltv_features = user_life[["total_watch_hours", "cluster"]].copy()
    ltv_features = ltv_features.merge(first_events.set_index("user_id"), left_index=True, right_index=True, how="left")
    ltv_features = ltv_features.merge(fw_eng, left_index=True, right_index=True, how="left")
    ltv_features = ltv_features.fillna(0)

    # correlations with total_watch_hours
    numeric_cols = ["first_duration", "first_watched", "first_hour", "first_weekend",
                    "fw_events", "fw_watch_ratio", "fw_avg_duration"]
    correlations = ltv_features[numeric_cols + ["total_watch_hours"]].corr()["total_watch_hours"].drop("total_watch_hours")
    correlations = correlations.sort_values(ascending=False)
    print("\n[adv] Correlations with lifetime watch-hours:", flush=True)
    for feat, corr in correlations.items():
        print(f"  {feat}: r={corr:+.3f}", flush=True)

    # first genre -> avg LTV
    ltv_features["first_genre_primary"] = ltv_features["first_genre"].str.split(", ").str[0]
    genre_ltv = ltv_features.groupby("first_genre_primary")["total_watch_hours"].agg(["mean", "median", "count"])
    genre_ltv = genre_ltv[genre_ltv["count"] >= 50].sort_values("mean", ascending=False)
    print("\n[adv] Avg lifetime WH by first genre watched:", flush=True)
    for genre, row in genre_ltv.head(10).iterrows():
        print(f"  {genre}: mean={row['mean']:.2f}h, median={row['median']:.2f}h (n={row['count']:,})", flush=True)

    # --- Plots ---
    fig = plt.figure(figsize=(20, 14))
    gs = gridspec.GridSpec(2, 3, hspace=0.35, wspace=0.3)

    # 1. Lifespan distribution
    ax = fig.add_subplot(gs[0, 0])
    lifespans = user_life["lifespan_days"].clip(upper=365)
    ax.hist(lifespans, bins=50, color="#2196F3", alpha=0.7, edgecolor="white")
    ax.axvline(lifespans.median(), color="#FF5722", linestyle="--", linewidth=2,
               label=f"Median: {lifespans.median():.0f} days")
    ax.set_title("User Lifespan Distribution", fontsize=13, fontweight="bold")
    ax.set_xlabel("Lifespan (days, capped at 365)")
    ax.set_ylabel("Users")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    # 2. Avg WH per user by cluster
    ax = fig.add_subplot(gs[0, 1])
    cluster_order = lifespan_by_cluster.sort_values("avg_total_wh", ascending=True).index
    labels_cl = [f"C{c}\n{CLUSTER_NAMES.get(c,'')[:10]}" for c in cluster_order]
    ax.barh(labels_cl, lifespan_by_cluster.loc[cluster_order, "avg_total_wh"],
            color=["#9E9E9E" if c == -1 else "#4CAF50" for c in cluster_order])
    ax.set_title("Avg Lifetime Watch-Hours per User", fontsize=13, fontweight="bold")
    ax.set_xlabel("Watch-Hours")
    ax.grid(axis="x", alpha=0.3)

    # 3. Trajectory distribution
    ax = fig.add_subplot(gs[0, 2])
    if len(slopes_df) > 0:
        traj_colors = {"Ramp-up": "#4CAF50", "Plateau": "#FF9800", "Decay": "#F44336"}
        traj_vals = slopes_df["trajectory"].value_counts()
        ax.pie(traj_vals.values, labels=traj_vals.index, autopct="%1.1f%%",
               colors=[traj_colors.get(t, "#999") for t in traj_vals.index], startangle=90)
        ax.set_title("Watch-Time Trajectories\n(users with 2+ week lifespan)", fontsize=13, fontweight="bold")

    # 4. Remaining LTV by cluster
    ax = fig.add_subplot(gs[1, 0])
    if len(active_ltv) > 0:
        cl_order = active_ltv.sort_values("total_remaining_wh", ascending=True).index
        labels_ltv = [f"C{c}\n{CLUSTER_NAMES.get(c,'')[:10]}" for c in cl_order]
        ax.barh(labels_ltv, active_ltv.loc[cl_order, "total_remaining_wh"],
                color=["#9E9E9E" if c == -1 else "#2196F3" for c in cl_order])
        ax.set_title("Est. Remaining Watch-Hours\n(Active Users)", fontsize=13, fontweight="bold")
        ax.set_xlabel("Total Remaining Watch-Hours")
    ax.grid(axis="x", alpha=0.3)

    # 5. LTV drivers - correlations
    ax = fig.add_subplot(gs[1, 1])
    corr_colors = ["#4CAF50" if v > 0 else "#F44336" for v in correlations.values]
    ax.barh(correlations.index, correlations.values, color=corr_colors)
    ax.set_title("Early Behaviour -> Lifetime WH\n(Correlation)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Pearson r")
    ax.axvline(0, color="black", linewidth=0.5)
    ax.grid(axis="x", alpha=0.3)

    # 6. First genre -> LTV
    ax = fig.add_subplot(gs[1, 2])
    if len(genre_ltv) > 0:
        top_genres = genre_ltv.head(10)
        ax.barh(top_genres.index[::-1], top_genres["mean"].values[::-1], color="#FF9800")
        ax.set_title("Avg Lifetime WH by First Genre", fontsize=13, fontweight="bold")
        ax.set_xlabel("Mean Lifetime Watch-Hours")
    ax.grid(axis="x", alpha=0.3)

    plt.savefig(os.path.join(OUTPUT_DIR, "user_lifetime_value.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("[adv] Saved user_lifetime_value.png", flush=True)

    # save CSVs
    lifespan_by_cluster.to_csv(os.path.join(OUTPUT_DIR, "user_lifespan_by_cluster.csv"))
    active_ltv.to_csv(os.path.join(OUTPUT_DIR, "remaining_ltv_by_cluster.csv"))
    correlations.to_frame("correlation").to_csv(os.path.join(OUTPUT_DIR, "ltv_drivers_correlations.csv"))
    genre_ltv.to_csv(os.path.join(OUTPUT_DIR, "ltv_by_first_genre.csv"))
    if len(slopes_df) > 0:
        traj_by_cluster.to_csv(os.path.join(OUTPUT_DIR, "trajectories_by_cluster.csv"))

    return {
        "lifespan_by_cluster": lifespan_by_cluster,
        "active_ltv": active_ltv,
        "correlations": correlations,
        "genre_ltv": genre_ltv,
        "trajectory_dist": traj_dist if len(slopes_df) > 0 else None,
    }


# ============================================================================
# MAIN
# ============================================================================

def run():
    t0 = time.time()
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    df, cl, uf = load_all()

    r1 = analysis_churn_retention(df, cl, uf)
    r2 = analysis_content_lifecycle(df)
    r3 = analysis_behavioural_evolution(df, cl)
    r4 = analysis_user_lifetime(df, cl, uf)

    elapsed = time.time() - t0
    print(f"\n[adv] ALL ANALYSES COMPLETE in {elapsed:.1f}s", flush=True)
    return r1, r2, r3, r4


if __name__ == "__main__":
    run()
