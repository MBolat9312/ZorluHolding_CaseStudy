"""
Main Pipeline — Data Cleaning -> Feature Engineering -> User Clustering
=====================================================================
Runs all three stages sequentially and saves outputs.

Usage:
    python run_pipeline.py
    python run_pipeline.py --k 5          # force K=5 instead of auto-selecting
"""

import argparse
import time
import os

from data_cleaning import run as clean_data
from feature_engineering import build_user_features
from user_clustering import run_clustering


def main():
    parser = argparse.ArgumentParser(description="VOD Clickstream Analysis Pipeline")
    parser.add_argument("--k", type=int, default=None, help="Force number of clusters (default: auto)")
    parser.add_argument("--data", type=str, default="vodclickstream_uk_movies_03.csv", help="Path to raw CSV")
    args = parser.parse_args()

    t0 = time.time()

    # ── Stage 1: Clean ──
    print("\n" + "=" * 70)
    print("STAGE 1 — DATA CLEANING")
    print("=" * 70)
    df_clean = clean_data(args.data)

    # save cleaned data for downstream use
    os.makedirs("outputs", exist_ok=True)
    clean_path = os.path.join("outputs", "cleaned_data.csv")
    df_clean.to_csv(clean_path, index=False)
    print(f"[pipeline] Saved cleaned data -> {clean_path}")

    # ── Stage 2: Feature Engineering ──
    print("\n" + "=" * 70)
    print("STAGE 2 — FEATURE ENGINEERING")
    print("=" * 70)
    user_features = build_user_features(df_clean)

    features_path = os.path.join("outputs", "user_features.csv")
    user_features.to_csv(features_path)
    print(f"[pipeline] Saved user features -> {features_path}")

    # ── Stage 3: Clustering ──
    print("\n" + "=" * 70)
    print("STAGE 3 — USER CLUSTERING")
    print("=" * 70)
    labels, model, scaler, profiles, user_clusters = run_clustering(user_features, k=args.k)

    # ── Stage 4: Recommendation Engine ──
    print("\n" + "=" * 70)
    print("STAGE 4 — RECOMMENDATION ENGINE (Evaluation)")
    print("=" * 70)
    from recommendation_engine import run as run_rec_engine
    run_rec_engine()

    elapsed = time.time() - t0
    print("\n" + "=" * 70)
    print(f"PIPELINE COMPLETE — {elapsed:.1f}s")
    print("=" * 70)
    print(f"\nOutputs saved to ./{os.path.basename('outputs')}/")
    print(f"  cleaned_data.csv          — {len(df_clean):,} rows")
    print(f"  user_features.csv         — {user_features.shape[0]:,} users x {user_features.shape[1]} features")
    print(f"  user_clusters.csv         — cluster assignment per user")
    print(f"  cluster_profiles.csv      — mean feature values per cluster")
    print(f"  cluster_elbow_silhouette.png")
    print(f"  cluster_profile_heatmap.png")


if __name__ == "__main__":
    main()
