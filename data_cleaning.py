"""
Data Cleaning Module
--------------------
Loads the raw VOD clickstream CSV and produces a cleaned DataFrame.

Steps:
  1. Drop the unnamed index column
  2. Parse datetime
  3. Remove negative-duration rows
  4. Cap extreme duration outliers
  5. Add a binary 'watched' flag (engaged vs. bounced)
  6. Clean release_date
"""

import pandas as pd
import numpy as np

RAW_PATH = r"vodclickstream_uk_movies_03.csv"

DURATION_CAP_SECONDS = 14_400  # 4 hours — generous upper bound for a single movie session
WATCH_THRESHOLD_SECONDS = 60   # >=60 s to count as "actually watched"


def load_raw(path: str = RAW_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "Unnamed: 0" in df.columns:
        df.drop(columns=["Unnamed: 0"], inplace=True)
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # --- datetime ---
    df["datetime"] = pd.to_datetime(df["datetime"])

    # --- remove negative durations ---
    n_neg = (df["duration"] < 0).sum()
    df = df[df["duration"] >= 0].reset_index(drop=True)
    print(f"[clean] Removed {n_neg} rows with negative duration")

    # --- cap extreme outliers ---
    n_capped = (df["duration"] > DURATION_CAP_SECONDS).sum()
    df["duration_raw"] = df["duration"]
    df["duration"] = df["duration"].clip(upper=DURATION_CAP_SECONDS)
    print(f"[clean] Capped {n_capped} rows above {DURATION_CAP_SECONDS}s ({DURATION_CAP_SECONDS/3600:.0f}h)")

    # --- watched flag ---
    df["watched"] = (df["duration"] >= WATCH_THRESHOLD_SECONDS).astype(int)

    # --- duration in minutes (convenience) ---
    df["duration_min"] = df["duration"] / 60

    # --- release_date ---
    df["release_date_clean"] = pd.to_datetime(
        df["release_date"], errors="coerce"
    )
    df["release_year"] = df["release_date_clean"].dt.year

    # --- temporal features from click datetime ---
    df["click_date"] = df["datetime"].dt.date
    df["click_month"] = df["datetime"].dt.to_period("M")
    df["click_hour"] = df["datetime"].dt.hour
    df["click_dow"] = df["datetime"].dt.dayofweek  # 0=Mon, 6=Sun
    df["is_weekend"] = df["click_dow"].isin([5, 6]).astype(int)

    # --- content age at time of click (years) ---
    df["content_age_years"] = (
        (df["datetime"] - df["release_date_clean"]).dt.days / 365.25
    )

    # --- exploded genres list (kept as a column for convenience) ---
    df["genre_list"] = df["genres"].str.split(", ")

    print(f"[clean] Final shape: {df.shape}")
    return df


def run(path: str = RAW_PATH) -> pd.DataFrame:
    raw = load_raw(path)
    return clean(raw)


if __name__ == "__main__":
    df = run()
    print("\nCleaned data sample:")
    print(df.head(3).to_string())
    print(f"\nwatched distribution:\n{df['watched'].value_counts()}")
