"""
Movie Data Enrichment Pipeline
===============================
Phase 1: Match our catalog to MovieLens-25M (tag genome + IMDb/TMDb IDs)
Phase 2: TMDb API enrichment (cast, director, keywords, overview, ratings)
Phase 3: Feature engineering (PCA-reduced enriched vectors)

Usage:
    python data_enrichment.py          # run full pipeline
    python data_enrichment.py --match  # Phase 1 only
    python data_enrichment.py --tmdb   # Phase 2 only (requires Phase 1)
    python data_enrichment.py --build  # Phase 3 only (requires Phase 1+2)
"""
import os, sys, re, time, json, pickle, warnings
sys.stdout.reconfigure(line_buffering=True)
warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process as rfprocess

OUTPUT_DIR = "outputs"
ML25M_DIR = "ml-25m"

# ============================================================================
# PHASE 1: MOVIELENS-25M TITLE MATCHING
# ============================================================================

def _normalize_title(title):
    """Normalize a movie title for matching: lowercase, strip articles,
    remove punctuation, collapse whitespace."""
    if not isinstance(title, str):
        return ""
    t = title.lower().strip()
    t = re.sub(r"^(the|a|an)\s+", "", t)
    t = re.sub(r"\s*\(\d{4}\)\s*$", "", t)
    t = re.sub(r"[''`]", "", t)
    t = re.sub(r"[^\w\s]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def _extract_year_from_ml_title(title):
    """Extract year from MovieLens title format 'Movie Name (1999)'."""
    m = re.search(r"\((\d{4})\)\s*$", str(title))
    return int(m.group(1)) if m else None


def match_movielens(our_movies_df):
    """Match our movie catalog to MovieLens-25M by normalized title + year.

    Parameters
    ----------
    our_movies_df : DataFrame with columns [movie_id, title, release_year]

    Returns
    -------
    match_df : DataFrame with columns [movie_id, ml_movieId, tmdbId, imdbId,
               match_type, match_score]
    """
    print("\n[enrich] === PHASE 1: MovieLens-25M Title Matching ===", flush=True)

    ml_movies = pd.read_csv(os.path.join(ML25M_DIR, "movies.csv"))
    ml_links = pd.read_csv(os.path.join(ML25M_DIR, "links.csv"))
    ml = ml_movies.merge(ml_links, on="movieId", how="left")

    ml["year"] = ml["title"].apply(_extract_year_from_ml_title)
    ml["title_norm"] = ml["title"].apply(_normalize_title)
    print(f"[enrich] MovieLens catalog: {len(ml):,} movies", flush=True)

    our = our_movies_df[["movie_id", "title", "release_year"]].copy()
    our["title_norm"] = our["title"].apply(_normalize_title)
    our["year"] = our["release_year"].apply(
        lambda x: int(x) if pd.notna(x) and x > 0 else None)
    print(f"[enrich] Our catalog: {len(our):,} movies", flush=True)

    # Build ML lookup: (norm_title, year) -> row
    ml_by_title_year = {}
    ml_by_title_only = {}
    for _, row in ml.iterrows():
        key = (row["title_norm"], row["year"])
        if key not in ml_by_title_year:
            ml_by_title_year[key] = row
        if row["title_norm"] not in ml_by_title_only:
            ml_by_title_only[row["title_norm"]] = row

    # ML titles for fuzzy matching
    ml_titles_unique = list(set(ml["title_norm"].dropna()))

    results = []
    n_exact_ty = 0
    n_exact_t = 0
    n_fuzzy = 0
    n_miss = 0

    for _, movie in our.iterrows():
        mid = movie["movie_id"]
        tn = movie["title_norm"]
        yr = movie["year"]

        # Pass 1: exact match on (title, year)
        if yr and (tn, yr) in ml_by_title_year:
            ml_row = ml_by_title_year[(tn, yr)]
            results.append({
                "movie_id": mid, "ml_movieId": int(ml_row["movieId"]),
                "tmdbId": ml_row.get("tmdbId"), "imdbId": ml_row.get("imdbId"),
                "match_type": "exact_title_year", "match_score": 100,
            })
            n_exact_ty += 1
            continue

        # Pass 2: exact match on title only (year mismatch or missing)
        if tn in ml_by_title_only:
            ml_row = ml_by_title_only[tn]
            results.append({
                "movie_id": mid, "ml_movieId": int(ml_row["movieId"]),
                "tmdbId": ml_row.get("tmdbId"), "imdbId": ml_row.get("imdbId"),
                "match_type": "exact_title_only", "match_score": 95,
            })
            n_exact_t += 1
            continue

        # Pass 3: fuzzy match (threshold >= 85)
        if tn and len(tn) > 2:
            best = rfprocess.extractOne(
                tn, ml_titles_unique, scorer=fuzz.token_sort_ratio,
                score_cutoff=85)
            if best:
                matched_norm, score, _ = best
                ml_row = ml_by_title_only.get(matched_norm)
                if ml_row is not None:
                    # Year sanity: if both have years, they must be close
                    ml_yr = ml_row.get("year")
                    if yr and ml_yr and abs(yr - ml_yr) > 2:
                        pass  # skip if years differ by >2
                    else:
                        results.append({
                            "movie_id": mid,
                            "ml_movieId": int(ml_row["movieId"]),
                            "tmdbId": ml_row.get("tmdbId"),
                            "imdbId": ml_row.get("imdbId"),
                            "match_type": "fuzzy", "match_score": score,
                        })
                        n_fuzzy += 1
                        continue

        results.append({
            "movie_id": mid, "ml_movieId": None, "tmdbId": None,
            "imdbId": None, "match_type": "unmatched", "match_score": 0,
        })
        n_miss += 1

    match_df = pd.DataFrame(results)
    total = len(our)
    matched = total - n_miss
    print(f"\n[enrich] Matching results:", flush=True)
    print(f"  Exact (title+year): {n_exact_ty:,} ({n_exact_ty/total*100:.1f}%)")
    print(f"  Exact (title only): {n_exact_t:,} ({n_exact_t/total*100:.1f}%)")
    print(f"  Fuzzy (score>=85):  {n_fuzzy:,} ({n_fuzzy/total*100:.1f}%)")
    print(f"  Unmatched:          {n_miss:,} ({n_miss/total*100:.1f}%)")
    print(f"  TOTAL COVERAGE:     {matched:,}/{total:,} ({matched/total*100:.1f}%)",
          flush=True)

    match_df.to_csv(os.path.join(OUTPUT_DIR, "movielens_match.csv"), index=False)
    return match_df


# ============================================================================
# PHASE 2: TMDb API ENRICHMENT
# ============================================================================

TMDB_API_KEY = None  # set via environment or config
TMDB_BASE = "https://api.themoviedb.org/3"


def _get_tmdb_api_key():
    """Try to load TMDb API key from environment or config file."""
    key = os.environ.get("TMDB_API_KEY")
    if key:
        return key
    config_path = os.path.join(os.path.dirname(__file__), ".tmdb_key")
    if os.path.isfile(config_path):
        with open(config_path) as f:
            return f.read().strip()
    return None


def enrich_from_tmdb(match_df, our_movies_df, cache_path=None):
    """Fetch movie metadata from TMDb API for all matched movies.

    Uses tmdbId when available, falls back to title search.
    Caches results to avoid repeated API calls.

    Returns dict {movie_id: {cast, director, keywords, overview, vote_average, ...}}
    """
    import requests

    print("\n[enrich] === PHASE 2: TMDb API Enrichment ===", flush=True)

    api_key = _get_tmdb_api_key()
    if not api_key:
        print("[enrich] WARNING: No TMDb API key found. Set TMDB_API_KEY env var "
              "or create .tmdb_key file.", flush=True)
        print("[enrich] Skipping TMDb enrichment. Will use MovieLens data only.",
              flush=True)
        return {}

    if cache_path is None:
        cache_path = os.path.join(OUTPUT_DIR, "tmdb_enrichment.json")

    # Load existing cache
    cache = {}
    if os.path.isfile(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            cache = json.load(f)
        print(f"[enrich] Loaded {len(cache):,} cached TMDb entries", flush=True)

    # Build lookup: movie_id -> tmdbId
    title_lookup = dict(zip(our_movies_df["movie_id"], our_movies_df["title"]))
    year_lookup = dict(zip(our_movies_df["movie_id"],
                           our_movies_df["release_year"]))

    matched = match_df[match_df["match_type"] != "unmatched"].copy()
    todo = []
    for _, row in matched.iterrows():
        mid = row["movie_id"]
        if mid in cache:
            continue
        tmdb_id = row.get("tmdbId")
        todo.append((mid, tmdb_id, title_lookup.get(mid, ""),
                      year_lookup.get(mid)))

    # Also try unmatched movies via title search
    unmatched = match_df[match_df["match_type"] == "unmatched"]
    for _, row in unmatched.iterrows():
        mid = row["movie_id"]
        if mid in cache:
            continue
        todo.append((mid, None, title_lookup.get(mid, ""),
                      year_lookup.get(mid)))

    print(f"[enrich] {len(todo):,} movies to fetch from TMDb "
          f"(already cached: {len(cache):,})", flush=True)

    if not todo:
        return cache

    session = requests.Session()
    fetched = 0
    errors = 0
    t0 = time.time()
    save_every = 200

    for i, (mid, tmdb_id, title, year) in enumerate(todo):
        try:
            movie_data = None

            # Try by tmdbId first
            if pd.notna(tmdb_id) and tmdb_id:
                tmdb_id_int = int(float(tmdb_id))
                url = f"{TMDB_BASE}/movie/{tmdb_id_int}"
                resp = session.get(url, params={
                    "api_key": api_key,
                    "append_to_response": "credits,keywords"
                }, timeout=10)
                if resp.status_code == 200:
                    movie_data = resp.json()

            # Fallback: search by title
            if movie_data is None and title:
                params = {"api_key": api_key, "query": title}
                if pd.notna(year) and year and year > 0:
                    params["year"] = int(year)
                resp = session.get(f"{TMDB_BASE}/search/movie",
                                   params=params, timeout=10)
                if resp.status_code == 200:
                    results = resp.json().get("results", [])
                    if results:
                        best_id = results[0]["id"]
                        resp2 = session.get(
                            f"{TMDB_BASE}/movie/{best_id}",
                            params={
                                "api_key": api_key,
                                "append_to_response": "credits,keywords"
                            }, timeout=10)
                        if resp2.status_code == 200:
                            movie_data = resp2.json()

            if movie_data:
                credits = movie_data.get("credits", {})
                cast_list = credits.get("cast", [])[:5]
                crew = credits.get("crew", [])
                director = next(
                    (c["name"] for c in crew if c.get("job") == "Director"),
                    None)
                kw_data = movie_data.get("keywords", {})
                keywords = [k["name"] for k in kw_data.get("keywords", [])]

                cache[mid] = {
                    "tmdb_id": movie_data.get("id"),
                    "cast": [c["name"] for c in cast_list],
                    "director": director,
                    "keywords": keywords,
                    "overview": movie_data.get("overview", ""),
                    "vote_average": movie_data.get("vote_average", 0),
                    "vote_count": movie_data.get("vote_count", 0),
                    "runtime": movie_data.get("runtime"),
                    "original_language": movie_data.get("original_language"),
                    "production_companies": [
                        c["name"] for c in
                        movie_data.get("production_companies", [])[:3]
                    ],
                }
                fetched += 1
            else:
                cache[mid] = {"tmdb_id": None, "error": "not_found"}
                errors += 1

        except Exception as e:
            cache[mid] = {"tmdb_id": None, "error": str(e)}
            errors += 1

        if (i + 1) % save_every == 0:
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump(cache, f, ensure_ascii=False)
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed if elapsed > 0 else 0
            remaining = (len(todo) - i - 1) / rate if rate > 0 else 0
            print(f"  [{i+1}/{len(todo)}] fetched={fetched} errors={errors} "
                  f"({rate:.1f} req/s, ~{remaining/60:.0f}min left)", flush=True)

        if (i + 1) % 40 == 0:
            time.sleep(1.1)

    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False)

    elapsed = time.time() - t0
    print(f"\n[enrich] TMDb enrichment complete in {elapsed:.0f}s", flush=True)
    print(f"  Fetched: {fetched:,}, Errors: {errors:,}, "
          f"Total cached: {len(cache):,}", flush=True)

    return cache


# ============================================================================
# PHASE 3: FEATURE ENGINEERING
# ============================================================================

def build_enriched_features(our_movies_df, genre_matrix, match_df,
                            tmdb_cache, n_genome_components=50,
                            n_keyword_components=30,
                            n_cast_components=30):
    """Build enriched feature matrix combining genre, tag genome, TMDb metadata.

    Returns
    -------
    enriched_matrix : np.ndarray of shape (n_movies, n_features)
    feature_names : list of str
    movie_ids : list matching rows of enriched_matrix
    enrichment_stats : dict with coverage info
    """
    from sklearn.decomposition import PCA
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import StandardScaler

    print("\n[enrich] === PHASE 3: Feature Engineering ===", flush=True)

    movie_ids = list(genre_matrix.index)
    n_movies = len(movie_ids)
    mid_to_idx = {mid: i for i, mid in enumerate(movie_ids)}

    # --- Component 1: Genre binary (21-dim, always available) ---
    genre_mat = genre_matrix.values.astype(float)
    print(f"[enrich] Genre matrix: {genre_mat.shape}", flush=True)

    # --- Component 2: Tag genome (PCA-reduced) ---
    genome_mat = np.zeros((n_movies, n_genome_components))
    genome_coverage = 0

    ml_match = dict(zip(match_df["movie_id"], match_df["ml_movieId"]))
    matched_ml_ids = {int(v) for v in ml_match.values() if pd.notna(v)}

    genome_scores_path = os.path.join(ML25M_DIR, "genome-scores.csv")
    if os.path.isfile(genome_scores_path) and matched_ml_ids:
        print("[enrich] Loading tag genome scores (may take a moment)...",
              flush=True)
        genome_df = pd.read_csv(genome_scores_path)
        genome_tags = pd.read_csv(os.path.join(ML25M_DIR, "genome-tags.csv"))
        n_tags = len(genome_tags)
        print(f"[enrich] Genome: {len(genome_df):,} scores across "
              f"{n_tags} tags", flush=True)

        # Pivot to movie x tag matrix (only for our matched movies)
        genome_df = genome_df[genome_df["movieId"].isin(matched_ml_ids)]
        genome_pivot = genome_df.pivot(
            index="movieId", columns="tagId", values="relevance")
        genome_pivot = genome_pivot.fillna(0)

        # PCA
        actual_components = min(n_genome_components, genome_pivot.shape[1],
                                genome_pivot.shape[0])
        if actual_components > 1:
            pca = PCA(n_components=actual_components, random_state=42)
            genome_reduced = pca.fit_transform(genome_pivot.values)
            explained = pca.explained_variance_ratio_.sum()
            print(f"[enrich] Genome PCA: {genome_pivot.shape[1]} -> "
                  f"{actual_components} dims ({explained*100:.1f}% variance)",
                  flush=True)

            # Map back to our movie indices
            ml_id_to_genome_idx = {
                int(ml_id): i for i, ml_id
                in enumerate(genome_pivot.index)
            }
            for mid, ml_id in ml_match.items():
                if pd.notna(ml_id) and int(ml_id) in ml_id_to_genome_idx:
                    our_idx = mid_to_idx.get(mid)
                    g_idx = ml_id_to_genome_idx[int(ml_id)]
                    if our_idx is not None:
                        genome_mat[our_idx, :actual_components] = \
                            genome_reduced[g_idx]
                        genome_coverage += 1

            # Pad if fewer components than target
            if actual_components < n_genome_components:
                genome_mat = genome_mat[:, :actual_components]
                n_genome_components = actual_components

    print(f"[enrich] Genome coverage: {genome_coverage}/{n_movies} "
          f"({genome_coverage/n_movies*100:.1f}%)", flush=True)

    # --- Component 3: Keywords (TF-IDF + PCA) ---
    keyword_mat = np.zeros((n_movies, n_keyword_components))
    keyword_coverage = 0

    keyword_texts = []
    keyword_movie_indices = []
    for mid in movie_ids:
        if mid in tmdb_cache and "keywords" in tmdb_cache[mid]:
            kws = tmdb_cache[mid]["keywords"]
            if kws:
                keyword_texts.append(" ".join(kws))
                keyword_movie_indices.append(mid_to_idx[mid])
                keyword_coverage += 1

    if keyword_texts and len(keyword_texts) > n_keyword_components:
        tfidf = TfidfVectorizer(max_features=500, stop_words="english")
        kw_tfidf = tfidf.fit_transform(keyword_texts).toarray()
        actual_kw_components = min(n_keyword_components, kw_tfidf.shape[1],
                                   kw_tfidf.shape[0])
        if actual_kw_components > 1:
            pca_kw = PCA(n_components=actual_kw_components, random_state=42)
            kw_reduced = pca_kw.fit_transform(kw_tfidf)
            for i, row_idx in enumerate(keyword_movie_indices):
                keyword_mat[row_idx, :actual_kw_components] = kw_reduced[i]
            if actual_kw_components < n_keyword_components:
                keyword_mat = keyword_mat[:, :actual_kw_components]
                n_keyword_components = actual_kw_components

    print(f"[enrich] Keyword coverage: {keyword_coverage}/{n_movies} "
          f"({keyword_coverage/n_movies*100:.1f}%)", flush=True)

    # --- Component 4: Cast/Director (one-hot PCA) ---
    cast_mat = np.zeros((n_movies, n_cast_components))
    cast_coverage = 0

    # Count person frequencies across our catalog
    person_counts = {}
    for mid in movie_ids:
        if mid in tmdb_cache and "cast" in tmdb_cache[mid]:
            entry = tmdb_cache[mid]
            for person in entry.get("cast", []):
                person_counts[person] = person_counts.get(person, 0) + 1
            d = entry.get("director")
            if d:
                person_counts[d] = person_counts.get(d, 0) + 1

    top_persons = sorted(person_counts, key=person_counts.get, reverse=True)
    top_persons = top_persons[:200]
    person_to_col = {p: i for i, p in enumerate(top_persons)}

    if top_persons:
        cast_onehot = np.zeros((n_movies, len(top_persons)))
        for mid in movie_ids:
            if mid in tmdb_cache and "cast" in tmdb_cache[mid]:
                entry = tmdb_cache[mid]
                idx = mid_to_idx[mid]
                for person in entry.get("cast", []):
                    if person in person_to_col:
                        cast_onehot[idx, person_to_col[person]] = 1.0
                d = entry.get("director")
                if d and d in person_to_col:
                    cast_onehot[idx, person_to_col[d]] = 1.5
                if cast_onehot[idx].sum() > 0:
                    cast_coverage += 1

        actual_cast_components = min(n_cast_components, cast_onehot.shape[1],
                                     max(cast_coverage, 2))
        if actual_cast_components > 1 and cast_coverage > actual_cast_components:
            pca_cast = PCA(n_components=actual_cast_components, random_state=42)
            cast_reduced = pca_cast.fit_transform(cast_onehot)
            cast_mat = np.zeros((n_movies, actual_cast_components))
            cast_mat[:] = cast_reduced
            if actual_cast_components < n_cast_components:
                n_cast_components = actual_cast_components

    print(f"[enrich] Cast/Director coverage: {cast_coverage}/{n_movies} "
          f"({cast_coverage/n_movies*100:.1f}%)", flush=True)

    # --- Component 5: Quality signals (vote_average, vote_count, runtime) ---
    quality_mat = np.zeros((n_movies, 3))
    quality_coverage = 0

    for mid in movie_ids:
        if mid in tmdb_cache:
            entry = tmdb_cache[mid]
            idx = mid_to_idx[mid]
            va = entry.get("vote_average", 0)
            vc = entry.get("vote_count", 0)
            rt = entry.get("runtime")
            if va or vc:
                quality_mat[idx, 0] = va / 10.0  # normalize to 0-1
                quality_mat[idx, 1] = np.log1p(vc) / 15.0  # log-scale
                quality_mat[idx, 2] = (rt or 90) / 180.0  # normalize
                quality_coverage += 1

    print(f"[enrich] Quality coverage: {quality_coverage}/{n_movies} "
          f"({quality_coverage/n_movies*100:.1f}%)", flush=True)

    # --- Combine all components (skip empty ones) ---
    all_components = [
        ("genre", genre_mat),
        ("genome", genome_mat),
        ("keyword", keyword_mat),
        ("cast", cast_mat),
        ("quality", quality_mat),
    ]
    components = [(name, mat) for name, mat in all_components
                  if mat.any()]

    enriched = np.hstack([c[1] for c in components])

    feature_names = []
    for name, mat in components:
        for j in range(mat.shape[1]):
            feature_names.append(f"{name}_{j}")

    # Normalize each component block to similar scale
    scaler = StandardScaler()
    enriched_scaled = scaler.fit_transform(enriched)
    # Replace NaN from zero-variance columns
    enriched_scaled = np.nan_to_num(enriched_scaled, nan=0.0)

    total_dim = enriched_scaled.shape[1]
    print(f"\n[enrich] Final enriched matrix: {enriched_scaled.shape}", flush=True)
    print(f"  Genre: {genre_mat.shape[1]}d + "
          f"Genome: {genome_mat.shape[1]}d + "
          f"Keywords: {keyword_mat.shape[1]}d + "
          f"Cast: {cast_mat.shape[1]}d + "
          f"Quality: 3d = {total_dim}d total", flush=True)

    stats = {
        "n_movies": n_movies,
        "n_features": total_dim,
        "genome_coverage": genome_coverage,
        "keyword_coverage": keyword_coverage,
        "cast_coverage": cast_coverage,
        "quality_coverage": quality_coverage,
        "component_dims": {name: mat.shape[1] for name, mat in components},
    }

    # Save
    save_path = os.path.join(OUTPUT_DIR, "enriched_features.pkl")
    with open(save_path, "wb") as f:
        pickle.dump({
            "matrix": enriched_scaled,
            "feature_names": feature_names,
            "movie_ids": movie_ids,
            "scaler": scaler,
            "stats": stats,
        }, f)
    print(f"[enrich] Saved to {save_path}", flush=True)

    return enriched_scaled, feature_names, movie_ids, stats


def load_enriched_features(path=None):
    """Load pre-computed enriched features from disk."""
    if path is None:
        path = os.path.join(OUTPUT_DIR, "enriched_features.pkl")
    if not os.path.isfile(path):
        return None
    with open(path, "rb") as f:
        data = pickle.load(f)
    return data


# ============================================================================
# TMDB-FREE FALLBACK: QUALITY FROM MOVIELENS RATINGS
# ============================================================================

def build_ml_quality_scores(match_df):
    """Use MovieLens ratings as a quality proxy when TMDb is unavailable.

    Reads ml-25m/ratings.csv (if present) and computes mean rating + count
    for each matched movie.
    """
    ratings_path = os.path.join(ML25M_DIR, "ratings.csv")
    if not os.path.isfile(ratings_path):
        print("[enrich] No ML ratings.csv found, skipping ML quality scores",
              flush=True)
        return {}

    print("[enrich] Computing quality scores from MovieLens ratings...",
          flush=True)
    ml_match = dict(zip(match_df["movie_id"], match_df["ml_movieId"]))
    matched_ml_ids = {int(v) for v in ml_match.values() if pd.notna(v)}

    # Read ratings in chunks to manage memory
    agg = {}
    for chunk in pd.read_csv(ratings_path, chunksize=1_000_000,
                             usecols=["movieId", "rating"]):
        chunk = chunk[chunk["movieId"].isin(matched_ml_ids)]
        for ml_id, grp in chunk.groupby("movieId"):
            if ml_id not in agg:
                agg[ml_id] = {"sum": 0, "count": 0}
            agg[ml_id]["sum"] += grp["rating"].sum()
            agg[ml_id]["count"] += len(grp)

    # Map back to our movie_ids
    ml_to_our = {}
    for mid, ml_id in ml_match.items():
        if pd.notna(ml_id):
            ml_to_our[int(ml_id)] = mid

    quality = {}
    for ml_id, stats in agg.items():
        mid = ml_to_our.get(ml_id)
        if mid and stats["count"] > 0:
            quality[mid] = {
                "ml_vote_average": stats["sum"] / stats["count"],
                "ml_vote_count": stats["count"],
            }

    print(f"[enrich] ML quality scores for {len(quality):,} movies", flush=True)
    return quality


# ============================================================================
# MAIN PIPELINE
# ============================================================================

def run_full_pipeline(our_movies_df, genre_matrix):
    """Run the complete enrichment pipeline.

    Returns enriched_matrix, feature_names, movie_ids, stats
    """
    # Phase 1: MovieLens matching
    match_df = match_movielens(our_movies_df)

    # Phase 2: TMDb API
    tmdb_cache = enrich_from_tmdb(match_df, our_movies_df)

    # If no TMDb data, try ML quality scores as fallback for quality component
    if not tmdb_cache or all(v.get("error") for v in tmdb_cache.values()):
        print("[enrich] No TMDb data available. Using MovieLens-only features.",
              flush=True)
        ml_quality = build_ml_quality_scores(match_df)
        for mid, q in ml_quality.items():
            if mid not in tmdb_cache:
                tmdb_cache[mid] = {}
            tmdb_cache[mid]["vote_average"] = q["ml_vote_average"]
            tmdb_cache[mid]["vote_count"] = q["ml_vote_count"]

    # Phase 3: Feature engineering
    enriched, names, mids, stats = build_enriched_features(
        our_movies_df, genre_matrix, match_df, tmdb_cache)

    return enriched, names, mids, stats


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--match", action="store_true",
                        help="Phase 1 only: MovieLens matching")
    parser.add_argument("--tmdb", action="store_true",
                        help="Phase 2 only: TMDb enrichment")
    parser.add_argument("--build", action="store_true",
                        help="Phase 3 only: feature engineering")
    args = parser.parse_args()

    # Load our movie catalog
    print("[enrich] Loading our movie catalog...", flush=True)
    df = pd.read_csv("outputs/cleaned_data.csv",
                      usecols=["movie_id", "title", "genres", "release_year"])
    movie_info = df.groupby("movie_id").agg(
        title=("title", "first"),
        genres=("genres", "first"),
        release_year=("release_year", "first"),
    ).reset_index()

    from recommendation_engine import ALL_GENRES
    genre_matrix = pd.DataFrame(0, index=movie_info["movie_id"],
                                 columns=ALL_GENRES)
    for _, row in movie_info.iterrows():
        if pd.notna(row["genres"]):
            for g in str(row["genres"]).split(", "):
                if g in ALL_GENRES:
                    genre_matrix.loc[row["movie_id"], g] = 1

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if args.match:
        match_movielens(movie_info)
    elif args.tmdb:
        match_df = pd.read_csv(os.path.join(OUTPUT_DIR, "movielens_match.csv"))
        enrich_from_tmdb(match_df, movie_info)
    elif args.build:
        match_df = pd.read_csv(os.path.join(OUTPUT_DIR, "movielens_match.csv"))
        cache_path = os.path.join(OUTPUT_DIR, "tmdb_enrichment.json")
        tmdb_cache = {}
        if os.path.isfile(cache_path):
            with open(cache_path) as f:
                tmdb_cache = json.load(f)
        build_enriched_features(movie_info, genre_matrix, match_df, tmdb_cache)
    else:
        run_full_pipeline(movie_info, genre_matrix)
