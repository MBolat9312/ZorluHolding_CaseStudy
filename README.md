# Zorlu Teknoloji — Data Science Case Study

VOD clickstream analysis for a UK movies dataset: user segmentation, recommendation engine, content forecasting, genre combination analysis, and a Lean Canvas for TV viewing data monetisation.

## Repository Structure

```
├── run_pipeline.py                 # Main pipeline: clean → features → cluster → recommend
├── data_cleaning.py                # Stage 1: raw CSV cleaning and validation
├── feature_engineering.py          # Stage 2: per-user feature matrix (59 features)
├── user_clustering.py              # Stage 3: two-tier engagement + preference clustering
├── recommendation_engine.py        # Stage 4: hybrid three-tier recommendation engine
│
├── sentiment_inference.py          # Implicit sentiment (LIKED / NEUTRAL / DISLIKED)
├── advanced_analysis.py            # Churn/retention, lifecycle decay, LTV
├── content_forecast.py             # Monthly forecasting (SARIMA, Holt-Winters, Prophet)
├── content_forecast_weekly.py      # Weekly forecasting (XGBoost, Ridge, Prophet)
├── genre_association.py            # Genre co-occurrence and association rules
├── genre_combo_analysis.py         # 2- and 3-genre combination full analysis stack
├── duration_analysis.py            # Duration distribution analysis
├── return_analysis.py              # Return-to-finish analysis
├── analyze_viewing.py              # Basic viewing statistics
│
├── recommendation_lenskit.py       # LensKit algorithm benchmarking
├── ablation_study.py               # Signal ablation study
├── ablation_v2.py                  # Structural recommendation fixes
├── catalog_aware_eval.py           # Catalog-aware evaluation
├── bottom_up_analysis.py           # Per-user recommendation analysis
├── data_enrichment.py              # MovieLens-25M + TMDb enrichment
├── enrich_profiles.py              # Cluster profile enrichment
│
├── _sequential_browsing_analysis.py    # Browsing pattern analysis by cluster
├── _browsing_funnel_analysis.py        # Within-session bounce patterns
├── _browsing_recency_analysis.py       # Content recency vs bounce analysis
├── _clicks_to_hit_analysis.py          # Clicks-to-hit analysis
├── _catalog_reduction_analysis.py      # Catalog concentration analysis
├── _cold_start_cohort_analysis.py      # Cold-start cohort analysis
├── _grid_search.py                     # Parameter optimisation grid search
├── _regen_heatmaps.py                  # Heatmap regeneration with improved readability
├── _download_ml25m.py                  # MovieLens-25M dataset downloader
│
├── _generate_diagrams.py           # Lean Canvas diagram generation
├── _generate_analysis_diagrams.py  # Pipeline overview diagrams
├── _generate_overview_diagrams.py  # Document structure diagrams
├── _md_to_pdf.py                   # Markdown → PDF conversion
│
├── 01_data_discovery.md            # Task 1 — data exploration writeup
├── 02_analysis.md                  # Task 1 — full analysis, executive summary, investment guidance
├── 03_lean_canvas.md               # Task 2 — Lean Canvas for TV data monetisation
├── 04_presentation.md              # Task 1.2 — investment board presentation content
│
├── requirements.txt
├── .gitignore
└── outputs/                        # All generated CSVs and PNGs (see below)
```

## Prerequisites

- **Python 3.10+**
- The raw dataset file `vodclickstream_uk_movies_03.csv` placed in the project root (not included in the repository due to size — obtain from the case study materials)

## Setup

```bash
# Clone the repository
git clone <repo-url>
cd "Zorlu Business Case"

# Create a virtual environment (recommended)
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Running the Analysis

### Core Pipeline (Stages 1–4)

```bash
python run_pipeline.py
```

This runs data cleaning → feature engineering → user clustering → recommendation engine evaluation in sequence. All outputs are saved to `outputs/`.

### Additional Analysis Scripts

After the core pipeline completes, run the following in any order:

```bash
python sentiment_inference.py          # Implicit sentiment classification
python advanced_analysis.py            # Churn/retention, lifecycle decay, LTV
python content_forecast.py             # Monthly genre-level forecasting
python content_forecast_weekly.py      # Weekly forecasting with ML models
python genre_association.py            # Genre co-occurrence and association rules
python genre_combo_analysis.py         # 2- and 3-genre combination analysis
python duration_analysis.py            # Duration distribution
python return_analysis.py              # Return-to-finish rates
```

### Supplementary Analyses

```bash
python recommendation_lenskit.py       # LensKit algorithm comparison
python ablation_study.py               # Signal ablation
python ablation_v2.py                  # Structural recommendation fixes
python catalog_aware_eval.py           # Catalog-aware evaluation
python bottom_up_analysis.py           # Per-user recommendation analysis
```

### Data Enrichment (optional, requires internet)

```bash
python _download_ml25m.py              # Downloads MovieLens-25M (~400MB)
python data_enrichment.py              # Matches and enriches with TMDb metadata
```

### Diagram and PDF Generation

```bash
python _generate_diagrams.py           # Lean Canvas diagrams
python _generate_analysis_diagrams.py  # Pipeline overview diagrams
python _generate_overview_diagrams.py  # Document structure diagrams
python _regen_heatmaps.py              # Heatmaps with improved readability
python _md_to_pdf.py                   # Convert all .md files to PDF
```

## Outputs

All generated files go into `outputs/`. Key outputs include:

| File | Description |
|------|-------------|
| `cleaned_data.csv` | Cleaned dataset (671K → filtered rows) |
| `user_features.csv` | 154K users × 59 features |
| `user_clusters.csv` | Cluster label per user |
| `recommendation_eval.csv` | Hit Rate, NDCG, Coverage, Diversity |
| `content_forecast.csv` | Monthly genre forecasts |
| `weekly_forecast_q3.csv` | Q3 2019 weekly forecast |
| `combo_investment_scorecard.csv` | Genre combination investment scorecard |
| `*.png` | Charts and diagrams referenced in the markdown documents |

## Documentation

| Document | Contents |
|----------|----------|
| `01_data_discovery.md` | Exploratory data analysis and dataset overview |
| `02_analysis.md` | Full analysis: clustering, recommendation, forecasting, genre combinations, executive summary, investment guidance |
| `03_lean_canvas.md` | Lean Canvas for TV viewing data monetisation (Task 2) |
| `04_presentation.md` | Investment board presentation storyline and content |
