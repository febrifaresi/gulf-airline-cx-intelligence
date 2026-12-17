# Gulf Airline CX Intelligence

What drives passengers to recommend an airline, and where do Emirates and Etihad win or lose against their peers (Qatar Airways, Turkish Airlines, Singapore Airlines) by cabin class?

An end-to-end data science project: raw public review data → cleaned data model → machine learning and LLM text analysis → business recommendations, delivered as a dashboard and an executive deck.

> Status: **complete**. Data pipeline (bronze → silver → gold, 29 data tests), EDA, driver model, text analysis, Streamlit dashboard and presentation deck.

**Live dashboard:** [gulf-airline-cx.streamlit.app](https://gulf-airline-cx.streamlit.app) · see [`dashboard/README.md`](dashboard/README.md)

**Presentation:** [`deck/Gulf Airline CX Intelligence.pdf`](<deck/Gulf Airline CX Intelligence.pdf>) (15 slides) · see [`deck/README.md`](deck/README.md)

**Start here:** the four notebooks in [`notebooks/`](notebooks/) tell the story with code and output: `01_data_pipeline`, `02_eda`, `03_driver_model`, `04_text_analysis`.

## Key findings
Full write-ups: [`reports/eda_findings.md`](reports/eda_findings.md), [`reports/model_card.md`](reports/model_card.md), [`reports/text_findings.md`](reports/text_findings.md).

1. **Qatar and Singapore pulled away; Emirates slid to the platform average; Etihad sits below it.** Measured against the platform-wide recommend rate for the same year, because that rate itself fell from 53% to 31% between 2014 and 2019.
2. **Emirates leads on the aspect that matters least.** It has the best inflight entertainment in the peer set, but trails most on cabin staff service (−1.06 vs Qatar) and ground service (−0.88 vs Singapore), two of the aspects most strongly linked to recommending.
3. **Connecting through the hub costs recommenders**: −11 pp via Dubai and Abu Dhabi, −21 pp via Istanbul, −5 pp (not significant) via Doha. Controlling for airline, cabin and traveller type it is still −9 pp; about half of it shows up in worse service ratings.
4. **Driver model** (LightGBM + SHAP, AUC 0.98 on unseen years): ground service and cabin staff service drive recommendation; entertainment matters least. Cabin staff explains 42% of the Emirates–Qatar gap and ground service 32%. Rating Emirates' cabin staff like Qatar's is worth about +9 pp of recommenders. See [`reports/model_card.md`](reports/model_card.md).
5. **Text shows what the rating form misses.** Emirates and Etihad draw two to three times Qatar's rate of complaints about customer service and baggage. Connecting passengers complain most about disruption recovery (transfer, refunds, delays, baggage), and those complaints explain about 45% of the hub penalty the ratings left unexplained. Sentiment by a domain model validated on an LLM-annotated sample (79% vs 56% for an off-the-shelf lexicon). See [`reports/text_findings.md`](reports/text_findings.md).

![Recommend rate vs platform](reports/figures/01_recommend_vs_platform.png)
![Aspect gaps](reports/figures/02_aspect_gaps.png)
![Hub connection penalty](reports/figures/03_hub_connection_penalty.png)
![Gap decomposition](reports/figures/08_gap_EK_vs_QR.png)
![What-if](reports/figures/10_what_if_match_best_peer.png)
![Text complaints](reports/figures/12_text_complaints_heatmap.png)

## Business questions
1. Which service aspects have the most influence on whether a passenger recommends the airline?
2. How do Emirates and Etihad compare with peers on each aspect, by cabin class and traveller type?
3. What do passengers complain about that numeric ratings do not capture?
4. Is the experience of passengers connecting through the Dubai (DXB) and Abu Dhabi (AUH) hubs different?
5. Which improvements would move the recommend rate the most?

## Data
See [`docs/data_model.md`](docs/data_model.md) for sources, layers and the star schema.

## Project structure
```
data/        local only (git-ignored): raw, bronze, silver, gold
  raw/       source files as downloaded
  bronze/    raw files as Parquet + lineage columns
  silver/    cleaned, conformed review table
  gold/      star schema for dashboard and ML
src/         pipeline code (ingest, clean, model)
notebooks/   EDA and modelling narrative
reports/     data-quality and model reports
docs/        data model and methodology
models/      trained models and feature list
dashboard/   Streamlit app + its small, text-free data
deck/        presentation PDF + slide source
```

## Pipeline
| Step | Script | Output |
|---|---|---|
| 1. Bronze ingest | `src/ingest_bronze.py` | `data/bronze/*.parquet` |
| 2. Data-quality profile | `src/profile_bronze.py` | `reports/data_quality_bronze.md` |
| 3. Silver cleaning (schema, encoding, routes, dedup, tests) | `src/silver_reviews.py` | `data/silver/reviews.parquet`, `reports/silver_build_report.md` |
| 4. Gold star schema (7 dims, 2 facts, 16 tests) | `src/gold_model.py` | `data/gold/*.parquet`, `reports/gold_build_report.md` |
| 5. EDA | `src/eda.py` | `reports/eda_findings.md`, `reports/figures/` |
| 6. Driver model (logistic vs LightGBM, SHAP, what-ifs, hub test) | `src/driver_model.py` | `reports/model_card.md`, `reports/model_results.md`, `models/` |
| Notebooks (executed) | `src/build_notebooks.py` | `notebooks/01-04` |
| 7. Text aspects + domain sentiment model, validated on LLM-annotated samples | `src/text_aspects.py` | `data/gold/fact_aspect_sentiment.parquet`, `models/sentiment_tfidf_lr.joblib` |
| 8. Text analysis (complaints, hub penalty with text) | `src/text_analysis.py` | `reports/text_findings.md`, `reports/text_results.md` |
| Optional LLM extractor (not run: no API key in build) | `src/llm_aspects.py` | `fact_aspect_sentiment_llm.parquet` |
| 9. Dashboard export (text-free tables) | `src/export_dashboard_data.py` | `dashboard/data/` |
| 10. Streamlit dashboard (5 pages, filters) | `dashboard/app.py` | live link above |
| 11. Presentation deck (15 slides) | `deck/` | PDF + slide source |

## How to run
```bash
pip install -r requirements.txt
python src/ingest_bronze.py
python src/profile_bronze.py
python src/silver_reviews.py   # fails loudly if any data test fails
python src/gold_model.py
python src/eda.py
python src/driver_model.py
python src/text_aspects.py      # ~7 min: trains the sentiment model, tags every sentence
python src/text_analysis.py
python src/build_notebooks.py   # re-executes the notebooks
python src/export_dashboard_data.py
streamlit run dashboard/app.py
```
Put the Kaggle file (`capstone_airline_reviews3.xlsx`) in `data/raw/kaggle_skytrax/` before running. GitHub, OurAirports and OpenFlights (`airlines.dat`, for IATA codes) files go in their own folders under `data/raw/`.

## Attribution
Review data is scraped from AirlineQuality.com (Skytrax) by the dataset authors credited in `docs/data_model.md`. This project is for non-commercial portfolio use. Raw review text is not redistributed.
