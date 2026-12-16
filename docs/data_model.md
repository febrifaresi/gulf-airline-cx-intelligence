# Data model

Medallion layout (bronze → silver → gold) with a star schema in gold.

## Sources

| Source | What | Span | Access |
|---|---|---|---|
| `github_skytrax` | Skytrax reviews: airline (41,396), airport (17,721), lounge (2,264), seat (1,258) | 2002 – Aug 2015 | github.com/quankiquanki/skytrax-reviews-dataset |
| `kaggle_skytrax` | Skytrax airline reviews, 65,947 reviews across 81 airlines (Excel with a blank row after every review) | Aug 2002 – Jun 2019 | kaggle.com/datasets/efehandanisman/skytrax-airline-reviews (manual download) |
| `openflights` | Airline names → IATA codes (`airlines.dat`) | reference | github.com/jpatokal/openflights |
| `ourairports` | Airport master data (IATA, city, country, lat/lon) | current | github.com/davidmegginson/ourairports-data, public domain |

**How the two Skytrax sources relate.** For the peer airlines the Kaggle file is close to a superset of the GitHub file: Emirates has 691 GitHub reviews up to Aug 2015 and 673 Kaggle reviews in the same window, and they match on author + date. So Kaggle is the primary source for airline reviews (2013–2019 for the peer set, with much better route and traveller-type coverage). GitHub adds older reviews, 362 airlines instead of 81, and the lounge, airport and seat tables. Silver must deduplicate across the two.

**Time window.** No review is later than June 2019, so the project is framed as a pre-pandemic 2013–2019 baseline. There is no COVID comparison.

Raw review text is scraped from airlinequality.com. It is kept local (`data/` is git-ignored) and only derived aggregates are published.

## Bronze
Files exactly as received, every column a string, plus lineage columns `_source`, `_source_file`, `_ingested_at`, `_row_hash`. One Parquet per source table.

## Silver
`data/silver/reviews.parquet`: 78,633 reviews, one row per unique review, key `review_id`. Build details and numbers: `reports/silver_build_report.md`.

One conformed review schema across both Skytrax sources:
- airline names normalised and mapped to IATA codes
- `route` split into origin → transit → destination, matched to OurAirports
- dates parsed; impossible dates flagged
- rating `0` treated as "not rated" (null), not as a score; `wifi` dropped (1% filled)
- verification label moved out of the review text into `verified`
- encoding repaired (28k Kaggle reviews contain mojibake such as `â€™`)
- blank spacer rows dropped (65,948 in the Kaggle Excel)
- duplicates removed within a source (same airline + same text) and across sources (same text, or same author + date with ≥80% similar text); the Kaggle copy is kept and enriched with GitHub `author_country`
- 13 data tests; the build stops if any fails
- cabin class and traveller type normalised to fixed vocabularies

## Gold (star schema)
Built by `src/gold_model.py`; row counts and the 16 tests in `reports/gold_build_report.md`.

**Conventions**: integer surrogate keys; key `0` is the *Unknown* member of every dimension, so no fact foreign key is ever null. Reference attributes (alliance, hub, low-cost flag) are as of 2019, the end of the data.

**Facts**
- `fact_review` (78,633 rows, grain: one review): keys to every dimension, `has_route`, `is_connecting`, `verified`, `source`, overall rating, 6 aspect ratings, `recommended`, `review_words`
- `fact_aspect_rating` (357,581 rows, grain: review × aspect): long format for the dashboard
- `review_text` (grain: review): title and text, kept apart so the BI model stays light
- `fact_aspect_sentiment` (310,923 rows, grain: review × text aspect): mentions, mean and minimum sentence sentiment from the domain model, polarity, `is_negative`, VADER score for comparison. Built by `src/text_aspects.py`.
- planned: `fact_model_score` (predicted probability, SHAP drivers, segment), `fact_lounge_review` / `fact_airport_review` (ground module)

**Dimensions**
- `dim_airline` (366): IATA, country, alliance, `hub_city`, `is_gulf_carrier`, `is_low_cost`, `peer_group` (Hub peers = EK, EY, QR, TK, SQ; Other Gulf; Other)
- `dim_city` (1,288): city, country, region (Middle East split out of Asia), lat/lon. One dimension in three roles: origin, transit, destination. City level, not airport level, because most reviews name a city ("London"), not an airport.
- `dim_date` (daily, 2002–2019): year, quarter, month, year_month. `flown_month_key` points at the first day of the month.
- `dim_text_aspect` (16): text aspect, label, journey stage, `in_skytrax_form` (false for delays, connections, baggage, check-in, customer service and other topics the rating form does not ask about)
- `dim_cabin`, `dim_traveller`, `dim_aircraft` (20 families, widebody / narrowbody), `dim_aspect` (6 aspects with journey stage)

**Design notes**
- `peer_group` makes the Emirates / Etihad / Qatar / Turkish / Singapore benchmark a single filter.
- `transit_city_key` + `hub_city` answer the hub question: are passengers connecting through DXB/AUH treated differently?
- No COVID dimension: the data ends in June 2019.
