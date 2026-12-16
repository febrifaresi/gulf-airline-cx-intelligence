# Gold build report

| table | rows | columns |
|---|---:|---:|
| `dim_airline` | 366 | 9 |
| `dim_city` | 1,288 | 7 |
| `dim_date` | 6,575 | 7 |
| `dim_cabin` | 5 | 2 |
| `dim_traveller` | 5 | 2 |
| `dim_aircraft` | 21 | 3 |
| `dim_aspect` | 6 | 4 |
| `fact_review` | 78,633 | 23 |
| `fact_aspect_rating` | 357,581 | 7 |
| `review_text` | 78,633 | 3 |

## Tests

| test                                                         | passed   |
|:-------------------------------------------------------------|:---------|
| fact_review grain: one row per silver review                 | pass     |
| fact_aspect_rating grain: one row per review x aspect        | pass     |
| fact_aspect_rating rows = non-null aspect ratings in silver  | pass     |
| every fact_review.airline_key exists in dim_airline          | pass     |
| every fact_review.cabin_key exists in dim_cabin              | pass     |
| every fact_review.traveller_key exists in dim_traveller      | pass     |
| every fact_review.aircraft_key exists in dim_aircraft        | pass     |
| every fact_review.origin_city_key exists in dim_city         | pass     |
| every fact_review.transit_city_key exists in dim_city        | pass     |
| every fact_review.destination_city_key exists in dim_city    | pass     |
| every fact_review.review_date_key exists in dim_date         | pass     |
| every fact_review.flown_month_key exists in dim_date         | pass     |
| every dimension has a unique key                             | pass     |
| no review lost its airline (airline_key 0 never used)        | pass     |
| city resolved for >95% of origins among reviews with a route | pass     |
| recommend count matches silver                               | pass     |
