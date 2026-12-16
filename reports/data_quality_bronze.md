# Data quality report: bronze layer

_Generated 16 Dec 2026 by `src/profile_bronze.py`._

## `github_skytrax__airline`

41,396 rows x 20 columns

| column                        |   null_% |   distinct | example                                  |
|:------------------------------|---------:|-----------:|:-----------------------------------------|
| airline_name                  |      0   |        362 | adria-airways                            |
| link                          |      0   |        362 | /airline-reviews/adria-airways           |
| title                         |      0   |        362 | Adria Airways customer review            |
| author                        |      0   |      29652 | D Ito                                    |
| author_country                |      3.8 |        158 | Germany                                  |
| date                          |      0   |       2368 | 2015-04-10                               |
| content                       |      0   |      41362 | Outbound flight FRA/PRN A319. 2 hours 10 |
| aircraft                      |     96.9 |        363 | A321                                     |
| type_traveller                |     94.3 |          4 | FamilyLeisure                            |
| cabin_flown                   |      6.9 |          4 | Economy                                  |
| route                         |     94.3 |       2208 | Athens to Larnaca                        |
| overall_rating                |     11   |         10 | 7.0                                      |
| seat_comfort_rating           |     18.6 |          6 | 4.0                                      |
| cabin_staff_rating            |     18.6 |          6 | 4.0                                      |
| food_beverages_rating         |     19.6 |          6 | 4.0                                      |
| inflight_entertainment_rating |     24.8 |          6 | 0.0                                      |
| ground_service_rating         |     94.7 |          5 | 3.0                                      |
| wifi_connectivity_rating      |     98.6 |          5 | 2.0                                      |
| value_money_rating            |      4   |          6 | 4.0                                      |
| recommended                   |      0   |          2 | 1                                        |

**Checks**

- Review date: 1 unparseable or out of range (valid span 2002-01-06 to 2015-08-02)
- `seat_comfort_rating`: 0 outside 0-5, 696 zeros (zero likely means 'not rated', not a real score)
- `cabin_staff_rating`: 0 outside 0-5, 481 zeros (zero likely means 'not rated', not a real score)
- `food_beverages_rating`: 0 outside 0-5, 2,669 zeros (zero likely means 'not rated', not a real score)
- `inflight_entertainment_rating`: 0 outside 0-5, 4,876 zeros (zero likely means 'not rated', not a real score)
- `value_money_rating`: 0 outside 0-5, 614 zeros (zero likely means 'not rated', not a real score)
- Duplicates on natural key (airline_name, author, date, title): 600
- Same review text posted twice for the same airline: 23
- Text with broken encoding (mojibake such as `â€™` for an apostrophe): 1
- `recommended` values: {'1': 22098, '0': 19298}

**Peer airline coverage**

| airline_name       |   reviews |   first |   last |
|:-------------------|----------:|--------:|-------:|
| emirates           |       691 |    2013 |   2015 |
| etihad-airways     |       515 |    2013 |   2015 |
| turkish-airlines   |       498 |    2013 |   2015 |
| qatar-airways      |       492 |    2013 |   2015 |
| singapore-airlines |       432 |    2013 |   2015 |
| flydubai           |        58 |    2010 |   2015 |

## `github_skytrax__airport`

17,721 rows x 20 columns

| column                      |   null_% |   distinct | example                                 |
|:----------------------------|---------:|-----------:|:----------------------------------------|
| airport_name                |      0   |        741 | aalborg-airport                         |
| link                        |      0   |        741 | /airport-reviews/aalborg-airport        |
| title                       |      0   |        741 | Aalborg Airport customer review         |
| author                      |      0   |      11834 | Klaus Malling                           |
| author_country              |     27.9 |        116 | Denmark                                 |
| date                        |      0   |       2375 | 2014-02-11                              |
| content                     |      0   |      17697 | A small very effective airport with few |
| experience_airport          |     96.3 |          4 | Arrival and Departure                   |
| date_visit                  |     96.7 |        116 | 21-06-2015                              |
| type_traveller              |     96.4 |          4 | Business                                |
| overall_rating              |     22.1 |         10 | 9.0                                     |
| queuing_rating              |     27.7 |          6 | 5.0                                     |
| terminal_cleanliness_rating |     27.7 |          6 | 5.0                                     |
| terminal_seating_rating     |     96.7 |          6 | 1.0                                     |
| terminal_signs_rating       |     99.8 |          5 | 1.0                                     |
| food_beverages_rating       |     96.4 |          6 | 2.0                                     |
| airport_shopping_rating     |     28.5 |          6 | 4.0                                     |
| wifi_connectivity_rating    |     97.7 |          6 | 2.0                                     |
| airport_staff_rating        |     99.9 |          4 | 1.0                                     |
| recommended                 |      0   |          2 | 1                                       |

**Checks**

- Review date: 0 unparseable or out of range (valid span 2002-07-30 to 2015-08-01)
- `queuing_rating`: 0 outside 0-5, 216 zeros (zero likely means 'not rated', not a real score)
- `terminal_cleanliness_rating`: 0 outside 0-5, 256 zeros (zero likely means 'not rated', not a real score)
- `terminal_seating_rating`: 0 outside 0-5, 3 zeros (zero likely means 'not rated', not a real score)
- `food_beverages_rating`: 0 outside 0-5, 95 zeros (zero likely means 'not rated', not a real score)
- `airport_shopping_rating`: 0 outside 0-5, 410 zeros (zero likely means 'not rated', not a real score)
- `wifi_connectivity_rating`: 0 outside 0-5, 26 zeros (zero likely means 'not rated', not a real score)
- Duplicates on natural key (airport_name, author, date, title): 22
- Same review text posted twice for the same airport: 13
- Text with broken encoding (mojibake such as `â€™` for an apostrophe): 8
- `recommended` values: {'0': 13801, '1': 3920}

## `github_skytrax__lounge`

2,264 rows x 21 columns

| column                   |   null_% |   distinct | example                                  |
|:-------------------------|---------:|-----------:|:-----------------------------------------|
| airline_name             |      0   |         97 | adria-airways                            |
| link                     |      0   |         97 | /lounge-reviews/adria-airways            |
| title                    |      0   |       1351 | Adria Airways Business Class Lounge      |
| author                   |      0   |       1598 | R Deu                                    |
| author_country           |     21.2 |         68 | Spain                                    |
| date                     |      0   |        410 | 2014-03-09                               |
| content                  |      0   |       2261 | There are 2 separate areas with arm chai |
| lounge_name              |      0.1 |        793 | ADRIA AIRWAYS BUSINESS CLASS LOUNGE REVI |
| airport                  |      4.2 |        201 | Larnaca Airport                          |
| lounge_type              |     13.3 |          4 | Business Class                           |
| date_visit               |     95.6 |         56 | 13-03-2015                               |
| type_traveller           |     94.7 |          4 | Solo Leisure                             |
| overall_rating           |      0.2 |         10 | 3.0                                      |
| comfort_rating           |      0   |          6 | 3                                        |
| cleanliness_rating       |      0   |          6 | 4                                        |
| bar_beverages_rating     |      0.2 |          6 | 3.0                                      |
| catering_rating          |      0.1 |          6 | 3.0                                      |
| washrooms_rating         |      1.1 |          6 | 3.0                                      |
| wifi_connectivity_rating |      0.5 |          6 | 2.0                                      |
| staff_service_rating     |      0.4 |          6 | 2.0                                      |
| recommended              |      0   |          2 | 1                                        |

**Checks**

- Review date: 0 unparseable or out of range (valid span 2006-05-09 to 2015-08-02)
- `comfort_rating`: 0 outside 0-5, 8 zeros (zero likely means 'not rated', not a real score)
- `cleanliness_rating`: 0 outside 0-5, 8 zeros (zero likely means 'not rated', not a real score)
- `bar_beverages_rating`: 0 outside 0-5, 19 zeros (zero likely means 'not rated', not a real score)
- `catering_rating`: 0 outside 0-5, 29 zeros (zero likely means 'not rated', not a real score)
- `washrooms_rating`: 0 outside 0-5, 110 zeros (zero likely means 'not rated', not a real score)
- `wifi_connectivity_rating`: 0 outside 0-5, 128 zeros (zero likely means 'not rated', not a real score)
- `staff_service_rating`: 0 outside 0-5, 24 zeros (zero likely means 'not rated', not a real score)
- Duplicates on natural key (airline_name, author, date, title): 4
- Same review text posted twice for the same airline: 1
- `recommended` values: {'0': 1448, '1': 816}

**Peer airline coverage**

| airline_name       |   reviews |   first |   last |
|:-------------------|----------:|--------:|-------:|
| emirates           |       131 |    2009 |   2015 |
| qatar-airways      |        79 |    2007 |   2015 |
| singapore-airlines |        67 |    2008 |   2015 |
| etihad-airways     |        55 |    2009 |   2015 |
| turkish-airlines   |        48 |    2006 |   2015 |

## `github_skytrax__seat`

1,258 rows x 21 columns

| column              |   null_% |   distinct | example                                  |
|:--------------------|---------:|-----------:|:-----------------------------------------|
| airline_name        |      0   |         97 | aegean-airlines                          |
| link                |      0   |         97 | /seat-reviews/aegean-airlines            |
| title               |      0   |         97 | Aegean Airlines customer review          |
| author              |      0   |       1147 | Jay Simpson                              |
| author_country      |      0.6 |         59 | United Kingdom                           |
| date                |      0   |        282 | 2015-07-20                               |
| content             |      0   |       1246 | LHR to Larnaca return. Plane was clean a |
| aircraft            |      0   |        156 | A320-200                                 |
| seat_layout         |      0.5 |         35 | 3x3                                      |
| date_flown          |     91   |         73 | 19-07-2015                               |
| cabin_flown         |      0.5 |          3 | Economy                                  |
| type_traveller      |     90.6 |          4 | Solo Leisure                             |
| overall_rating      |      0.1 |         10 | 10.0                                     |
| seat_legroom_rating |      0   |          5 | 4                                        |
| seat_recline_rating |      0   |          5 | 4                                        |
| seat_width_rating   |      0   |          5 | 4                                        |
| aisle_space_rating  |      0   |          5 | 5                                        |
| viewing_tv_rating   |      2.3 |          6 | 4.0                                      |
| power_supply_rating |     95.1 |          5 | 3.0                                      |
| seat_storage_rating |     91   |          5 | 4.0                                      |
| recommended         |      0   |          2 | 1                                        |

**Checks**

- Review date: 26 unparseable or out of range (valid span 2007-05-20 to 2015-08-02)
- `viewing_tv_rating`: 0 outside 0-5, 44 zeros (zero likely means 'not rated', not a real score)
- Duplicates on natural key (airline_name, author, date, title): 36
- Same review text posted twice for the same airline: 11
- `recommended` values: {'0': 800, '1': 458}

**Peer airline coverage**

| airline_name       |   reviews |   first |   last |
|:-------------------|----------:|--------:|-------:|
| emirates           |        84 |    2009 |   2015 |
| singapore-airlines |        54 |    2009 |   2015 |
| etihad-airways     |        46 |    2008 |   2015 |
| qatar-airways      |        45 |    1970 |   2015 |
| turkish-airlines   |        10 |    2009 |   2015 |

## `kaggle_skytrax__capstone_airline_reviews3`

131,895 rows x 17 columns

| column          |   null_% |   distinct | example                                 |
|:----------------|---------:|-----------:|:----------------------------------------|
| airline         |      0   |         81 | Turkish Airlines                        |
| overall         |      2.9 |         10 | 7                                       |
| author          |      0   |      44069 | Christopher Hackley                     |
| review_date     |      0   |       3015 | 8th May 2019                            |
| customer_review |      0   |      61172 | âœ… Trip Verified / London to Izmir via |
| aircraft        |     70.1 |       2088 | A330                                    |
| traveller_type  |     39.7 |          4 | Business                                |
| cabin           |      4   |          4 | Economy Class                           |
| route           |     39.8 |      24549 | London to Izmir via Istanbul            |
| date_flown      |     39.9 |         63 | 2019-05-01 00:00:00                     |
| seat_comfort    |      8   |          5 | 4                                       |
| cabin_service   |      7.9 |          5 | 5                                       |
| food_bev        |     20.2 |          5 | 4                                       |
| entertainment   |     33   |          5 | 4                                       |
| ground_service  |     40.3 |          5 | 2                                       |
| value_for_money |      3   |          5 | 4                                       |
| recommended     |      2.3 |          2 | yes                                     |

**Checks**

- Completely empty rows: 65,948 (the Excel export has a blank row after every review). They are dropped before the checks below.
- Review date: 0 unparseable or out of range (valid span 2002-08-25 to 2019-06-29)
- Duplicates on natural key (airline, author, review_date): 5,882
- Same review text posted twice for the same airline: 4,772
- Text with broken encoding (mojibake such as `â€™` for an apostrophe): 27,978
- `recommended` values: {'no': 33894, 'yes': 30546, nan: 1507}

**Peer airline coverage**

| airline            |   reviews |   first |   last |
|:-------------------|----------:|--------:|-------:|
| Emirates           |      1786 |    2013 |   2019 |
| Turkish Airlines   |      1491 |    2013 |   2019 |
| Qatar Airways      |      1445 |    2013 |   2019 |
| Etihad Airways     |      1290 |    2013 |   2019 |
| Singapore Airlines |      1064 |    2013 |   2019 |
| flydubai           |       201 |    2010 |   2019 |

## `ourairports__airports`

86,551 rows x 19 columns

| column            |   null_% |   distinct | example                                  |
|:------------------|---------:|-----------:|:-----------------------------------------|
| id                |      0   |      86551 | 6523                                     |
| ident             |      0   |      86551 | 00A                                      |
| type              |      0   |          7 | heliport                                 |
| name              |      0   |      81926 | Total RF Heliport                        |
| latitude_deg      |      0   |      85560 | 40.070985                                |
| longitude_deg     |      0   |      85819 | -74.933689                               |
| elevation_ft      |     17.4 |       6488 | 11                                       |
| continent         |      0   |          7 | NA                                       |
| iso_country       |      0   |        247 | US                                       |
| iso_region        |      0   |       3022 | US-PA                                    |
| municipality      |      5.5 |      38538 | Bensalem                                 |
| scheduled_service |      0   |          2 | no                                       |
| icao_code         |     87.6 |      10769 | PPIT                                     |
| iata_code         |     89.5 |       9052 | UTK                                      |
| gps_code          |     48.6 |      44489 | K00A                                     |
| local_code        |     58.2 |      34711 | 00A                                      |
| home_link         |     94.5 |       4748 | https://www.penndot.pa.gov/TravelInPA/ai |
| wikipedia_link    |     80.6 |      16659 | https://en.wikipedia.org/wiki/Goldstone_ |
| keywords          |     74.6 |      21451 | Radio Ranch                              |
