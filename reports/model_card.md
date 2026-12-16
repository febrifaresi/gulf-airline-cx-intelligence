# Model card: recommend driver model

## Purpose
Explain which parts of the passenger experience drive whether a reviewer recommends an airline, and size the gaps for Emirates and Etihad against Qatar Airways. **This is an explanatory model, not a forecasting product.** Reviewers give the aspect ratings and the recommend answer on the same form.

## Data
- Gold layer of this project (`fact_review` + dimensions), Skytrax reviews scraped from AirlineQuality.com.
- Window: **Jul 2015 – Jun 2019**, 37,267 reviews across all airlines with a recommend answer. July 2015 is when Skytrax added ground service, traveller type and route to its form; before that those fields are empty. (Reviews before ~2009 are almost all recorded as "not recommended", which looks like a form artefact, another reason to start later.)
- Split by time: train Jul 2015 – Jun 2017 (18,901), validation Jul – Dec 2017 (4,416, early stopping only), test Jan 2018 – Jun 2019 (13,950).
- Recommend rate drifts: 50.9% train, 39.9% validation, 32.3% test.

## Features
| Group | Features |
|---|---|
| Aspect ratings (1-5, null = not rated) | seat comfort, cabin staff service, food & beverages, inflight entertainment, ground service, value for money (model A only) |
| Context | cabin class, traveller type, connecting flag |

Airline identity is excluded on purpose, so the drivers apply to any airline. `overall_rating` is excluded because it is nearly the target.

## Models and test-set performance
| Model | ROC-AUC | PR-AUC | Log loss | Brier | Accuracy@0.5 |
|---|---:|---:|---:|---:|---:|
| Prior (training rate) | 0.500 | 0.323 | 0.685 | 0.246 | 0.677 |
| Logistic regression A | 0.989 | 0.976 | 0.123 | 0.035 | 0.954 |
| LightGBM A (186 trees) | 0.989 | 0.977 | 0.121 | 0.034 | 0.956 |
| Logistic regression B (no value for money) | 0.980 | 0.961 | 0.172 | 0.049 | 0.932 |
| **LightGBM B (182 trees)**, used for explanations | 0.981 | 0.962 | 0.168 | 0.048 | 0.935 |

Logistic regression matches LightGBM, so the relationship is close to additive; a logistic model would be the production choice. LightGBM B is used for the SHAP explanations because it shows the non-linear effect of each rating level. Model B is preferred for explanation because `value_for_money` behaves like a summary of the trip and absorbs the other aspects' signal (mean |SHAP| 2.34 vs ≤0.87 for everything else in model A).

**Calibration:** good ranking, slight over-prediction in the middle of the range on the test years, because the platform turned more negative. Recalibrate on recent data before using scores operationally.

## Explanations (model B)
- **Global drivers (mean |SHAP|, log-odds):** ground service 1.71, cabin staff service 1.07, seat comfort 0.88, food & beverages 0.58, entertainment 0.20; cabin class, traveller type and connecting ≤0.05.
- **Gap decomposition vs Qatar:** Emirates −2.14 log-odds in total, of which cabin staff service 42%, ground service 32%, food 15%, seat 13%; entertainment slightly in Emirates' favour. Etihad −3.85 in total, of which ground service 35%, cabin staff 28%, seat 19%, food 16%.
- **Match-the-best-peer what-ifs** (one aspect at a time, quantile mapping, mean predicted recommend rate): Emirates cabin staff → +9.4 pp, ground service → +6.9 pp, entertainment → +0.3 pp. Etihad ground service → +11.3 pp, cabin staff → +8.2 pp.

## Hub connection penalty (logistic regression, five hub peers, known route)
| Specification | n | Odds ratio | Average marginal effect | 95% CI |
|---|---:|---:|---:|---|
| Airline + cabin + traveller type | 4,451 | 0.64 | −9.1 pp | −11.9 to −6.4 |
| + aspect ratings (no value for money) | 4,044 | 0.59 | −3.9 pp | −5.6 to −2.1 |

About half of the penalty appears as worse ratings; the remaining ~4 pp is not captured by any rating.

## Limitations and risks
- Self-selected, scraped reviews; J-shaped rating distribution. Absolute levels are biased; comparisons are more robust.
- Associations, not causes. What-ifs hold everything else fixed and are not additive.
- Pre-pandemic data (ends June 2019); airline products have changed since.
- Same-form ratings: the model explains how reviewers score a trip, not later behaviour such as rebooking.
- Do not use to score individual customers.

## Reproduce
`python src/driver_model.py` → `models/lgbm_A.txt`, `models/lgbm_B.txt`, `models/features.json`, `reports/model_results.md`, figures 06–11. Narrative: `notebooks/03_driver_model.ipynb`.
