"""Build and execute the three narrative notebooks in notebooks/.

The notebooks tell the story; the heavy lifting lives in src/ so the numbers in the
notebooks, the reports and the dashboard all come from the same code.

Run:  python src/build_notebooks.py
"""
import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

from config import ROOT

NB = ROOT / "notebooks"
SETUP = """import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent / "src"))
warnings.filterwarnings("ignore")
import pandas as pd, numpy as np, duckdb
from IPython.display import Image, display, Markdown
pd.set_option("display.max_columns", 40, "display.width", 200, "display.max_colwidth", 80)
GOLD = Path.cwd().parent / "data" / "gold"
"""


def md(s):
    return nbf.v4.new_markdown_cell(s.strip())


def code(s):
    return nbf.v4.new_code_cell(s.strip())


# ---------------------------------------------------------------------------- 01
def nb_pipeline():
    return [
        md("""
# 01 · Data pipeline: from scraped reviews to a star schema

**Project:** Gulf Airline CX Intelligence. What makes passengers recommend an airline, and where do Emirates and Etihad win or lose against Qatar Airways, Singapore Airlines and Turkish Airlines?

This notebook walks through the data work: what the raw data looked like, every cleaning decision and why, and the tests that guard the result. The production code is in `src/`; here we call it step by step and look at the data in between.

| Layer | What it holds | Code |
|---|---|---|
| Bronze | files exactly as received, as Parquet, plus lineage columns | `src/ingest_bronze.py` |
| Silver | one clean, conformed, de-duplicated review table | `src/silver_reviews.py` |
| Gold | star schema for BI and modelling | `src/gold_model.py` |
"""),
        code(SETUP),
        md("""
## 1. Sources

| Source | Content | Span |
|---|---|---|
| Skytrax reviews on GitHub (`quankiquanki/skytrax-reviews-dataset`) | 41,396 airline reviews + airport, lounge and seat reviews, 362 airlines | 2002 – Aug 2015 |
| Skytrax reviews on Kaggle (`efehandanisman/skytrax-airline-reviews`) | 65,947 airline reviews, 81 airlines | 2002 – Jun 2019 |
| OurAirports | airport master data (city, country, coordinates) | current |
| OpenFlights | airline names → IATA codes | reference |

Both review sources were scraped from AirlineQuality.com, so they overlap. Raw text stays local and is not redistributed.
"""),
        code("""
BRONZE = Path.cwd().parent / "data" / "bronze"
g = pd.read_parquet(BRONZE / "github_skytrax__airline.parquet")
k = pd.read_parquet(BRONZE / "kaggle_skytrax__capstone_airline_reviews3.parquet")
print(f"GitHub: {g.shape[0]:,} rows x {g.shape[1]-4} columns | Kaggle: {k.shape[0]:,} rows x {k.shape[1]-4} columns")
print("\\nGitHub columns:", [c for c in g.columns if not c.startswith('_')])
print("\\nKaggle columns:", [c for c in k.columns if not c.startswith('_')])
"""),
        md("""
## 2. What is wrong with the raw data

Before cleaning anything, look. Five problems show up straight away.
"""),
        code("""
blank = k.drop(columns=[c for c in k.columns if c.startswith('_')]).isna().all(axis=1)
print(f"1) Kaggle rows that are completely empty: {blank.sum():,} of {len(k):,} (a blank row after every review)")
kk = k[~blank]
print("\\n2) Broken encoding (mojibake) at the start of Kaggle reviews:")
for t in kk["customer_review"].head(3): print("   ", t[:90])
print("\\n3) Rating 0 in GitHub, which Skytrax uses for 'not rated':")
print("   ", {c: int((pd.to_numeric(g[c], errors='coerce') == 0).sum()) for c in ['seat_comfort_rating', 'food_beverages_rating', 'inflight_entertainment_rating']})
print("\\n4) Routes in many formats:")
for r in kk["route"].dropna().sample(6, random_state=7): print("   ", r)
print("\\n5) The same airline under two names:", g["airline_name"].iloc[0], "vs", kk["airline"].iloc[0])
"""),
        md("""
## 3. Silver, step by step

`src/silver_reviews.py` has one function per step. We run them in order and inspect the data after each one.

### Step 1 · Conform the schema
Both sources go into one vocabulary (`cabin_staff_rating` and `cabin_service` become `cabin_service`), types are cast, and a rating of 0 becomes null. `wifi` is dropped: it is 1% filled in GitHub and absent from Kaggle.
"""),
        code("""
import silver_reviews as sv
df, s1 = sv.conform_schema()
print(s1)
df.groupby("source")[["overall_rating", "seat_comfort", "ground_service", "recommended"]].apply(lambda x: x.notna().mean()).round(2)
"""),
        md("""
### Step 2 · Clean text and categories
- Repair mojibake with `ftfy` (`Iâ€™d` → `I'd`).
- Move the "✅ Trip Verified |" label out of the text into a `verified` flag, so it does not pollute text analysis later.
- Unify airline names across sources and attach IATA codes (OpenFlights + a short list of manual fixes).
- Normalise cabin and traveller type to fixed vocabularies; parse "8th May 2019" into a date.
"""),
        code("""
raw_example = df.loc[df.source == "kaggle", "review_text"].iloc[0][:120]
df, s2 = sv.clean_text_and_categories(df)
print(s2)
print("\\nBefore:", raw_example)
print("After: ", df.loc[df.source == "kaggle", "review_text"].iloc[0][:120])
df.loc[df.airline.isin(["Emirates", "Etihad Airways"]), ["source", "airline_raw", "airline", "airline_iata"]].drop_duplicates()
"""),
        md("""
### Step 3 · Parse routes into origin, transit and destination
Routes arrive as "London to Izmir via Istanbul", "GVA-LHR-GVA" or "IAD-DOH-CMB-DOH-IAD". The parser handles both styles and keeps only the outbound half of a round trip. Places are matched to OurAirports; an airport code is filled only when the airport is certain ("London" gives a city, "London Gatwick" gives LGW).
"""),
        code("""
df, s3 = sv.parse_routes(df)
print(s3)
df.loc[df.route_raw.notna(), ["route_raw", "origin_city", "origin_iata", "transit_city", "destination_city", "destination_iata"]].sample(8, random_state=3)
"""),
        code("""
# Where do connecting passengers change planes?
df.loc[df.n_transits > 0, "transit_city"].value_counts().head(8)
"""),
        md("""
### Step 4 · De-duplicate
- **Within a source:** same airline and same text = a scraping duplicate. Keep the most complete copy.
- **Across sources:** a GitHub review that is also in Kaggle (identical text, or same author and date with ≥80% similar text) is dropped. The Kaggle copy has route and traveller type; GitHub's `author_country` is copied onto it first.
- **Not a duplicate:** same author, same date, different text. People often review the outbound and return flights on the same day.
"""),
        code("""
df, s4 = sv.deduplicate(df)
print(s4)
pd.Series({"stacked": s1["stacked"], "− within source": -s4["within_source_duplicates_removed"],
           "− GitHub copies of Kaggle reviews": -s4["cross_source_duplicates_removed"], "= silver": s4["silver_rows"]})
"""),
        md("""
### Step 5 · Data tests
The build writes the silver table only if every test passes.
"""),
        code("""
stats = {**s1, **s2, **s3, **s4}
sv.run_tests(df[sv.ORDER], stats)
"""),
        md("""
## 4. Gold: a star schema

```
                 dim_date      dim_airline     dim_cabin
                      \\            |            /
 dim_city (origin) ── fact_review (1 row per review) ── dim_traveller
 dim_city (transit) ─┘   |    \\                └── dim_aircraft
 dim_city (dest) ────────┘     fact_aspect_rating (review x aspect) ── dim_aspect
```

- Integer surrogate keys; key 0 is the **Unknown** member of every dimension, so no foreign key is ever null.
- `dim_city` is one dimension playing three roles (origin, transit, destination). It is city level because most reviews name a city, not an airport.
- Review text sits in its own table so the BI model stays light.
"""),
        code("""
con = duckdb.connect()
for p in GOLD.glob("*.parquet"):
    con.execute(f"create view {p.stem} as select * from '{p}'")
con.execute("select * from dim_airline where peer_group in ('Hub peers', 'Other Gulf')").df()
"""),
        code("""
import gold_model as gm
silver = pd.read_parquet(Path.cwd().parent / "data" / "silver" / "reviews.parquet")
dims = {"dim_airline": gm.dim_airline(silver), "dim_city": gm.dim_city(silver), "dim_date": gm.dim_date(silver),
        "dim_cabin": gm.dim_simple(None, "cabin_key", "cabin", ["Economy", "Premium Economy", "Business", "First"]),
        "dim_traveller": gm.dim_simple(None, "traveller_key", "traveller_type", ["Solo Leisure", "Couple Leisure", "Family Leisure", "Business"]),
        "dim_aircraft": gm.dim_aircraft(silver), "dim_aspect": gm.dim_aspect()}
fr = gm.fact_review(silver, dims)
facts = {"fact_review": fr, "fact_aspect_rating": gm.fact_aspect_rating(fr, dims["dim_aspect"])}
gm.run_tests(silver, dims, facts)
"""),
        md("""
## 5. Summary
- 173,291 raw rows (41,396 GitHub + 131,895 Kaggle, half of them blank) → **78,633 unique reviews** across 365 airlines (2002 – Jun 2019).
- 13 silver tests and 16 gold tests pass.
- Next: `02_eda.ipynb` asks what the data says about Emirates and Etihad.
"""),
    ]


# ---------------------------------------------------------------------------- 02
def nb_eda():
    return [
        md("""
# 02 · Exploratory analysis: Emirates and Etihad against their hub peers

Peer set: **Emirates (EK), Etihad (EY), Qatar Airways (QR), Singapore Airlines (SQ), Turkish Airlines (TK)**, five long-haul carriers whose business model is connecting traffic through one hub.

Every number comes from SQL over the gold star schema (DuckDB). The figures are produced by `src/eda.py`.
"""),
        code(SETUP + """
import eda
con = eda.con()
"""),
        md("## 1. The headline gap"),
        code("""
b = eda.q_benchmark(con)
b.assign(rec=lambda d: (d.rec * 100).round(1), overall=lambda d: d.overall.round(2)).rename(
    columns={"rec": "recommend %", "overall": "mean overall (1-10)"})
"""),
        md("""
Qatar and Singapore are recommended by about 4 in 5 reviewers, Emirates by just over half, Etihad by about a third.

## 2. Compare with the platform, not with zero
Before reading a trend, check whether the whole platform moved.
"""),
        code("""
t = eda.q_trend(con)
t.pivot(index="year", columns="iata", values="rec").mul(100).round(1)
"""),
        md("""
The `ALL` column is every airline on the platform. It fell from 53% to 31%. Over the same years the share of verified reviews dropped from 100% (2016) to 83% (2019), so the platform itself changed. A raw "Emirates fell from 64% to 37%" mostly repeats that drift. Subtract the platform rate for each year instead:
"""),
        code("""
eda.fig_trend(t)
display(Image(eda.FIG / "01_recommend_vs_platform.png", width=780))
"""),
        md("""
**Reading:** Qatar and Singapore pulled away from the platform (+43 and +41 pp in 2019 H1). Emirates slid from +12 pp to the platform average. Etihad is below it every year. 2019 is a half year with about 100 reviews per carrier, so read its point with care.

## 3. Which aspects go with recommending?
"""),
        code("""
rho = eda.q_association(con)
rho.assign(aspect=rho.aspect.map(eda.ASPECT_LABEL)).round(3)
"""),
        md("""
All six aspects are strongly associated with recommending, but not equally: value for money and ground service most, inflight entertainment least. These are correlations, and the aspects are correlated with each other. The driver model in notebook 03 untangles them.

## 4. Where Emirates and Etihad lose
"""),
        code("""
asp = eda.q_aspects(con)
piv = asp.pivot(index="aspect", columns="iata", values="mean_rating").round(2)
piv["EK gap vs best of QR/SQ/TK"] = (piv["EK"] - piv[["QR", "SQ", "TK"]].max(axis=1)).round(2)
piv.loc[rho.aspect]
"""),
        code("""
eda.fig_aspects(asp, rho)
display(Image(eda.FIG / "02_aspect_gaps.png", width=780))
"""),
        md("""
**Reading:** Emirates leads the peer set on only one aspect, inflight entertainment, and that is the aspect most weakly linked to recommending. Its largest gaps are on cabin staff service (−1.06 vs Qatar) and ground service (−0.88 vs Singapore), two of the most strongly linked. Etihad trails the best peer on every aspect, most on ground service.

## 5. The hub connection penalty
"""),
        code("""
h = eda.q_hub(con)
h.assign(rec=lambda d: (d.rec * 100).round(1), ground=lambda d: d.ground.round(2))
"""),
        code("""
from statsmodels.stats.proportion import proportions_ztest
rows = []
for code_, d in h.groupby("iata"):
    a = d.set_index("itinerary")
    k_ = [round(a.loc[i, "rec"] * a.loc[i, "n"]) for i in ["Connecting via own hub", "Point-to-point"]]
    n_ = [a.loc[i, "n"] for i in ["Connecting via own hub", "Point-to-point"]]
    rows.append({"airline": code_, "gap_pp": round((a.loc["Connecting via own hub", "rec"] - a.loc["Point-to-point", "rec"]) * 100, 1),
                 "p_value": round(proportions_ztest(k_, n_)[1], 4)})
pd.DataFrame(rows).sort_values("gap_pp")
"""),
        code("""
eda.fig_hub(h)
display(Image(eda.FIG / "03_hub_connection_penalty.png", width=780))
"""),
        md("""
**Reading:** connecting through the hub costs every carrier recommenders: about 11 pp at Dubai and Abu Dhabi, 21 pp at Istanbul, and only 5 pp at Doha (not significant at 5%). Connecting reviewers fly Business less often (Emirates 23% vs 31%), so part of this is cabin mix. Notebook 03 controls for it.

## 6. Caveat: a self-selected sample
"""),
        code("""
eda.fig_rating_dist(eda.q_rating_dist(con))
display(Image(eda.FIG / "05_rating_distribution.png", width=780))
"""),
        md("""
A quarter of reviews give 1/10 and the distribution is J-shaped: people who write reviews are the very happy and the very unhappy. Absolute levels are biased, so this project relies on **comparisons** (airline vs airline, year vs platform) rather than levels.

## Questions for the model
1. With all aspects, cabin, traveller type and itinerary together, which aspects drive recommending most?
2. How much of the Emirates–Qatar and Etihad–Qatar gap does each aspect explain?
3. Does the hub penalty survive once cabin and aspect ratings are controlled for?
"""),
    ]


# ---------------------------------------------------------------------------- 03
def nb_model():
    return [
        md("""
# 03 · Driver model: what makes a passenger recommend an airline?

**Goal.** Explain, not forecast. Reviewers fill in the aspect ratings and the recommend question on the same form, so a model that predicts "recommend" from the ratings will be very accurate. The value is in *which* aspects carry the decision, and what that means for Emirates and Etihad.

**Design**
- **Window:** Jul 2015 – Jun 2019. Skytrax added ground service, traveller type and route to its form in July 2015; before that those fields are empty.
- **Split by time:** train Jul 2015 – Jun 2017, validation Jul – Dec 2017 (early stopping), test 2018 – Jun 2019. The test years are never seen while fitting.
- **Features:** six aspect ratings + cabin, traveller type, connecting flag. Airline identity is left out on purpose: we want drivers that apply to any airline.
- **Two versions:** (A) with and (B) without `value_for_money`, which behaves like a summary of the whole trip and can mask the other aspects.
"""),
        code(SETUP + """
import driver_model as dm
df = dm.load_data()
df.groupby("split").agg(n=("recommended", "size"), recommend_rate=("recommended", "mean"),
                        start=("review_date", "min"), end=("review_date", "max")).loc[["train", "valid", "test"]]
"""),
        md("""
Note the drift: 51% of training reviews recommend, only 32% in the test years. A model that holds up across that shift is learning something stable.

## 1. Baseline vs LightGBM, with and without value for money
"""),
        code("""
results, models, preds = dm.evaluate(df)
results.round(3)
"""),
        md("""
- Both model families reach AUC ≈ 0.98–0.99 on unseen years; the prior (always predict the training rate) is 0.50.
- **Logistic regression is as good as LightGBM.** The relationship is close to additive, so a simple, explainable model would be enough in production. LightGBM is kept here because SHAP on trees shows the non-linear shape of each rating's effect.
- Dropping `value_for_money` costs very little accuracy (AUC 0.989 → 0.981), which tells us the other aspects carry the same information.

## 2. Calibration
"""),
        code("""
dm.fig_calibration(df.loc[df.split == "test", "recommended"], preds["B"])
display(Image(dm.FIG / "11_calibration.png", width=480))
"""),
        md("""
The model ranks reviews almost perfectly but over-predicts a little in the middle of the range, because the test years were more negative than the training years. For explanation this is fine; for a production score we would recalibrate on recent data.

## 3. What drives recommending? (SHAP)
"""),
        code("""
te = df[df.split == "test"]
imp = {v: pd.Series(np.abs(dm.shap_values(models[v], te[f])).mean(0), index=f) for v, f in dm.FEATURES.items()}
pd.DataFrame(imp).sort_values("A", ascending=False).round(3)
"""),
        code("""
dm.fig_importance(imp["A"], imp["B"])
display(Image(dm.FIG / "06_shap_importance.png", width=780))
"""),
        md("""
With `value_for_money` in the model (A) it absorbs most of the signal. Without it (B), the real ranking appears: **ground service, then cabin staff service, then seat comfort and food; entertainment matters least.** Cabin class, traveller type and connecting barely matter once the ratings are known; they act *through* the ratings.
"""),
        code("""
dm.fig_dependence(df, models["B"], dm.FEATURES["B"])
display(Image(dm.FIG / "07_shap_by_rating.png", width=780))
"""),
        md("""
The shape matters too. A 1/5 for ground service pulls the log-odds down by more than 2; a 5/5 pushes them up by almost 2. Entertainment moves the needle less than half a unit across its whole range.

## 4. Why is Emirates behind Qatar? Gap decomposition
For each feature, the mean SHAP value for Emirates reviews minus the mean for Qatar reviews: how much of the gap in predicted log-odds that feature explains.
"""),
        code("""
dec_ek = dm.gap_decomposition(df, models["B"], dm.FEATURES["B"], "EK", "QR")
dec_ey = dm.gap_decomposition(df, models["B"], dm.FEATURES["B"], "EY", "QR")
pd.concat({"Emirates vs Qatar": dec_ek, "Etihad vs Qatar": dec_ey}, axis=1).round(3)
"""),
        code("""
dm.fig_gap(dec_ek, "EK", "QR", "08_gap_EK_vs_QR.png")
dm.fig_gap(dec_ey, "EY", "QR", "09_gap_EY_vs_QR.png")
display(Image(dm.FIG / "08_gap_EK_vs_QR.png", width=780))
display(Image(dm.FIG / "09_gap_EY_vs_QR.png", width=780))
"""),
        md("""
- **Emirates:** cabin staff service explains 42% of the gap to Qatar and ground service 32%. Entertainment slightly *helps* Emirates.
- **Etihad:** ground service is the biggest piece (35%), then cabin staff (28%), with seat and food close behind. Etihad's gap is broad, not one fix.

## 5. What if one aspect matched the best peer?
Give the airline's reviews the rating distribution of the best peer on one aspect (keeping each review's rank), re-score, and compare the mean predicted recommend rate.
"""),
        code("""
base_ek, wi_ek = dm.match_best_peer(df, models["B"], dm.FEATURES["B"], "EK")
base_ey, wi_ey = dm.match_best_peer(df, models["B"], dm.FEATURES["B"], "EY")
print(f"Baseline predicted recommend rate: Emirates {base_ek:.1%}, Etihad {base_ey:.1%}")
pd.concat({"Emirates": wi_ek.set_index("aspect"), "Etihad": wi_ey.set_index("aspect")}, axis=1).round(2)
"""),
        code("""
dm.fig_whatif(base_ek, wi_ek, base_ey, wi_ey)
display(Image(dm.FIG / "10_what_if_match_best_peer.png", width=860))
"""),
        md("""
- **Emirates:** cabin staff service at Qatar's level is worth about **+9 pp** of recommenders, ground service at Singapore's level about +7 pp. Matching on entertainment adds almost nothing.
- **Etihad:** ground service at Singapore's level is worth about **+11 pp**.

These are model-based simulations of an association, not causal estimates, and the uplifts are not additive.

## 6. Does the hub penalty survive controls?
Logistic regression on the five hub peers (reviews with a known route). The effect is reported as an average marginal effect in percentage points.
"""),
        code("""
dm.hub_penalty(df).round(3)
"""),
        md("""
- Controlling for airline, cabin and traveller type, connecting via the airline's own hub still costs **about 9 pp** of recommenders.
- Adding the aspect ratings shrinks it to **about 4 pp**, still significant. So roughly half of the penalty shows up as worse ratings (ground service above all). The rest is something the ratings do not capture: missed connections, transfers, delays. That is the job of the text analysis.

## 7. Conclusions
1. **Ground service and cabin staff service drive recommendation**; entertainment matters least.
2. **Emirates competes on the wrong lever:** best-in-class entertainment, but its gap to Qatar is mostly cabin staff (42%) and ground service (32%).
3. **Etihad's gap is broad**, led by ground service.
4. **The hub experience is a real cost** for Dubai, Abu Dhabi and Istanbul, about half of it not captured by any rating.

## 8. Limitations
- Self-selected, scraped reviews; levels are biased, comparisons are more robust.
- Associations, not causes; what-ifs assume the rest of the experience stays the same.
- Data ends in June 2019 (pre-pandemic).
- Ratings and the recommend answer come from the same form, so the model explains how reviewers *score*, not what they later do.
"""),
    ]


# ---------------------------------------------------------------------------- 04
def nb_text():
    return [
        md("""
# 04 · Text analysis: what the ratings do not capture

The Skytrax form asks for six ratings. It has **no field for delays, missed connections, baggage, check-in or customer service**, which are exactly what can go wrong for a connecting passenger. Notebook 03 left an unexplained hub penalty of about 4 pp after controlling for every rating. This notebook reads the text to find it.

**Method**
1. **Aspect tagging:** each sentence is tagged with any of 16 journey aspects by keyword patterns (`src/text_aspects.py`).
2. **Sentiment:** a domain sentiment model, TF-IDF + logistic regression trained on 75k whole reviews with *recommended* as a weak label and airline names masked, scores each sentence. VADER (an off-the-shelf lexicon) is kept for comparison.
3. **Validation with an LLM annotator:** Claude labelled 200 random sentences by hand: 120 as a dev set (used to tune patterns and thresholds) and 80 as a test set, labelled before seeing any model output.
4. **Analysis** on the five hub peers, Jul 2015 – Jun 2019 (`src/text_analysis.py`).

An LLM extractor (`src/llm_aspects.py`) is included as a drop-in upgrade but was not run here, because the build environment had no API key.
"""),
        code(SETUP + """
import text_aspects as ta, text_analysis as tx
pd.DataFrame([(k, v[0], v[1], v[2][:70]) for k, v in ta.TAXONOMY.items()],
             columns=["aspect", "label", "journey stage", "keyword pattern (start)"])
"""),
        md("## 1. How the extractor reads a sentence"),
        code("""
import joblib
model = joblib.load(Path.cwd().parent / "models" / "sentiment_tfidf_lr.joblib")
dev = pd.read_csv(Path.cwd().parent / "data" / "validation" / "aspect_validation_sample.csv", keep_default_na=False)
ex = dev.iloc[[2, 9, 27, 56, 96, 115]].copy()
ex["tagged"] = ex.sentence.map(ta.tag)
ex["domain_score"] = (2 * model.predict_proba(ex.sentence.str.replace(ta.airline_mask(), " airline ", regex=True))[:, 1] - 1).round(2)
ex["vader"] = [round(ta.analyzer().polarity_scores(s)["compound"], 2) for s in ex.sentence]
ex[["sentence", "aspects", "tagged", "polarity", "domain_score", "vader"]].rename(columns={"aspects": "LLM label", "polarity": "LLM polarity"})
"""),
        md("""
## 2. Validation on the held-out test sample
"""),
        code("""
res = {f: ta.validate(f, model) for f in ["aspect_validation_sample.csv", "aspect_test_sample.csv"]}
pd.DataFrame({("dev (120)" if "validation" in f else "test (80)"): {k: round(v, 3) for k, v in r.items() if isinstance(v, float)}
              for f, r in res.items()})
"""),
        md("""
- **Aspect detection is precise (95% on test) but misses a third of mentions** (recall 67%), mostly implicit ones ("she" for a flight attendant, "the staff" with no context). Mention rates are therefore a lower bound, but the rule is the same for every airline, so comparisons stay fair.
- **The off-the-shelf lexicon fails on airline language:** VADER gets 56% of clearly positive or negative test sentences right and finds fewer than half of the negative ones. It scores "the food was more than ample" or "I would not travel with them again" as neutral.
- **The domain model gets 79% right and finds 75% of negative sentences**, at a small cost in precision. It is used for everything below.
"""),
        code("""
res["aspect_test_sample.csv"]["per_aspect"]
"""),
        md("## 3. What passengers complain about, by airline"),
        code("""
d = tx.load()
rates = tx.negative_rates(d)
rates.round(1)
"""),
        code("""
tx.fig_heatmap(rates)
display(Image(tx.FIG / "12_text_complaints_heatmap.png", width=780))
"""),
        md("""
**Reading**
- Compared with Qatar and Singapore, **Emirates** draws about twice as many negative mentions of customer service (18% vs 8–9%) and baggage (11% vs 5–6%), and 2.5 times as many about cabin crew (25% vs 10% at Qatar), in line with the cabin-staff gap from notebook 03.
- **Etihad** is worse still on the operational topics: customer service 26%, check-in 18%, baggage 17%, transfer 15%.
- **Turkish** is the operational outlier: delays 30%, transfer 23%, boarding 20%.
- Qatar and Singapore are low across the board on the ground and operations topics.

## 4. Connecting via the hub vs flying point-to-point (Emirates and Etihad)
"""),
        code("""
hv, n = tx.hub_vs_p2p(d)
print(n.to_dict())
hv.round(1)
"""),
        code("""
tx.fig_hub_text(hv, n)
display(Image(tx.FIG / "13_hub_text_complaints.png", width=780))
"""),
        md("""
The complaints that rise most for connecting passengers are the transfer itself (+12 pp), customer service and refunds (+11 pp), delays (+8 pp) and baggage (+8 pp). Together they read as one chain: a delayed first leg, a missed connection, a bag left behind, then a poor rebooking or refund experience. Entertainment and Wi-Fi do not change.

## 5. Does the text explain the rest of the hub penalty?
Same logistic regression as notebook 03 (airline, cabin, traveller type, aspect ratings), now adding flags for negative mentions of the operational topics.
"""),
        code("""
hub, eff = tx.hub_penalty_with_text(d)
display(hub.round(3))
eff.round(3).sort_values("ame_pp")
"""),
        md("""
- With the ratings only, connecting via the airline's own hub still costs about **4.2 pp** of recommenders. Adding the text complaints brings it down to about **2.3 pp** (still significant, p ≈ 0.01). The text explains roughly **45%** of what the ratings left unexplained.
- The complaints that hurt recommending most, holding everything else fixed: **customer service −11.5 pp, baggage −5.6 pp, delays −3.4 pp**. A negative mention of the transfer itself adds nothing once these are in the model: a bad transfer hurts *through* what follows it.

## 6. Conclusions
1. The rating form misses the operational side of the trip; text shows it is where Emirates and Etihad fall furthest behind Qatar and Singapore.
2. For connecting passengers the damage comes from **disruption recovery**: customer service, baggage and delays.
3. Implication: hub carriers can win back recommenders by fixing what happens *after* a disruption (proactive rebooking, bag tracking, fast refunds), not only by improving the cabin.

## 7. Limitations
- Keyword tagging misses implicit mentions (recall 67%); the sentiment model is wrong on about one sentence in five.
- Validation labels come from one annotator (an LLM) on 200 sentences; a second human annotator would let us report agreement.
- Associations from self-selected reviews, not causes.
"""),
    ]


def build(name, cells):
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    ExecutePreprocessor(timeout=900, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(NB)}})
    nbf.write(nb, NB / name)
    print(f"[ok] notebooks/{name}")


if __name__ == "__main__":
    NB.mkdir(exist_ok=True)
    build("01_data_pipeline.ipynb", nb_pipeline())
    build("02_eda.ipynb", nb_eda())
    build("03_driver_model.ipynb", nb_model())
    build("04_text_analysis.ipynb", nb_text())
