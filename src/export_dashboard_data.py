"""Export the small, text-free tables the Streamlit dashboard reads.

    data/gold/* + models -> dashboard/data/*.parquet, dashboard/data/meta.json

No review text leaves data/ (which stays local); dashboard/data/ holds only ratings, flags
and aggregates, so it can be committed and deployed.

Run:  python src/export_dashboard_data.py   (about 2 minutes: re-fits the driver models)
"""
import json

import duckdb
import numpy as np
import pandas as pd

import driver_model as dm
import text_analysis as tx
import text_aspects as ta
from config import GOLD, REPORTS, ROOT

OUT = ROOT / "dashboard" / "data"
PEERS = ["EK", "EY", "QR", "SQ", "TK"]


def peer_reviews() -> pd.DataFrame:
    c = duckdb.connect()
    df = c.execute(f"""
        select f.review_id, a.iata, a.airline, a.hub_city, d.date as review_date, d.year,
               cb.cabin, t.traveller_type, f.has_route, f.is_connecting,
               o.city origin_city, tr.city transit_city, de.city destination_city,
               f.verified, f.overall_rating, f.seat_comfort, f.cabin_service, f.food_bev,
               f.entertainment, f.ground_service, f.value_for_money, f.recommended::int recommended
        from '{GOLD}/fact_review.parquet' f
        join '{GOLD}/dim_airline.parquet' a using (airline_key)
        join '{GOLD}/dim_date.parquet' d on d.date_key = f.review_date_key
        join '{GOLD}/dim_cabin.parquet' cb using (cabin_key)
        join '{GOLD}/dim_traveller.parquet' t using (traveller_key)
        join '{GOLD}/dim_city.parquet' o on o.city_key = f.origin_city_key
        join '{GOLD}/dim_city.parquet' tr on tr.city_key = f.transit_city_key
        join '{GOLD}/dim_city.parquet' de on de.city_key = f.destination_city_key
        where a.iata in {tuple(PEERS)} and f.recommended is not null and d.year between 2013 and 2019
    """).df()
    df["itinerary"] = np.select(
        [df["is_connecting"] & (df["transit_city"] == df["hub_city"]),
         df["is_connecting"], df["has_route"]],
        ["Connecting via own hub", "Connecting elsewhere", "Point-to-point"], "Route unknown")
    df["form_v2"] = df["review_date"] >= pd.Timestamp("2015-07-01")  # form with route & traveller
    fa = c.execute(f"""select s.review_id, d.text_aspect, s.is_negative
                       from '{GOLD}/fact_aspect_sentiment.parquet' s
                       join '{GOLD}/dim_text_aspect.parquet' d using (text_aspect_key)""").df()
    fa = fa[fa["review_id"].isin(df["review_id"])]
    men = fa.assign(v=1).pivot_table(index="review_id", columns="text_aspect", values="v", fill_value=0)
    neg = fa[fa["is_negative"]].assign(v=1).pivot_table(index="review_id", columns="text_aspect", values="v", fill_value=0)
    men = men.reindex(df["review_id"]).fillna(0).astype("int8").add_prefix("men_")
    neg = neg.reindex(df["review_id"]).fillna(0).astype("int8").add_prefix("neg_")
    df = df.join(men, on="review_id").join(neg, on="review_id")
    for c_ in ["men_", "neg_"]:
        for a in ta.TAXONOMY:
            if c_ + a not in df:
                df[c_ + a] = np.int8(0)
    return df.drop(columns=["hub_city"])


def platform_yearly() -> pd.DataFrame:
    return duckdb.connect().execute(f"""
        select d.year, count(*) reviews, avg(f.recommended::int) recommend_rate
        from '{GOLD}/fact_review.parquet' f join '{GOLD}/dim_date.parquet' d on d.date_key = f.review_date_key
        where f.recommended is not null and d.year between 2013 and 2019 group by 1 order by 1""").df()


def model_outputs():
    df = dm.load_data()
    res, models, _ = dm.evaluate(df)
    te = df[df.split == "test"]
    imp = pd.concat([pd.DataFrame({"feature": f, "mean_abs_shap": np.abs(dm.shap_values(models[v], te[f])).mean(0),
                                   "model": v}) for v, f in dm.FEATURES.items()])
    fb = dm.FEATURES["B"]
    sv = pd.DataFrame(dm.shap_values(models["B"], te[fb]), columns=fb, index=te.index)
    dep = pd.concat([pd.DataFrame({"aspect": a, "rating": g.index, "mean_shap": g.values})
                     for a in [x for x in fb if x in dm.ASPECTS] for g in [sv[a].groupby(te[a]).mean()]])
    gaps = pd.concat([dm.gap_decomposition(df, models["B"], fb, t, "QR").assign(airline=t)
                      for t in ["EK", "EY", "TK", "SQ"]]).reset_index(names="feature")
    whatif, base = [], {}
    for t in ["EK", "EY", "TK"]:
        b, w = dm.match_best_peer(df, models["B"], fb, t)
        base[t] = b
        whatif.append(w.assign(airline=t, baseline=b))
    hub_ratings = dm.hub_penalty(df)
    d = tx.load()
    hub_text, text_eff = tx.hub_penalty_with_text(d)
    hub = pd.concat([hub_ratings.assign(block="ratings"), hub_text.assign(block="ratings + text")], ignore_index=True)
    split = df.groupby("split").agg(n=("recommended", "size"), recommend_rate=("recommended", "mean")).reset_index()
    return {"model_metrics": res, "shap_importance": imp, "shap_by_rating": dep, "gap_decomposition": gaps,
            "what_if": pd.concat(whatif, ignore_index=True), "hub_regression": hub,
            "text_complaint_effects": text_eff.reset_index(names="flag"), "model_split": split}


def text_validation() -> pd.DataFrame:
    rows = []
    for f, name in [("aspect_validation_sample.csv", "dev (120 sentences)"), ("aspect_test_sample.csv", "test (80 sentences)")]:
        r = ta.validate(f)
        rows.append({"sample": name, **{k: v for k, v in r.items() if isinstance(v, float)}})
    return pd.DataFrame(rows)


def meta() -> dict:
    sil = (REPORTS / "silver_build_report.md").read_text()
    gold = (REPORTS / "gold_build_report.md").read_text()
    import re
    passed = lambda t: len(re.findall(r"\|\s*pass\s*\|\s*$", t, flags=re.M))
    return {"silver_tests_passed": passed(sil), "gold_tests_passed": passed(gold),
            "waterfall": {"GitHub airline reviews": 41396, "Kaggle rows (half blank)": 131895,
                          "Stacked reviews": 107343, "Duplicates within a source": -4809,
                          "GitHub copies of Kaggle reviews": -23901, "Silver reviews": 78633},
            "airlines": 365, "period": "Aug 2002 – Jun 2019",
            "text_aspect_labels": {k: v[0] for k, v in ta.TAXONOMY.items()},
            "not_in_form": tx.NOT_IN_FORM}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tables = {"peer_reviews": peer_reviews(), "platform_yearly": platform_yearly(),
              "text_validation": text_validation(), **model_outputs()}
    for k, v in tables.items():
        v.to_parquet(OUT / f"{k}.parquet", index=False)
        print(f"[ok] {k}: {len(v):,} rows")
    (OUT / "meta.json").write_text(json.dumps(meta(), indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
