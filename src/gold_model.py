"""Gold layer: star schema for the dashboard and the models.

    silver/reviews.parquet -> gold/dim_*.parquet, gold/fact_*.parquet, gold/review_text.parquet

Conventions
- Integer surrogate keys; key 0 is the "Unknown" member of every dimension, so every
  foreign key in a fact resolves (no null FKs).
- Review text lives in its own table (review_text) to keep fact_review light for BI.
- Reference attributes (alliance, hub, low-cost flag) are as of 2019, the end of the data.

Run:  python src/gold_model.py
"""
import re

import pandas as pd

from config import GOLD, RAW, REPORTS, SILVER

ASPECTS = {  # name -> (label, journey stage)
    "ground_service": ("Ground service", "Pre-flight & ground"),
    "seat_comfort": ("Seat comfort", "In-flight product"),
    "cabin_service": ("Cabin staff service", "In-flight service"),
    "food_bev": ("Food & beverages", "In-flight service"),
    "entertainment": ("Inflight entertainment", "In-flight product"),
    "value_for_money": ("Value for money", "Overall"),
}

ALLIANCE = {  # membership as of 2019
    "Star Alliance": "A3 AC AI AV BR CA CM ET LH LO LX MS NH NZ OS OU OZ RV SA SK SN SQ TG TK TP UA ZH",
    "oneworld": "AA AY BA CX IB JL LA MH QF QR RJ S7 UL",
    "SkyTeam": "AF AM AR AZ CI CZ DL GA KE KL KQ ME MF MU OK RO SU SV UX VN",
}
ALLIANCE = {code: a for a, codes in ALLIANCE.items() for code in codes.split()}
GULF = {"EK", "EY", "QR", "FZ", "GF", "WY", "SV", "G9", "KU", "XY"}
LOW_COST = set("NK F9 FR U2 WN B6 AK FZ G9 6E JQ TR WW G4 Y4 DY VY W6 HV XY D7 FD QZ 5J IX SG".split())
HUBS = {"EK": "Dubai", "EY": "Abu Dhabi", "QR": "Doha", "TK": "Istanbul", "SQ": "Singapore", "FZ": "Dubai"}
HUB_PEERS = {"EK", "EY", "QR", "TK", "SQ"}
MIDDLE_EAST = {"AE", "QA", "BH", "OM", "KW", "SA", "JO", "LB", "IL", "IR", "IQ", "YE", "SY", "PS"}
CONTINENT = {"AS": "Asia", "EU": "Europe", "NA": "North America", "SA": "South America",
             "AF": "Africa", "OC": "Oceania", "AN": "Antarctica"}
UNKNOWN = "Unknown"


def _with_unknown(dim: pd.DataFrame, key: str) -> pd.DataFrame:
    """Number rows 1..n and add the key-0 Unknown member."""
    dim = dim.reset_index(drop=True)
    dim.insert(0, key, range(1, len(dim) + 1))
    unk = {c: (0 if c == key else (UNKNOWN if dim[c].dtype == object or dim[c].dtype == "string" else pd.NA))
           for c in dim.columns}
    return pd.concat([pd.DataFrame([unk]), dim], ignore_index=True)


def _lookup(values: pd.Series, dim: pd.DataFrame, cols, key: str) -> pd.Series:
    """Map natural-key columns to the surrogate key; anything unmatched -> 0."""
    m = dim.drop_duplicates(cols).set_index(cols)[key]
    idx = pd.MultiIndex.from_frame(values) if isinstance(values, pd.DataFrame) else values
    return pd.Series(m.reindex(idx).values, index=values.index).fillna(0).astype("int32")


# ---------------------------------------------------------------- dimensions
def dim_airline(s: pd.DataFrame) -> pd.DataFrame:
    cols = ["id", "name", "alias", "iata", "icao", "callsign", "country", "active"]
    of = pd.read_csv(RAW / "openflights" / "airlines.dat", names=cols, dtype=str,
                     na_values=["\\N", "", "-"], keep_default_na=False)
    country = (of[of["iata"].notna()].sort_values("active", ascending=False)
               .drop_duplicates("iata").set_index("iata")["country"])
    d = (s.groupby("airline", as_index=False).agg(iata=("airline_iata", "first"), reviews=("review_id", "size")))
    d["country"] = d["iata"].map(country)
    d["alliance"] = d["iata"].map(ALLIANCE).fillna("Unaligned")
    d["hub_city"] = d["iata"].map(HUBS)
    d["is_gulf_carrier"] = d["iata"].isin(GULF)
    d["is_low_cost"] = d["iata"].isin(LOW_COST)
    d["peer_group"] = d["iata"].map(lambda c: "Hub peers" if c in HUB_PEERS
                                    else "Other Gulf" if c in GULF else "Other")
    d = d.sort_values("reviews", ascending=False).drop(columns="reviews")
    return _with_unknown(d, "airline_key")


def dim_city(s: pd.DataFrame) -> pd.DataFrame:
    frames = [s[[f"{r}_city", f"{r}_country"]].set_axis(["city", "country_code"], axis=1)
              for r in ("origin", "transit", "destination")]
    d = pd.concat(frames).dropna().drop_duplicates()
    cn = pd.read_csv(RAW / "ourairports" / "countries.csv", dtype=str, keep_default_na=False)
    cn = cn.set_index("code")
    d["country"] = d["country_code"].map(cn["name"])
    d["region"] = d["country_code"].map(lambda c: "Middle East" if c in MIDDLE_EAST
                                        else CONTINENT.get(cn["continent"].get(c), None))
    # coordinates: the biggest commercial airport in that city
    ap = pd.read_parquet(SILVER.parent / "bronze" / "ourairports__airports.parquet")
    ap = ap[ap["type"].isin(["large_airport", "medium_airport"])].copy()
    ap["city"] = ap["municipality"].str.replace(r"\s*\(.*?\)", "", regex=True).str.split(",").str[0].str.strip()
    ap = ap.sort_values("type").drop_duplicates(["city", "iso_country"])
    ap = ap.rename(columns={"iso_country": "country_code"})[["city", "country_code", "latitude_deg", "longitude_deg"]]
    d = d.merge(ap, on=["city", "country_code"], how="left").rename(
        columns={"latitude_deg": "lat", "longitude_deg": "lon"})
    d["lat"] = pd.to_numeric(d["lat"]).round(4)
    d["lon"] = pd.to_numeric(d["lon"]).round(4)
    return _with_unknown(d.sort_values(["country", "city"]), "city_key")


def dim_date(s: pd.DataFrame) -> pd.DataFrame:
    lo = min(s["review_date"].min(), s["date_flown"].min()).replace(month=1, day=1)
    days = pd.date_range(lo, s["review_date"].max() + pd.offsets.YearEnd(0), freq="D")
    d = pd.DataFrame({"date": days})
    d.insert(0, "date_key", d["date"].dt.strftime("%Y%m%d").astype("int32"))
    d["year"] = d["date"].dt.year.astype("int16")
    d["quarter"] = "Q" + d["date"].dt.quarter.astype(str)
    d["month"] = d["date"].dt.month.astype("int8")
    d["month_name"] = d["date"].dt.strftime("%b")
    d["year_month"] = d["date"].dt.strftime("%Y-%m")
    unk = pd.DataFrame([{"date_key": 0, "date": pd.NaT, "year": pd.NA, "quarter": UNKNOWN,
                         "month": pd.NA, "month_name": UNKNOWN, "year_month": UNKNOWN}])
    return pd.concat([unk, d], ignore_index=True)


def dim_simple(values, key, col, order=None):
    vals = order or sorted(pd.Series(values).dropna().unique())
    return _with_unknown(pd.DataFrame({col: vals}), key)


def _aircraft_family(a: str):
    """First aircraft mentioned -> family: 'Boeing 777-300ER / A380' -> 'Boeing 777'."""
    if not isinstance(a, str):
        return None
    a = a.upper()
    m = re.search(r"\bA\s?-?(3[0-9]{2})", a) or re.search(r"AIRBUS\s?A?(3[0-9]{2})", a)
    b = re.search(r"(?:BOEING|\bB)\s?-?(7[0-9]7)", a)
    if b and (not m or b.start() < m.start()):
        return f"Boeing {b.group(1)}" if b.group(1) in {"707", "717", "727", "737", "747", "757",
                                                         "767", "777", "787"} else None
    if m:  # also handles ICAO type codes: A332 -> A330, A388 -> A380, A359 -> A350
        n = m.group(1)
        if n in {"318", "319", "320", "321"}:
            return "Airbus A320 family"
        if n == "310":
            return "Airbus A310"
        fam = {"30": "Airbus A300", "33": "Airbus A330", "34": "Airbus A340",
               "35": "Airbus A350", "38": "Airbus A380"}.get(n[:2])
        return fam
    for k, v in {"EMBRAER": "Embraer E-jet", "E190": "Embraer E-jet", "E195": "Embraer E-jet",
                 "E175": "Embraer E-jet", "CRJ": "Bombardier CRJ", "DASH": "Bombardier Dash 8",
                 "Q400": "Bombardier Dash 8", "ATR": "ATR 42/72", "MD-": "McDonnell Douglas MD"}.items():
        if k in a:
            return v
    return None


WIDEBODY = {"Airbus A330", "Airbus A340", "Airbus A350", "Airbus A380", "Boeing 747", "Boeing 767",
            "Boeing 777", "Boeing 787", "Airbus A300", "Airbus A310"}


def dim_aircraft(s: pd.DataFrame) -> pd.DataFrame:
    fam = s["aircraft"].map(_aircraft_family).dropna().unique()
    d = pd.DataFrame({"family": sorted(fam)})
    d["body_type"] = d["family"].map(lambda f: "Widebody" if f in WIDEBODY else "Narrowbody/regional")
    return _with_unknown(d, "aircraft_key")


def dim_aspect() -> pd.DataFrame:
    d = pd.DataFrame([(k, v[0], v[1]) for k, v in ASPECTS.items()],
                     columns=["aspect", "aspect_label", "journey_stage"])
    d.insert(0, "aspect_key", range(1, len(d) + 1))
    return d


# ---------------------------------------------------------------- facts
def fact_review(s, dims):
    f = pd.DataFrame({"review_id": s["review_id"]})
    f["airline_key"] = _lookup(s["airline"], dims["dim_airline"], "airline", "airline_key")
    to_key = lambda d: d.dt.strftime("%Y%m%d").fillna("0").astype("int32")
    f["review_date_key"] = to_key(s["review_date"])
    f["flown_month_key"] = to_key(s["date_flown"])
    f["cabin_key"] = _lookup(s["cabin"], dims["dim_cabin"], "cabin", "cabin_key")
    f["traveller_key"] = _lookup(s["traveller_type"], dims["dim_traveller"], "traveller_type", "traveller_key")
    f["aircraft_key"] = _lookup(s["aircraft"].map(_aircraft_family), dims["dim_aircraft"], "family", "aircraft_key")
    for r in ("origin", "transit", "destination"):
        f[f"{r}_city_key"] = _lookup(s[[f"{r}_city", f"{r}_country"]].set_axis(["city", "country_code"], axis=1),
                                     dims["dim_city"], ["city", "country_code"], "city_key")
    f["has_route"] = s["route_raw"].notna()
    f["is_connecting"] = s["n_transits"].fillna(0).gt(0)
    f["verified"] = s["verified"]
    f["source"] = s["source"]
    f["overall_rating"] = s["overall_rating"]
    for a in ASPECTS:
        f[a] = s[a]
    f["recommended"] = s["recommended"]
    f["review_words"] = s["review_text"].str.split().str.len().astype("int32")
    return f


def fact_aspect_rating(f, dim_asp):
    long = f.melt(id_vars=["review_id", "airline_key", "review_date_key", "cabin_key", "recommended"],
                  value_vars=list(ASPECTS), var_name="aspect", value_name="rating").dropna(subset=["rating"])
    long["aspect_key"] = long["aspect"].map(dim_asp.set_index("aspect")["aspect_key"]).astype("int8")
    return long.drop(columns="aspect")[["review_id", "aspect_key", "airline_key", "review_date_key",
                                         "cabin_key", "rating", "recommended"]]


# ---------------------------------------------------------------- tests
def run_tests(s, dims, facts):
    f, fa = facts["fact_review"], facts["fact_aspect_rating"]
    t = [("fact_review grain: one row per silver review",
          len(f) == len(s) and f["review_id"].is_unique),
         ("fact_aspect_rating grain: one row per review x aspect",
          not fa.duplicated(["review_id", "aspect_key"]).any()),
         ("fact_aspect_rating rows = non-null aspect ratings in silver",
          len(fa) == int(s[list(ASPECTS)].notna().sum().sum()))]
    fks = {"airline_key": "dim_airline", "cabin_key": "dim_cabin", "traveller_key": "dim_traveller",
           "aircraft_key": "dim_aircraft", "origin_city_key": "dim_city", "transit_city_key": "dim_city",
           "destination_city_key": "dim_city", "review_date_key": "dim_date", "flown_month_key": "dim_date"}
    for fk, dim in fks.items():
        k = dims[dim].columns[0]
        t.append((f"every fact_review.{fk} exists in {dim}", f[fk].isin(dims[dim][k]).all()))
    t.append(("every dimension has a unique key", all(d.iloc[:, 0].is_unique for d in dims.values())))
    t.append(("no review lost its airline (airline_key 0 never used)", (f["airline_key"] != 0).all()))
    t.append(("city resolved for >95% of origins among reviews with a route",
              (f.loc[f["has_route"], "origin_city_key"] != 0).mean() > 0.95))
    t.append(("recommend count matches silver", int(f["recommended"].sum()) == int(s["recommended"].sum())))
    return pd.DataFrame(t, columns=["test", "passed"])


def build():
    s = pd.read_parquet(SILVER / "reviews.parquet")
    dims = {
        "dim_airline": dim_airline(s),
        "dim_city": dim_city(s),
        "dim_date": dim_date(s),
        "dim_cabin": dim_simple(None, "cabin_key", "cabin",
                                ["Economy", "Premium Economy", "Business", "First"]),
        "dim_traveller": dim_simple(None, "traveller_key", "traveller_type",
                                    ["Solo Leisure", "Couple Leisure", "Family Leisure", "Business"]),
        "dim_aircraft": dim_aircraft(s),
        "dim_aspect": dim_aspect(),
    }
    fr = fact_review(s, dims)
    facts = {"fact_review": fr, "fact_aspect_rating": fact_aspect_rating(fr, dims["dim_aspect"])}
    tests = run_tests(s, dims, facts)
    print(tests.to_string(index=False))
    if not tests["passed"].all():
        raise SystemExit("Gold tests failed; nothing written.")
    GOLD.mkdir(parents=True, exist_ok=True)
    for name, d in {**dims, **facts}.items():
        d.to_parquet(GOLD / f"{name}.parquet", index=False, compression="zstd")
    s[["review_id", "review_title", "review_text"]].to_parquet(GOLD / "review_text.parquet", index=False,
                                                               compression="zstd", compression_level=15)
    lines = ["# Gold build report", "", "| table | rows | columns |", "|---|---:|---:|"]
    for name, d in {**dims, **facts}.items():
        lines.append(f"| `{name}` | {len(d):,} | {d.shape[1]} |")
    lines.append(f"| `review_text` | {len(s):,} | 3 |")
    lines += ["", "## Tests", "", tests.assign(passed=tests["passed"].map({True: "pass", False: "FAIL"}))
              .to_markdown(index=False), ""]
    (REPORTS / "gold_build_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:14]))
    return dims, facts


if __name__ == "__main__":
    build()
