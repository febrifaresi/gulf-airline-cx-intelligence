"""Silver layer: one clean, conformed, de-duplicated airline-review table.

    bronze/github_skytrax__airline + bronze/kaggle_skytrax__capstone_airline_reviews3
        -> silver/reviews.parquet

Steps (each is a function so the notebook can show them one at a time):
    1. conform_schema   one vocabulary, typed columns, rating 0 -> null
    2. clean_text_and_categories   mojibake repair, verified flag, airline names + IATA,
                                   cabin, traveller type, dates
    3. parse_routes     "A to B via C" -> origin / transit / destination (+ IATA)
    4. deduplicate      within each source, then across sources (Kaggle wins)
    5. run_tests        data tests; the build fails if any test fails

Run:  python src/silver_reviews.py
"""
import hashlib
import re

import numpy as np
import pandas as pd

from config import BRONZE, RAW, REPORTS, SILVER

# wifi is dropped: 1% filled in GitHub and absent from Kaggle.
ASPECTS = ["seat_comfort", "cabin_service", "food_bev", "entertainment",
           "ground_service", "value_for_money"]

GITHUB_MAP = {
    "airline_name": "airline_raw", "author": "author", "author_country": "author_country",
    "date": "review_date", "title": "review_title", "content": "review_text",
    "aircraft": "aircraft", "type_traveller": "traveller_type", "cabin_flown": "cabin",
    "route": "route_raw", "overall_rating": "overall_rating",
    "seat_comfort_rating": "seat_comfort", "cabin_staff_rating": "cabin_service",
    "food_beverages_rating": "food_bev", "inflight_entertainment_rating": "entertainment",
    "ground_service_rating": "ground_service",
    "value_money_rating": "value_for_money", "recommended": "recommended",
}
KAGGLE_MAP = {
    "airline": "airline_raw", "author": "author", "review_date": "review_date",
    "customer_review": "review_text", "aircraft": "aircraft",
    "traveller_type": "traveller_type", "cabin": "cabin", "route": "route_raw",
    "date_flown": "date_flown", "overall": "overall_rating",
    "seat_comfort": "seat_comfort", "cabin_service": "cabin_service", "food_bev": "food_bev",
    "entertainment": "entertainment", "ground_service": "ground_service",
    "value_for_money": "value_for_money", "recommended": "recommended",
}
COLUMNS = ["source", "airline_raw", "author", "author_country", "review_date", "review_title",
           "review_text", "aircraft", "traveller_type", "cabin", "route_raw", "date_flown",
           "overall_rating", *ASPECTS, "recommended"]


# ---------------------------------------------------------------- step 1
def conform_schema() -> tuple[pd.DataFrame, dict]:
    g = pd.read_parquet(BRONZE / "github_skytrax__airline.parquet")
    k = pd.read_parquet(BRONZE / "kaggle_skytrax__capstone_airline_reviews3.parquet")
    stats = {"bronze_github": len(g), "bronze_kaggle": len(k)}

    k = k.dropna(how="all", subset=list(KAGGLE_MAP))      # blank spacer rows
    stats["kaggle_after_blank_rows"] = len(k)

    g = g.rename(columns=GITHUB_MAP).assign(source="github")
    k = k.rename(columns=KAGGLE_MAP).assign(source="kaggle")
    df = pd.concat([g, k], ignore_index=True).reindex(columns=COLUMNS)

    df["overall_rating"] = pd.to_numeric(df["overall_rating"], errors="coerce").round().astype("Int8")
    for c in ASPECTS:
        v = pd.to_numeric(df[c], errors="coerce")
        df[c] = v.where(v.between(1, 5)).astype("Int8")    # 0 = "not rated" -> null
    df["recommended"] = df["recommended"].map({"1": True, "yes": True, "0": False, "no": False}).astype("boolean")
    stats["stacked"] = len(df)
    return df, stats


# ---------------------------------------------------------------- step 2
def _key(s: pd.Series) -> pd.Series:
    """Lowercase alphanumerics only: 'Etihad Airways' and 'etihad-airways' -> 'etihadairways'."""
    return s.str.lower().str.replace(r"[^a-z0-9]", "", regex=True)


# Airlines whose name does not match OpenFlights exactly. Peer set checked by hand.
IATA_OVERRIDES = {
    "emirates": "EK", "etihadairways": "EY", "qatarairways": "QR", "turkishairlines": "TK",
    "singaporeairlines": "SQ", "flydubai": "FZ", "aircanadarouge": "RV", "deltaairlines": "DL",
    "klmroyaldutchairlines": "KL", "cathaypacificairways": "CX", "qantasairways": "QF",
    "norwegian": "DY", "airasia": "AK", "southwestairlines": "WN", "jetblueairways": "B6",
    "alaskaairlines": "AS", "virginatlanticairways": "VS", "britishairways": "BA",
    "airnewzealand": "NZ", "garudaindonesia": "GA", "thaiairways": "TG",
    "chinasouthernairlines": "CZ", "chinaeasternairlines": "MU", "hawaiianairlines": "HA",
    "aerlingus": "EI", "saudiarabianairlines": "SV", "saudia": "SV",
    "airindia": "AI", "iberia": "IB", "anaallnipponairways": "NH", "swissintlairlines": "LX",
    "sasscandinavian": "SK", "wowair": "WW", "aeromexico": "AM", "thomsonairways": "BY",
    "avianca": "AV", "gulfair": "GF", "royaljordanianairlines": "RJ",
    "ukraineinternational": "PS", "tigerair": "TR", "latamairlines": "LA", "indigo": "6E",
    "taromromanian": "RO",
}
# GitHub slugs that name the same airline differently from Kaggle.
AIRLINE_ALIASES = {
    "sasscandinavianairlines": "sasscandinavian", "indigoairlines": "indigo",
    "ukraineinternationalairlines": "ukraineinternational",
    "taromromanianairlines": "taromromanian",
}
CABIN = {"economy": "Economy", "economyclass": "Economy", "premiumeconomy": "Premium Economy",
         "businessclass": "Business", "business": "Business", "firstclass": "First", "first": "First"}
TRAVELLER = {"solo leisure": "Solo Leisure", "couple leisure": "Couple Leisure",
             "familyleisure": "Family Leisure", "family leisure": "Family Leisure",
             "business": "Business"}
VERIFIED_RE = re.compile(r"^\W*[a-zA-Z]?\W*(trip verified|verified review|not verified|unverified)\s*\|\s*",
                         re.IGNORECASE)


def _airline_codes() -> pd.DataFrame:
    cols = ["id", "name", "alias", "iata", "icao", "callsign", "country", "active"]
    of = pd.read_csv(RAW / "openflights" / "airlines.dat", names=cols, na_values=["\\N", "", "-"],
                     dtype=str, keep_default_na=False)
    of = of[of["iata"].str.fullmatch(r"[A-Z0-9]{2}", na=False)]
    of["key"] = _key(of["name"])
    # prefer active carriers when a name appears more than once
    return of.sort_values("active", ascending=False).drop_duplicates("key")[["key", "iata"]]


def clean_text_and_categories(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    import ftfy
    stats = {}
    before = df["review_text"].str.contains("â€|âœ|Ã|â\u009d", regex=True, na=False)
    for c in ["review_text", "route_raw", "author", "aircraft", "airline_raw"]:
        df[c] = df[c].map(lambda t: ftfy.fix_text(t) if isinstance(t, str) else t)
    after = df["review_text"].str.contains("â€|âœ|Ã|â\u009d", regex=True, na=False)
    stats["mojibake_fixed"] = int(before.sum() - after.sum())
    stats["mojibake_left"] = int(after.sum())

    # Kaggle text starts with "✅ Trip Verified |" or "Not Verified |": move it to a flag.
    m = df["review_text"].str.extract(VERIFIED_RE, expand=False).str.lower()
    df["verified"] = m.map({"trip verified": True, "verified review": True,
                            "not verified": False, "unverified": False}).astype("boolean")
    df["review_text"] = df["review_text"].str.replace(VERIFIED_RE, "", regex=True).str.strip()
    stats["verified_flag_set"] = int(df["verified"].notna().sum())

    # GitHub titles are a template ("<Airline> customer review"), so they carry no information.
    df.loc[df["review_title"].str.contains("customer review", case=False, na=False), "review_title"] = pd.NA

    # Airline: canonical display name + IATA code.
    df["airline_key"] = _key(df["airline_raw"]).replace(AIRLINE_ALIASES)
    kaggle_names = (df.loc[df.source == "kaggle", ["airline_key", "airline_raw"]]
                    .drop_duplicates("airline_key").set_index("airline_key")["airline_raw"])
    slug_names = df["airline_raw"].str.replace("-", " ").str.title()
    df["airline"] = df["airline_key"].map(kaggle_names).fillna(slug_names)
    codes = _airline_codes().set_index("key")["iata"]
    df["airline_iata"] = df["airline_key"].map(IATA_OVERRIDES).fillna(df["airline_key"].map(codes))
    stats["airlines"] = int(df["airline"].nunique())
    stats["reviews_with_iata_pct"] = round(df["airline_iata"].notna().mean() * 100, 1)

    df["cabin"] = _key(df["cabin"]).map(CABIN)
    df["traveller_type"] = df["traveller_type"].str.strip().str.lower().map(TRAVELLER)
    df["aircraft"] = df["aircraft"].str.strip().replace("", pd.NA)

    rd = df["review_date"].str.replace(r"(\d+)(st|nd|rd|th)\b", r"\1", regex=True)
    df["review_date"] = pd.to_datetime(rd, errors="coerce", format="mixed")
    bad = (df["review_date"].dt.year < 2000)
    df.loc[bad, "review_date"] = pd.NaT
    stats["bad_review_dates_nulled"] = int(bad.sum())
    # date_flown is month-level ("January 2017" or "2019-05-01 00:00:00").
    df["date_flown"] = pd.to_datetime(df["date_flown"], errors="coerce", format="mixed").dt.to_period("M").dt.to_timestamp()
    return df, stats


# ---------------------------------------------------------------- step 3
# Cities whose main airport sits in another municipality in OurAirports
# (e.g. BRU is "Zaventem", KUL is "Sepang"), or with common alternate names.
MAJOR_CITIES = {
    "london": ("London", "GB"), "paris": ("Paris", "FR"), "new york": ("New York", "US"),
    "nyc": ("New York", "US"), "brussels": ("Brussels", "BE"), "milan": ("Milan", "IT"),
    "kuala lumpur": ("Kuala Lumpur", "MY"), "frankfurt": ("Frankfurt", "DE"),
    "delhi": ("Delhi", "IN"), "new delhi": ("Delhi", "IN"), "washington": ("Washington", "US"),
    "washington dc": ("Washington", "US"), "ft lauderdale": ("Fort Lauderdale", "US"),
    "tokyo": ("Tokyo", "JP"), "osaka": ("Osaka", "JP"), "seoul": ("Seoul", "KR"),
    "shanghai": ("Shanghai", "CN"), "beijing": ("Beijing", "CN"), "guangzhou": ("Guangzhou", "CN"),
    "manila": ("Manila", "PH"), "oslo": ("Oslo", "NO"), "stockholm": ("Stockholm", "SE"),
    "moscow": ("Moscow", "RU"), "rome": ("Rome", "IT"), "venice": ("Venice", "IT"),
    "sao paulo": ("São Paulo", "BR"), "rio de janeiro": ("Rio de Janeiro", "BR"),
    "buenos aires": ("Buenos Aires", "AR"), "bangkok": ("Bangkok", "TH"),
    "jakarta": ("Jakarta", "ID"), "bali": ("Denpasar", "ID"), "denpasar": ("Denpasar", "ID"),
    "chicago": ("Chicago", "US"), "houston": ("Houston", "US"), "dubai": ("Dubai", "AE"),
    "abu dhabi": ("Abu Dhabi", "AE"), "doha": ("Doha", "QA"), "istanbul": ("Istanbul", "TR"),
    "singapore": ("Singapore", "SG"), "hong kong": ("Hong Kong", "HK"),
    "bangalore": ("Bengaluru", "IN"), "bengaluru": ("Bengaluru", "IN"), "bombay": ("Mumbai", "IN"),
    "kiev": ("Kyiv", "UA"), "kyiv": ("Kyiv", "UA"), "saigon": ("Ho Chi Minh City", "VN"),
    "ho chi minh": ("Ho Chi Minh City", "VN"), "montreal": ("Montreal", "CA"),
    "toronto": ("Toronto", "CA"), "vancouver": ("Vancouver", "CA"), "sydney": ("Sydney", "AU"),
    "melbourne": ("Melbourne", "AU"), "johannesburg": ("Johannesburg", "ZA"),
    "tel aviv": ("Tel Aviv", "IL"), "taipei": ("Taipei", "TW"), "berlin": ("Berlin", "DE"),
    "munich": ("Munich", "DE"), "zurich": ("Zurich", "CH"), "geneva": ("Geneva", "CH"),
    "dusseldorf": ("Düsseldorf", "DE"), "cologne": ("Cologne", "DE"),
    "glasgow": ("Glasgow", "GB"), "manchester": ("Manchester", "GB"),
    "birmingham": ("Birmingham", "GB"), "san francisco": ("San Francisco", "US"),
    "los angeles": ("Los Angeles", "US"), "la": ("Los Angeles", "US"),
}


def _norm_city(x: pd.Series | str):
    """'Guangzhou (Huadu)' -> 'guangzhou', 'Montréal' -> 'montreal', 'Honolulu, Oahu' -> 'honolulu'."""
    import unicodedata

    def one(v):
        if not isinstance(v, str):
            return None
        v = re.sub(r"\(.*?\)", "", v).split(",")[0].strip().lower()
        return "".join(c for c in unicodedata.normalize("NFKD", v) if not unicodedata.combining(c))
    return x.map(one) if isinstance(x, pd.Series) else one(x)


def _airport_index():
    a = pd.read_parquet(BRONZE / "ourairports__airports.parquet")
    a = a[a["iata_code"].str.fullmatch(r"[A-Z]{3}", na=False)].copy()
    a["city"] = a["municipality"].str.replace(r"\s*\(.*?\)", "", regex=True).str.split(",").str[0].str.strip()
    by_iata = a.sort_values("type").drop_duplicates("iata_code").set_index("iata_code")[["city", "iso_country"]]
    # for name/city lookups keep commercial airports only, large before medium
    c = a[a["type"].isin(["large_airport", "medium_airport"])].copy()
    c["rank"] = c["type"].map({"large_airport": 0, "medium_airport": 1})
    c["sched"] = (c["scheduled_service"] == "yes").astype(int)
    c = c.sort_values(["rank", "sched"], ascending=[True, False])
    c["city_n"] = _norm_city(c["municipality"])
    by_city = c.dropna(subset=["city_n"]).drop_duplicates("city_n").set_index("city_n")[["city", "iso_country"]]
    names = c[["iata_code", "name", "city", "iso_country"]].assign(name_l=_norm_city(c["name"]))
    return by_iata, by_city, names


def _resolve(token, by_iata, by_city, names):
    """Return (iata, city, country) for one place token. iata only when the airport is certain."""
    if not isinstance(token, str):
        return (None, None, None)
    t = re.sub(r"\(.*?\)|\bairport\b|\bintl\b|\binternational\b", "", token, flags=re.I).strip(" ,.")
    code = re.search(r"\b([A-Z]{3})$", t)  # "New York JFK" -> JFK
    if code and code.group(1) in by_iata.index:
        r = by_iata.loc[code.group(1)]
        return (code.group(1), r["city"], r["iso_country"])
    tl = _norm_city(t)
    if not tl:
        return (None, None, None)
    words = tl.split()
    for k in (tl, " ".join(words[:2]), words[0]):  # "london heathrow" -> "london"
        if k in MAJOR_CITIES or k in by_city.index:
            city, country = MAJOR_CITIES[k] if k in MAJOR_CITIES else by_city.loc[k]
            rest = tl[len(k):].strip()  # "heathrow" -> try to pin the exact airport
            iata = None
            if rest:
                hit = names[names["name_l"].str.contains(re.escape(rest), regex=True)
                            & (names["iso_country"] == country)]
                iata = hit.iloc[0]["iata_code"] if len(hit) == 1 else None
            return (iata, city, country)
    if len(tl) >= 5:  # a bare airport name, e.g. "Heathrow", "Gatwick", "Haneda"
        hit = names[names["name_l"].str.contains(re.escape(tl), regex=True)]
        if len(hit) == 1:
            r = hit.iloc[0]
            return (r["iata_code"], r["city"], r["iso_country"])
    return (None, None, None)


def _split_route(route: str):
    """'A to B via C' or 'A-B-C' -> (origin, destination, [transits])."""
    r = re.sub(r"\s+", " ", route.strip())
    m = re.match(r"(?i)^(.+?)\s+to\s+(.+?)(?:\s+via\s+(.+))?$", r)
    if m:
        via = re.split(r"(?i)\s+and\s+|\s*/\s*|\s*,\s*|\s+-\s+", m.group(3)) if m.group(3) else []
        return m.group(1), m.group(2), [v for v in via if v]
    parts = [x for x in re.split(r"\s*-\s*|\s+and\s+", r) if x]
    if len(parts) < 2:
        return None, None, []
    if len(parts) >= 3 and parts[0].lower() == parts[-1].lower():  # round trip: keep outbound half
        parts = parts[: len(parts) // 2 + 1]
    return parts[0], parts[-1], parts[1:-1]


def parse_routes(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    by_iata, by_city, names = _airport_index()
    cache = {}

    def place(tok):
        if tok is None:
            return (None, None, None)
        if tok not in cache:
            cache[tok] = _resolve(tok, by_iata, by_city, names)
        return cache[tok]

    rows = {}
    for route in df["route_raw"].dropna().unique():
        o, d, via = _split_route(route)
        po, pd_, pt = place(o), place(d), place(via[0] if via else None)
        rows[route] = {"origin_raw": o, "destination_raw": d, "transit_raw": via[0] if via else None,
                       "n_transits": len(via),
                       "origin_iata": po[0], "origin_city": po[1], "origin_country": po[2],
                       "destination_iata": pd_[0], "destination_city": pd_[1], "destination_country": pd_[2],
                       "transit_iata": pt[0], "transit_city": pt[1], "transit_country": pt[2]}
    parsed = pd.DataFrame.from_dict(rows, orient="index")
    df = df.join(parsed, on="route_raw")
    has = df["route_raw"].notna()
    stats = {
        "reviews_with_route": int(has.sum()),
        "origin_city_resolved_pct": round(df.loc[has, "origin_city"].notna().mean() * 100, 1),
        "destination_city_resolved_pct": round(df.loc[has, "destination_city"].notna().mean() * 100, 1),
        "connecting_reviews": int((df["n_transits"] > 0).sum()),
        "transit_city_resolved_pct": round(
            df.loc[df["n_transits"] > 0, "transit_city"].notna().mean() * 100, 1),
    }
    return df, stats


# ---------------------------------------------------------------- step 4
def _fingerprint(text: pd.Series, n: int = 300) -> pd.Series:
    return text.str.lower().str.replace(r"[^a-z0-9]", "", regex=True).str[:n]


def deduplicate(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Within each source: same airline + same text = scraping duplicate (keep the fullest row).
    Across sources: a GitHub review that also exists in Kaggle is dropped (Kaggle has the
    richer route / traveller fields), after copying GitHub-only fields onto the Kaggle row.
    Same author + same date is NOT enough on its own: people post outbound and return
    flights separately on the same day."""
    from difflib import SequenceMatcher
    stats = {}
    df = df.copy()
    df["fp"] = _fingerprint(df["review_text"])
    df["filled"] = df.notna().sum(axis=1)
    df = df.sort_values("filled", ascending=False)
    n0 = len(df)
    df = df.drop_duplicates(["source", "airline_key", "fp"])
    stats["within_source_duplicates_removed"] = n0 - len(df)

    g, k = df[df.source == "github"], df[df.source == "kaggle"]
    # match 1: identical text
    m_text = g.reset_index().merge(k.reset_index()[["index", "airline_key", "fp"]],
                                   on=["airline_key", "fp"], suffixes=("_g", "_k"))
    pairs = m_text[["index_g", "index_k"]]
    # match 2: same airline + author + date, and text at least 80% similar
    rest = g[~g.index.isin(pairs["index_g"])].reset_index()
    cand = rest.merge(k.reset_index()[["index", "airline_key", "author", "review_date", "fp"]],
                      on=["airline_key", "author", "review_date"], suffixes=("_g", "_k"))
    sim = [SequenceMatcher(None, a[:200], b[:200]).ratio() for a, b in zip(cand["fp_g"], cand["fp_k"])]
    cand = cand[np.array(sim) >= 0.8]
    pairs = pd.concat([pairs, cand[["index_g", "index_k"]]]).drop_duplicates("index_g")
    stats["cross_source_matches_text"] = len(m_text.drop_duplicates("index_g"))
    stats["cross_source_matches_fuzzy"] = len(pairs) - stats["cross_source_matches_text"]

    # enrich the Kaggle row with what only GitHub has
    gk = pairs.drop_duplicates("index_k").set_index("index_k")["index_g"]
    for col in ["author_country", "overall_rating", *ASPECTS]:
        fill = pd.Series(df.loc[gk.values, col].values, index=gk.index)
        df.loc[gk.index, col] = df.loc[gk.index, col].fillna(fill)
    stats["kaggle_rows_enriched_with_author_country"] = int(df.loc[gk.index, "author_country"].notna().sum())

    df = df.drop(index=pairs["index_g"])
    stats["cross_source_duplicates_removed"] = len(pairs)

    key = (df["source"] + "|" + df["airline_key"].fillna("") + "|" + df["author"].fillna("") + "|"
           + df["review_date"].astype(str) + "|" + df["fp"].fillna(""))
    # two reviews can share their first 300 characters (one template, two legs): add a counter
    key = key + "|" + key.groupby(key).cumcount().astype(str)
    df["review_id"] = key.map(lambda x: hashlib.sha1(x.encode()).hexdigest()[:16])
    df = df.drop(columns=["fp", "filled"]).sort_values(["review_date", "airline"]).reset_index(drop=True)
    stats["silver_rows"] = len(df)
    return df, stats


# ---------------------------------------------------------------- step 5
PEERS = ["Emirates", "Etihad Airways", "Qatar Airways", "Turkish Airlines", "Singapore Airlines", "flydubai"]


def run_tests(df: pd.DataFrame, stats: dict) -> pd.DataFrame:
    fp = _fingerprint(df["review_text"])
    in_range = lambda c, lo, hi: bool(df[c].dropna().between(lo, hi).all())
    expected_rows = (stats["bronze_github"] + stats["kaggle_after_blank_rows"]
                     - stats["within_source_duplicates_removed"] - stats["cross_source_duplicates_removed"])
    tests = [
        ("review_id is unique and never null", df["review_id"].is_unique and df["review_id"].notna().all()),
        ("row count reconciles with bronze minus removed rows", len(df) == expected_rows),
        ("no duplicate text for the same airline", not pd.concat([df["airline_key"], fp], axis=1).duplicated().any()),
        ("airline and review text never null", df["airline"].notna().all() and df["review_text"].notna().all()),
        ("overall rating within 1-10", in_range("overall_rating", 1, 10)),
        ("aspect ratings within 1-5", all(in_range(c, 1, 5) for c in ASPECTS)),
        ("review date between 2002 and 2019, <0.1% null",
         in_range("review_date", pd.Timestamp("2002-01-01"), pd.Timestamp("2019-12-31"))
         and df["review_date"].isna().mean() < 0.001),
        ("recommended filled for >95% of reviews", df["recommended"].notna().mean() > 0.95),
        ("cabin uses the fixed vocabulary", set(df["cabin"].dropna()) <= set(CABIN.values())),
        ("traveller type uses the fixed vocabulary", set(df["traveller_type"].dropna()) <= set(TRAVELLER.values())),
        ("no more than 5 reviews with broken encoding",
         df["review_text"].str.contains("\u00e2\u20ac|\u00c3", regex=True).sum() <= 5),
        ("every peer airline has an IATA code", df.loc[df["airline"].isin(PEERS), "airline_iata"].notna().all()),
        ("every peer airline has 1,000+ reviews except flydubai",
         (df[df["airline"].isin(PEERS[:-1])].groupby("airline").size() >= 1000).all()),
    ]
    return pd.DataFrame(tests, columns=["test", "passed"])


ORDER = ["review_id", "source", "airline", "airline_iata", "airline_raw", "airline_key", "author",
         "author_country", "review_date", "verified", "review_title", "review_text", "cabin",
         "traveller_type", "aircraft", "date_flown", "route_raw", "origin_raw", "transit_raw",
         "destination_raw", "n_transits", "origin_city", "origin_country", "origin_iata",
         "transit_city", "transit_country", "transit_iata", "destination_city",
         "destination_country", "destination_iata", "overall_rating", *ASPECTS, "recommended"]


def write_report(df, stats, tests):
    w = [("Bronze: GitHub airline reviews", stats["bronze_github"]),
         ("Bronze: Kaggle rows", stats["bronze_kaggle"]),
         ("− blank spacer rows in Kaggle Excel", stats["kaggle_after_blank_rows"] - stats["bronze_kaggle"]),
         ("= stacked reviews", stats["stacked"]),
         ("− duplicates within a source", -stats["within_source_duplicates_removed"]),
         ("− GitHub reviews already in Kaggle", -stats["cross_source_duplicates_removed"]),
         ("= silver reviews", stats["silver_rows"])]
    nulls = (df[ORDER].isna().mean() * 100).round(1).rename("null_%").reset_index().rename(columns={"index": "column"})
    peer = (df[df["airline"].isin(PEERS)].groupby("airline")
            .agg(reviews=("review_id", "size"), first=("review_date", "min"), last=("review_date", "max"),
                 recommend_rate=("recommended", "mean"), with_route=("route_raw", lambda s: s.notna().mean()))
            .sort_values("reviews", ascending=False))
    peer["first"] = peer["first"].dt.strftime("%Y-%m")
    peer["last"] = peer["last"].dt.strftime("%Y-%m")
    peer["recommend_rate"] = (peer["recommend_rate"] * 100).round(1).astype(str) + "%"
    peer["with_route"] = (peer["with_route"] * 100).round(1).astype(str) + "%"
    lines = [
        "# Silver build report: `data/silver/reviews.parquet`", "",
        f"_Generated by `src/silver_reviews.py`. {stats['silver_rows']:,} reviews, "
        f"{df['airline'].nunique()} airlines, {df['review_date'].min():%b %Y} – {df['review_date'].max():%b %Y}._", "",
        "## Row waterfall", "", pd.DataFrame(w, columns=["step", "rows"]).to_markdown(index=False), "",
        "## Data tests", "", tests.assign(passed=tests["passed"].map({True: "pass", False: "FAIL"})).to_markdown(index=False), "",
        "## Cleaning steps and numbers", "",
        f"- Encoding repaired with `ftfy` in {stats['mojibake_fixed']:,} reviews ({stats['mojibake_left']} left).",
        f"- Verification label (\"✅ Trip Verified |\") moved out of the text into `verified` for {stats['verified_flag_set']:,} reviews.",
        "- Rating 0 means \"not rated\" on Skytrax, so it is stored as null. `wifi` dropped (1% filled, absent from Kaggle).",
        "- GitHub review titles are a template (\"<Airline> customer review\"), so they are set to null.",
        f"- Airline names unified across sources (4 manual aliases); {stats['reviews_with_iata_pct']}% of reviews carry an IATA code.",
        f"- Routes parsed for {stats['reviews_with_route']:,} reviews: origin city resolved {stats['origin_city_resolved_pct']}%, "
        f"destination {stats['destination_city_resolved_pct']}%, transit {stats['transit_city_resolved_pct']}% "
        f"({stats['connecting_reviews']:,} connecting itineraries). An airport code is filled only when the airport is certain.",
        f"- Duplicates: {stats['within_source_duplicates_removed']:,} within a source (same airline + same text); "
        f"{stats['cross_source_duplicates_removed']:,} GitHub reviews also in Kaggle ({stats['cross_source_matches_text']:,} identical text, "
        f"{stats['cross_source_matches_fuzzy']} same author + date with ≥80% similar text). Same author + same date alone is not treated as a duplicate.",
        f"- GitHub `author_country` copied onto {stats['kaggle_rows_enriched_with_author_country']:,} matching Kaggle reviews before the GitHub copy was dropped.", "",
        "## Peer airlines", "", peer.to_markdown(), "",
        "## Column completeness", "", nulls.to_markdown(index=False), "",
    ]
    (REPORTS / "silver_build_report.md").write_text("\n".join(lines), encoding="utf-8")


def build():
    df, stats = conform_schema()
    for step in (clean_text_and_categories, parse_routes, deduplicate):
        df, s = step(df)
        stats.update(s)
        print(f"[ok] {step.__name__}: {s}")
    df = df[ORDER]
    tests = run_tests(df, stats)
    write_report(df, stats, tests)
    print(tests.to_string(index=False))
    if not tests["passed"].all():
        raise SystemExit("Data tests failed; silver table not written. See reports/silver_build_report.md")
    SILVER.mkdir(parents=True, exist_ok=True)
    df.to_parquet(SILVER / "reviews.parquet", index=False, compression="zstd", compression_level=15)
    print(f"[ok] wrote data/silver/reviews.parquet: {len(df):,} rows")
    return df, stats


if __name__ == "__main__":
    build()
