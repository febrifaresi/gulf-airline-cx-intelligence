"""Data-quality profile of the bronze layer -> reports/data_quality_bronze.md

Generic checks per table: rows, nulls, distinct values, exact duplicates.
Review-specific checks: unparseable/out-of-range dates, ratings outside the
expected scale, duplicate review links, and peer-airline coverage.

Run:  python src/profile_bronze.py
"""
from datetime import date

import pandas as pd

from config import BRONZE, PEER_AIRLINES, REPORTS

META = ["_row_hash", "_source", "_source_file", "_ingested_at"]


def column_profile(df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in df.columns if c not in META]
    df = df[~df[cols].isna().all(axis=1)]  # ignore fully blank rows
    rows = []
    for c in cols:
        s = df[c]
        rows.append({
            "column": c,
            "null_%": round(s.isna().mean() * 100, 1),
            "distinct": s.nunique(dropna=True),
            "example": (str(s.dropna().iloc[0])[:40].replace("|", "/").replace("\n", " ")
                        if s.notna().any() else ""),
        })
    return pd.DataFrame(rows)


# Column names differ between the two Skytrax sources; map them to one vocabulary.
SCHEMAS = {
    "github": {"entity": None, "text": "content", "date": "date", "title": "title",
               "overall": "overall_rating",
               "aspects": None},  # aspects = every *_rating column except overall
    "kaggle": {"entity": "airline", "text": "customer_review", "date": "review_date",
               "title": None, "overall": "overall",
               "aspects": ["seat_comfort", "cabin_service", "food_bev", "entertainment",
                           "ground_service", "value_for_money"]},
}
PEER_DISPLAY = {"Emirates": "EK", "Etihad Airways": "EY", "Qatar Airways": "QR",
                "Turkish Airlines": "TK", "Singapore Airlines": "SQ", "flydubai": "FZ"}


def schema_for(df: pd.DataFrame):
    if "customer_review" in df:
        return SCHEMAS["kaggle"]
    if "content" in df:
        s = dict(SCHEMAS["github"])
        s["entity"] = "airline_name" if "airline_name" in df else "airport_name"
        s["aspects"] = [c for c in df.columns if c.endswith("_rating") and c != "overall_rating"]
        return s
    return None


def parse_dates(s: pd.Series) -> pd.Series:
    # Kaggle uses "8th May 2019"; strip the ordinal suffix before parsing.
    s = s.str.replace(r"(\d+)(st|nd|rd|th)\b", r"\1", regex=True)
    return pd.to_datetime(s, errors="coerce", format="mixed")


def review_checks(df: pd.DataFrame, sc: dict) -> list[str]:
    out = []
    blank = df.drop(columns=META).isna().all(axis=1)
    if blank.any():
        out.append(f"- Completely empty rows: {blank.sum():,} (the Excel export has a blank row "
                   "after every review). They are dropped before the checks below.")
    df = df[~blank]
    d = parse_dates(df[sc["date"]])
    bad = d.isna() | (d.dt.year < 2000) | (d > pd.Timestamp(date.today()))
    out.append(f"- Review date: {bad.sum():,} unparseable or out of range "
               f"(valid span {d[~bad].min():%Y-%m-%d} to {d[~bad].max():%Y-%m-%d})")
    for c, hi in [(sc["overall"], 10)] + [(a, 5) for a in sc["aspects"]]:
        if c not in df:
            continue
        v = pd.to_numeric(df[c], errors="coerce")
        oob, zeros = ((v < 0) | (v > hi)).sum(), (v == 0).sum()
        if oob or zeros:
            out.append(f"- `{c}`: {oob:,} outside 0-{hi}, {zeros:,} zeros "
                       "(zero likely means 'not rated', not a real score)")
    # GitHub `link` points to the airline/airport page, not the single review,
    # so it is not a key. Use a natural key instead.
    nk = [c for c in [sc["entity"], "author", sc["date"], sc["title"]] if c]
    out.append(f"- Duplicates on natural key ({', '.join(nk)}): {df.duplicated(nk).sum():,}")
    out.append(f"- Same review text posted twice for the same {sc['entity'].split('_')[0]}: "
               f"{df.duplicated([sc['entity'], sc['text']]).sum():,}")
    moji = df[sc["text"]].str.contains("\u00e2\u20ac|\u00e2\u0153|\u00c3", regex=True, na=False).sum()
    if moji:
        out.append(f"- Text with broken encoding (mojibake such as `â€™` for an apostrophe): {moji:,}")
    if "recommended" in df:
        out.append(f"- `recommended` values: {df['recommended'].value_counts(dropna=False).to_dict()}")
    return out


def peer_coverage(df: pd.DataFrame, sc: dict) -> pd.DataFrame:
    key = sc["entity"]
    peers = PEER_AIRLINES if key == "airline_name" else PEER_DISPLAY
    sub = df[df[key].isin(peers)]
    d = parse_dates(sub[sc["date"]])
    g = sub.assign(year=d.dt.year).groupby(key).agg(
        reviews=(key, "size"), first=("year", "min"), last=("year", "max"))
    return g.sort_values("reviews", ascending=False).reset_index()


def main():
    REPORTS.mkdir(exist_ok=True)
    lines = ["# Data quality report: bronze layer", "",
             f"_Generated {date.today():%d %b %Y} by `src/profile_bronze.py`._", ""]
    for f in sorted(BRONZE.glob("*.parquet")):
        df = pd.read_parquet(f)
        lines += [f"## `{f.stem}`", "",
                  f"{len(df):,} rows x {df.shape[1] - len(META)} columns", ""]
        lines += [column_profile(df).to_markdown(index=False), ""]
        sc = schema_for(df)
        if sc:  # a review table
            lines += ["**Checks**", ""] + review_checks(df, sc) + [""]
            if sc["entity"] in ("airline_name", "airline"):
                lines += ["**Peer airline coverage**", "",
                          peer_coverage(df, sc).to_markdown(index=False), ""]
    out = REPORTS / "data_quality_bronze.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
