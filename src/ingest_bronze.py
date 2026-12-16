"""Bronze layer: land every raw file as-is in Parquet, plus lineage metadata.

Rules for bronze
- No cleaning, no type casting: every column stays a string, exactly as in the source.
- Add lineage columns: _source, _source_file, _ingested_at, _row_hash.
- One Parquet file per source table: data/bronze/<source>__<table>.parquet

Run:  python src/ingest_bronze.py
"""
import hashlib
from datetime import datetime, timezone

import pandas as pd

from config import BRONZE, SOURCES


def _files_for(src: dict):
    folder = src["folder"]
    return [folder / f for f in src["files"]]


def _row_hash(df: pd.DataFrame) -> pd.Series:
    joined = df.fillna("").astype(str).agg("\x1f".join, axis=1)
    return joined.map(lambda s: hashlib.sha1(s.encode("utf-8")).hexdigest())


def ingest() -> pd.DataFrame:
    BRONZE.mkdir(parents=True, exist_ok=True)
    ingested_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    log = []
    for name, src in SOURCES.items():
        files = [f for f in _files_for(src) if f.exists()]
        if not files:
            print(f"[skip] {name}: no files found in {src['folder']}")
            continue
        for f in files:
            if f.suffix == ".xlsx":
                # calamine is much faster than openpyxl on a 130k-row sheet
                df = pd.read_excel(f, dtype=str, engine="calamine")
            else:
                df = pd.read_csv(f, dtype=str, keep_default_na=False, na_values=[""],
                                 encoding="utf-8", encoding_errors="replace")
            df.columns = [c.strip() for c in df.columns]
            df["_row_hash"] = _row_hash(df)
            df["_source"] = name
            df["_source_file"] = f.name
            df["_ingested_at"] = ingested_at
            table = f.name.split(".")[0].lower().replace(" ", "_")
            out = BRONZE / f"{name}__{table}.parquet"
            df.to_parquet(out, index=False, compression="zstd")  # keeps every file < 25 MB
            log.append({"source": name, "table": table, "rows": len(df),
                        "columns": df.shape[1] - 4, "file": out.name})
            print(f"[ok] {out.name}: {len(df):,} rows")
    return pd.DataFrame(log)


if __name__ == "__main__":
    ingest()
