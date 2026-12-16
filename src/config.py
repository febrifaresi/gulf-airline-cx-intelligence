"""Project paths and source registry for the Gulf Airline CX Intelligence project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
BRONZE = DATA / "bronze"
SILVER = DATA / "silver"
GOLD = DATA / "gold"
REPORTS = ROOT / "reports"

# Each source: folder under data/raw, files to ingest, licence/attribution note.
SOURCES = {
    "github_skytrax": {
        "folder": RAW / "github_skytrax",
        "files": ["airline.csv.gz", "airport.csv", "lounge.csv", "seat.csv"],  # airline.csv gzipped (>25 MB)
        "origin": "https://github.com/quankiquanki/skytrax-reviews-dataset (scraped from airlinequality.com, 2002-2015)",
    },
    "kaggle_skytrax": {
        "folder": RAW / "kaggle_skytrax",
        "files": ["capstone_airline_reviews3.xlsx"],
        "origin": "https://www.kaggle.com/datasets/efehandanisman/skytrax-airline-reviews",
    },
    "ourairports": {
        "folder": RAW / "ourairports",
        "files": ["airports.csv"],
        "origin": "https://github.com/davidmegginson/ourairports-data (public domain)",
    },
}

# Peer set used for benchmarking (slugs as they appear in the GitHub source).
PEER_AIRLINES = {
    "emirates": "EK",
    "etihad-airways": "EY",
    "qatar-airways": "QR",
    "turkish-airlines": "TK",
    "singapore-airlines": "SQ",
    "flydubai": "FZ",
}
