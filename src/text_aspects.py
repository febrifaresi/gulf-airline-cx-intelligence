"""Aspect-based sentiment from review text, for every review.

Each review is split into sentences. A sentence is tagged with every journey aspect whose
keywords it contains, and scored with VADER (a rule-based sentiment model, extended with
a few airline words). Review x aspect sentiment = mean score of the sentences that mention it.

Why not only the six Skytrax ratings? The form has no field for delays, connections,
baggage, check-in or customer service, which are exactly the things a connecting passenger
can suffer. Text fills that gap.

Output: data/gold/fact_aspect_sentiment.parquet  (grain: review x text aspect)
        data/gold/dim_text_aspect.parquet
Run:    python src/text_aspects.py
"""
import re

import numpy as np
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from config import GOLD

# aspect -> (label, journey stage, keyword regex). Order = journey order.
TAXONOMY = {
    "check_in": ("Check-in & bag drop", "Airport (departure)",
                 r"check[- ]?in|bag drop|check[- ]in counter|online check|\bqueue|boarding pass(?:es)? (?:at|from) the (?:counter|desk)"),
    "security_immigration": ("Security & immigration", "Airport (departure)",
                             r"security|immigration|passport control|customs"),
    "lounge": ("Lounge", "Airport (departure)", r"lounge"),
    "boarding": ("Boarding & gate", "Airport (departure)",
                 r"boarding|\bgate\b|\bgates\b|bus to the (?:aircraft|plane)|remote stand|jet ?bridge|air ?bridge"),
    "delay_cancellation": ("Delays & cancellations", "Operations",
                           r"delay|delayed|cancel+ed|cancel+ation|\blate\b|on time|punctual|diverted|reschedul|re-schedul|reticket|re-ticket|schedule change"),
    "connection_transfer": ("Connection & transfer", "Hub transfer",
                            r"connection|connecting|transfer|transit|layover|stopover|\bmct\b|missed (?:my|our|the) (?:flight|connection)"),
    "cabin_crew": ("Cabin crew", "In-flight service",
                   r"\bcrew\b|cabin staff|flight attendant|stewardess|steward\b|purser|\bfas?\b|attendants?|hostess"),
    "seat": ("Seat & space", "In-flight product",
             r"\bseats?\b|legroom|leg room|recline|cramped|flat ?bed|\bbed\b|10[- ]abreast|3-4-3|knee"),
    "food_bev": ("Food & drink", "In-flight service",
                 r"\bfood\b|\bmeals?\b|drinks?|\bwine\b|champagne|snacks?|breakfast|dinner|lunch|catering|menu"),
    "entertainment": ("Entertainment", "In-flight product",
                      r"entertainment|\bife\b|\bice\b|movies?|films?|\bscreens?\b|headphones?"),
    "wifi": ("Wi-Fi", "In-flight product", r"wi-?fi|internet|connectivity"),
    "cleanliness": ("Cleanliness & toilets", "In-flight product",
                    r"\bclean|dirty|toilets?|lavator|restrooms?|filthy"),
    "baggage": ("Baggage", "Airport (arrival)",
                r"baggage|luggage|suitcase|\bbags?\b (?:was|were|did|lost|damaged|arrived|delayed)|carousel|belt"),
    "ground_staff": ("Ground staff", "Airport (departure)",
                     r"ground staff|airport staff|transfer desk|desk staff|\bagents?\b|counter staff|staff at the (?:airport|counter|desk|gate)|(?:airport|ground) (?:employees|personnel)|supervisor|duty manager"),
    "customer_service": ("Customer service & refunds", "Before & after the trip",
                         r"customer service|customer care|call cent|\bphone|refund|compensation|complain|complaint|e-?mail|helpline|hotline|voucher|goodwill|\bclaim"),
    "price_value": ("Price & value", "Overall",
                    r"\bprice|value for money|\bfares?\b|expensive|\bcheap|worth"),
}
PATTERNS = {k: re.compile(v[2], re.IGNORECASE) for k, v in TAXONOMY.items()}

# Airline words VADER does not know or misjudges (VADER scale is about -4..+4).
LEXICON = {"delayed": -1.6, "delay": -1.3, "delays": -1.5, "cancelled": -1.8, "canceled": -1.8,
           "cancellation": -1.5, "missed": -1.2, "stranded": -2.2, "cramped": -1.6, "chaotic": -2.0,
           "chaos": -2.0, "queue": -0.6, "queues": -0.9, "queuing": -0.8, "inedible": -2.5,
           "stale": -1.3, "broken": -1.6, "smelly": -1.8, "filthy": -2.4, "rude": -2.2,
           "unhelpful": -2.0, "punctual": 1.6, "efficient": 1.6, "spacious": 1.6, "attentive": 1.8,
           "seamless": 1.8, "smooth": 1.4, "comfy": 1.6, "tasty": 1.8, "legroom": 0.0,
           "recline": 0.0, "lounge": 0.0, "transit": 0.0}

NEG_T = 0.1  # |score| band treated as neutral (P(positive) between 0.45 and 0.55)
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


def analyzer():
    a = SentimentIntensityAnalyzer()
    a.lexicon.update(LEXICON)
    return a


def sentences(text: str):
    return [s.strip() for s in SENT_SPLIT.split(text or "") if len(s.strip()) > 3]


def tag(sentence: str):
    return [k for k, p in PATTERNS.items() if p.search(sentence)]


# ------------------------------------------------------------------ domain sentiment model
def airline_mask():
    """Regex that replaces airline names and codes with a placeholder, so the sentiment
    model cannot learn 'Etihad = negative' instead of learning language."""
    names = pd.read_parquet(GOLD / "dim_airline.parquet")["airline"].tolist()
    extra = ["Emirates", "Etihad", "Qatar", "Turkish", "Singapore", "SIA", "flydubai", "Ryanair",
             "easyJet", "Spirit", "United", "American", "Delta", "Lufthansa", "KLM"]
    words = sorted({w for w in names + extra if isinstance(w, str) and w != "Unknown"}, key=len, reverse=True)
    codes = r"\b(?:EK|EY|QR|TK|SQ|BA|AA|UA|DL|LH|AF|KL|QF|CX|FZ)\b"
    return re.compile("|".join(re.escape(w) for w in words) + "|" + codes, re.IGNORECASE)


def train_sentiment(exclude_review_ids=()):
    """TF-IDF (1-2 grams) + logistic regression on whole reviews, label = recommended.
    Weak supervision: the review-level label teaches which words carry polarity in airline
    language; the model is then applied sentence by sentence."""
    import duckdb
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import make_pipeline
    d = duckdb.connect().execute(f"""
        select t.review_id, t.review_text, f.recommended::int y
        from '{GOLD}/review_text.parquet' t join '{GOLD}/fact_review.parquet' f using (review_id)
        join '{GOLD}/dim_date.parquet' dd on dd.date_key = f.review_date_key
        where f.recommended is not null and dd.year >= 2010""").df()  # pre-2010 labels unreliable
    d = d[~d["review_id"].isin(set(exclude_review_ids))]
    mask = airline_mask()
    X = d["review_text"].str.replace(mask, " airline ", regex=True)
    Xtr, Xte, ytr, yte = train_test_split(X, d["y"], test_size=0.2, random_state=42, stratify=d["y"])
    pipe = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=200_000,
                                         sublinear_tf=True, strip_accents="unicode"),
                         LogisticRegression(C=4, max_iter=2000))
    pipe.fit(Xtr, ytr)
    auc = roc_auc_score(yte, pipe.predict_proba(Xte)[:, 1])
    pipe.fit(X, d["y"])  # refit on everything except the excluded reviews
    return pipe, {"n_reviews": len(d), "review_level_holdout_auc": auc}


def extract(texts: pd.DataFrame, model=None, sia=None) -> pd.DataFrame:
    """texts: review_id, review_text -> one row per (review, sentence, aspect) with two scores:
    `compound` from the domain model (2p - 1, range -1..1) and `vader` for comparison."""
    sia = sia or analyzer()
    recs = []
    for rid, txt in zip(texts["review_id"], texts["review_text"]):
        for i, s in enumerate(sentences(txt)):
            asp = tag(s)
            if asp:
                recs.append((rid, i, s, asp))
    if not recs:
        return pd.DataFrame(columns=["review_id", "sentence_no", "aspect", "compound", "vader"])
    sent = pd.DataFrame(recs, columns=["review_id", "sentence_no", "sentence", "aspects"])
    if model is not None:
        masked = sent["sentence"].str.replace(airline_mask(), " airline ", regex=True)
        sent["compound"] = 2 * model.predict_proba(masked)[:, 1] - 1
    else:
        sent["compound"] = np.nan
    sent["vader"] = [sia.polarity_scores(s)["compound"] for s in sent["sentence"]]
    out = sent.explode("aspects").rename(columns={"aspects": "aspect"})
    return out[["review_id", "sentence_no", "aspect", "compound", "vader"]]


def to_fact(sent: pd.DataFrame) -> pd.DataFrame:
    f = (sent.groupby(["review_id", "aspect"])
         .agg(mentions=("compound", "size"), sentiment=("compound", "mean"),
              min_sentiment=("compound", "min"), vader=("vader", "mean")).reset_index())
    # thresholds chosen on the dev sample: score <= -0.1 means P(positive) <= 0.45
    f["polarity"] = pd.cut(f["sentiment"], [-1.01, -NEG_T, NEG_T, 1.01], labels=["negative", "neutral", "positive"])
    f["is_negative"] = f["min_sentiment"] <= -NEG_T  # at least one negative sentence about the aspect
    return f


def dim_text_aspect() -> pd.DataFrame:
    d = pd.DataFrame([(k, v[0], v[1]) for k, v in TAXONOMY.items()],
                     columns=["text_aspect", "text_aspect_label", "journey_stage"])
    d["in_skytrax_form"] = d["text_aspect"].isin(["cabin_crew", "seat", "food_bev", "entertainment",
                                                   "wifi", "ground_staff", "price_value"])
    d.insert(0, "text_aspect_key", range(1, len(d) + 1))
    return d


def build():
    import joblib
    from config import DATA, ROOT
    texts = pd.read_parquet(GOLD / "review_text.parquet", columns=["review_id", "review_text"])
    held_out = pd.concat([pd.read_csv(DATA / "validation" / f) for f in
                          ["aspect_validation_sample.csv", "aspect_test_sample.csv"]])["review_id"]
    model, info = train_sentiment(exclude_review_ids=held_out)
    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump(model, ROOT / "models" / "sentiment_tfidf_lr.joblib")
    print(f"[ok] sentiment model: {info}")
    sent = extract(texts, model)
    fact = to_fact(sent)
    dim = dim_text_aspect()
    fact["text_aspect_key"] = fact["aspect"].map(dim.set_index("text_aspect")["text_aspect_key"]).astype("int8")
    fact = fact[["review_id", "text_aspect_key", "mentions", "sentiment", "min_sentiment", "polarity",
                 "is_negative", "vader"]]
    assert not fact.duplicated(["review_id", "text_aspect_key"]).any()
    assert fact["review_id"].isin(texts["review_id"]).all()
    fact.to_parquet(GOLD / "fact_aspect_sentiment.parquet", index=False, compression="zstd")
    dim.to_parquet(GOLD / "dim_text_aspect.parquet", index=False, compression="zstd")
    cover = fact["review_id"].nunique() / len(texts)
    print(f"[ok] fact_aspect_sentiment: {len(fact):,} rows, {cover:.1%} of reviews mention at least one aspect")
    return fact, dim


if __name__ == "__main__":
    build()


# ------------------------------------------------------------------ validation
def validate(file="aspect_test_sample.csv", model=None) -> dict:
    """Compare the extractor with an LLM-annotated sample in data/validation/.
    Aspect detection: micro precision / recall / F1 over (sentence, aspect) pairs.
    Sentiment: VADER vs the domain model, on the sentence's labelled polarity."""
    import joblib
    from config import DATA, ROOT
    v = pd.read_csv(DATA / "validation" / file, keep_default_na=False)
    model = model or joblib.load(ROOT / "models" / "sentiment_tfidf_lr.joblib")
    tp = fp = fn = 0
    per = {}
    for s_, gold in zip(v["sentence"], v["aspects"]):
        g = set(a for a in gold.split(",") if a)
        p_ = set(tag(s_))
        tp += len(g & p_); fp += len(p_ - g); fn += len(g - p_)
        for a in g | p_:
            d = per.setdefault(a, [0, 0, 0])
            d[0] += a in g and a in p_; d[1] += a in p_ and a not in g; d[2] += a in g and a not in p_
    prec, rec = tp / (tp + fp), tp / (tp + fn)
    sia = analyzer()
    to_pol = lambda x, t: pd.cut(x, [-1.01, -t, t, 1.01], labels=["neg", "neu", "pos"]).astype(str)
    v["vader"] = [sia.polarity_scores(x)["compound"] for x in v["sentence"]]
    v["domain"] = 2 * model.predict_proba(v["sentence"].str.replace(airline_mask(), " airline ", regex=True))[:, 1] - 1
    v["vader_pol"], v["domain_pol"] = to_pol(v["vader"], 0.05), to_pol(v["domain"], NEG_T)
    signed = v["polarity"].isin(["neg", "pos"])
    res = {"sample": file, "n_sentences": len(v), "aspect_precision": prec, "aspect_recall": rec,
           "aspect_f1": 2 * prec * rec / (prec + rec)}
    for m in ["vader", "domain"]:
        res[f"{m}_accuracy_on_pos_neg"] = float((v.loc[signed, "polarity"] == v.loc[signed, f"{m}_pol"]).mean())
        res[f"{m}_accuracy_3class"] = float((v["polarity"] == v[f"{m}_pol"]).mean())
        neg_pred, neg_true = v[f"{m}_pol"] == "neg", v["polarity"] == "neg"
        res[f"{m}_negative_precision"] = float((neg_pred & neg_true).sum() / max(neg_pred.sum(), 1))
        res[f"{m}_negative_recall"] = float((neg_pred & neg_true).sum() / neg_true.sum())
    res["per_aspect"] = pd.DataFrame(per, index=["tp", "fp", "fn"]).T.sort_values("tp", ascending=False)
    res["table"] = v
    return res
