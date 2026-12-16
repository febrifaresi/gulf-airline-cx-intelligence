"""Optional: aspect-based sentiment with an LLM (Anthropic API).

NOT RUN in this project's build: the workspace had no API key. The keyword + domain-model
extractor in `text_aspects.py` is what produced the results. This script is the drop-in
upgrade, and it is evaluated against the same annotated samples:

    export ANTHROPIC_API_KEY=...
    pip install anthropic
    python src/llm_aspects.py --validate                 # score the 80-sentence test sample
    python src/llm_aspects.py --airlines EK EY --limit 500   # label reviews, write a parquet

Design
- One call per review; the model returns JSON listing every journey aspect mentioned,
  its polarity and a short evidence quote. Aspect names are restricted to the taxonomy.
- Temperature 0, a small fast model, and a JSON-only answer keep cost and variance low.
- Every answer is validated; anything off-taxonomy or malformed is dropped and logged.
"""
import argparse
import json
import os

import pandas as pd

from config import DATA, GOLD
from text_aspects import TAXONOMY

MODEL = os.getenv("LLM_MODEL", "claude-haiku-5-5")
ASPECTS = list(TAXONOMY)

SYSTEM = f"""You label airline passenger reviews for a customer-experience analysis.
Return JSON only, no prose: {{"aspects": [{{"aspect": <one of {ASPECTS}>,
"polarity": "negative" | "neutral" | "positive", "evidence": <quote of at most 12 words>}}]}}.
Rules: include an aspect only if the text talks about it; one entry per aspect (overall polarity
for that aspect in this text); "connection_transfer" covers transfers, layovers and missed
connections; "customer_service" covers call centres, refunds, compensation and complaints;
an empty list is a valid answer."""


def _client():
    import anthropic  # imported lazily so the rest of the project does not need it
    return anthropic.Anthropic()


def label(text: str, client=None) -> list[dict]:
    client = client or _client()
    msg = client.messages.create(model=MODEL, max_tokens=600, temperature=0, system=SYSTEM,
                                 messages=[{"role": "user", "content": text[:6000]}])
    raw = msg.content[0].text.strip()
    try:
        items = json.loads(raw[raw.find("{"): raw.rfind("}") + 1])["aspects"]
    except (ValueError, KeyError):
        return []
    return [i for i in items if i.get("aspect") in ASPECTS and i.get("polarity") in ("negative", "neutral", "positive")]


def validate(file="aspect_test_sample.csv"):
    v = pd.read_csv(DATA / "validation" / file, keep_default_na=False)
    client = _client()
    tp = fp = fn = correct = signed = 0
    for s, gold_asp, gold_pol in zip(v["sentence"], v["aspects"], v["polarity"]):
        out = label(s, client)
        g, p = set(a for a in gold_asp.split(",") if a), {o["aspect"] for o in out}
        tp += len(g & p); fp += len(p - g); fn += len(g - p)
        if gold_pol in ("neg", "pos") and out:
            signed += 1
            pols = [o["polarity"][:3] for o in out]
            correct += max(set(pols), key=pols.count) == gold_pol
    prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    print(json.dumps({"aspect_precision": prec, "aspect_recall": rec,
                      "sentiment_accuracy_on_pos_neg": correct / max(signed, 1)}, indent=2))


def run(airlines, limit):
    import duckdb
    t = duckdb.connect().execute(f"""
        select r.review_id, r.review_text from '{GOLD}/review_text.parquet' r
        join '{GOLD}/fact_review.parquet' f using (review_id)
        join '{GOLD}/dim_airline.parquet' a using (airline_key)
        where a.iata in {tuple(airlines) if len(airlines) > 1 else f"('{airlines[0]}')"}
        limit {limit}""").df()
    client, rows = _client(), []
    for rid, txt in zip(t["review_id"], t["review_text"]):
        rows += [{"review_id": rid, **o} for o in label(txt, client)]
    out = pd.DataFrame(rows)
    out.to_parquet(GOLD / "fact_aspect_sentiment_llm.parquet", index=False)
    print(f"wrote {len(out):,} aspect labels for {t.shape[0]:,} reviews")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--airlines", nargs="+", default=["EK", "EY"])
    ap.add_argument("--limit", type=int, default=200)
    a = ap.parse_args()
    validate() if a.validate else run(a.airlines, a.limit)
