# Text analysis findings: what the ratings do not capture

_Five hub peers, Jul 2015 – Jun 2019. Code: `src/text_aspects.py` (extraction), `src/text_analysis.py` (analysis). Narrative: `notebooks/04_text_analysis.ipynb`. Tables: `text_results.md`._

## Method in one paragraph
Every sentence of every review is tagged with any of 16 journey aspects by keyword patterns, including 9 the Skytrax form has no rating for (delays, connections, baggage, check-in, customer service, boarding, security, lounge, cleanliness). Each sentence is scored by a domain sentiment model: TF-IDF + logistic regression trained on 75,172 whole reviews with *recommended* as a weak label and airline names masked (review-level holdout AUC 0.975). Claude labelled 200 random sentences by hand as a gold set: 120 for development and 80 as a test set, labelled before seeing model output.

## Validation (80-sentence test sample)
| | VADER (lexicon) | Domain model |
|---|---:|---:|
| Accuracy on clearly positive / negative sentences | 56% | **79%** |
| Recall of negative sentences | 48% | **75%** |
| Precision of negative sentences | 84% | 77% |

Aspect detection: precision 95%, recall 67% (misses implicit mentions such as "she" for a flight attendant). Mention rates are a lower bound, but the same rule applies to every airline.

## Findings
**1. The operational side of the trip is where Emirates and Etihad fall behind.** Share of reviews with a negative mention:

| Topic | Emirates | Etihad | Qatar | Singapore | Turkish |
|---|---:|---:|---:|---:|---:|
| Customer service & refunds* | 18% | 26% | 8% | 9% | 26% |
| Delays & cancellations* | 15% | 20% | 10% | 8% | 30% |
| Baggage* | 11% | 17% | 6% | 5% | 18% |
| Connection & transfer* | 10% | 15% | 9% | 5% | 23% |
| Cabin crew | 25% | 26% | 10% | 16% | 13% |

\* not on the Skytrax rating form.

Emirates draws about twice Qatar's rate of negative mentions on customer service and baggage, and 2.5 times on cabin crew. Etihad is about three times Qatar on customer service and baggage.

**2. Connecting passengers complain about disruption recovery.** Emirates and Etihad combined, connecting via own hub (n=1,091) vs point-to-point (n=748): transfer +12 pp, customer service & refunds +11 pp, delays +8 pp, baggage +8 pp. Entertainment and Wi-Fi do not change.

**3. The text explains about 45% of the hub penalty the ratings left unexplained.** Logistic regression on the five peers (n=3,926):

| Controls | Effect of connecting via own hub |
|---|---|
| airline, cabin, traveller type, aspect ratings | −4.2 pp (95% CI −6.0 to −2.4) |
| + negative mentions of operational topics | −2.3 pp (95% CI −4.1 to −0.6), p = 0.009 |

Holding everything else fixed, a negative mention of customer service goes with −11.5 pp of recommenders, baggage −5.6 pp, delays −3.4 pp. A negative mention of the transfer itself adds nothing once those are in: a bad transfer hurts through what follows it.

## Implication
Hub carriers can win back connecting passengers by fixing what happens after a disruption (proactive rebooking, bag tracking, fast refunds), not only the cabin product.

## Tried and dropped
A distinctive-words comparison of Emirates' and Etihad's transfer sentences against Qatar's (log-odds ratio with informative Dirichlet prior): no word reached |z| > 1 because there are too few transfer sentences per airline, so it is not reported.

## Limitations
Keyword recall 67%; the sentiment model is wrong on about one sentence in five; one annotator (an LLM) on 200 sentences; self-selected reviews; associations, not causes. An LLM extractor (`src/llm_aspects.py`) is ready as an upgrade and scores itself on the same test sample, but was not run here because the build environment had no API key.
