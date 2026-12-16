# EDA findings: Emirates and Etihad against their hub peers

_Source: gold layer (78,633 cleaned Skytrax reviews, 2002 – Jun 2019). Peer set: Emirates (EK), Etihad (EY), Qatar Airways (QR), Singapore Airlines (SQ), Turkish Airlines (TK). Every number comes from `src/eda.py`; tables in `eda_tables.md`._

## 1. The headline gap

| Airline | Reviews | Recommend rate | Mean overall (1-10) |
|---|---:|---:|---:|
| Qatar Airways | 1,446 | 78.9% | 7.5 |
| Singapore Airlines | 1,067 | 78.1% | 7.5 |
| Emirates | 1,801 | 54.9% | 5.8 |
| Turkish Airlines | 1,494 | 50.4% | 5.3 |
| Etihad | 1,290 | 35.2% | 4.4 |

## 2. Compare with the platform, not with zero
The share of reviewers who recommend *any* airline fell from 53% in 2014 to 31% in 2019 H1. Over the same years the share of verified reviews dropped from 100% (2016) to 83% (2019 H1), so the platform itself changed. A raw "Emirates fell from 64% to 37%" mostly repeats that drift.

Against the platform average for the same year (figure `01_recommend_vs_platform.png`):
- **Qatar and Singapore pulled away**, from +20 / +26 pp in 2014 to +43 / +41 pp in 2019 H1.
- **Emirates slid to the platform average**, from +12 pp in 2014 to 0 in 2018 (+6 in 2019 H1, n=104).
- **Etihad is below the platform every year** and fell to −21 pp in 2019 H1 (n=86).

## 3. Where Emirates loses: the aspects that matter most
Mean aspect ratings (1-5) against the best of QR / SQ / TK (figure `02_aspect_gaps.png`):

| Aspect | Link with recommending (ρ) | Emirates | Best peer | Gap |
|---|---:|---:|---:|---:|
| Value for money | 0.82 | 3.32 | 4.10 (QR) | −0.78 |
| Ground service | 0.77 | 3.13 | 4.01 (SQ) | −0.88 |
| Cabin staff service | 0.75 | 3.20 | 4.26 (QR) | −1.06 |
| Seat comfort | 0.71 | 3.49 | 3.97 (QR) | −0.48 |
| Food & beverages | 0.71 | 3.29 | 3.88 (SQ) | −0.59 |
| Inflight entertainment | 0.61 | 4.06 | 3.99 (SQ) | +0.07 |

Emirates leads only on entertainment, which is the aspect most weakly linked to recommending. Its biggest gaps are on cabin staff service and ground service, two of the most strongly linked. Etihad trails the best peer on every aspect, most on ground service (2.45 vs 4.01).

ρ is a Spearman correlation across all airlines (figure `04_aspect_association.png`). It is an association, not a cause; the aspects are correlated with each other, so the driver model tests them together.

## 4. The hub connection penalty
Recommend rate for a carrier's passengers who connect through its hub vs those flying point-to-point (figure `03_hub_connection_penalty.png`):

| Carrier via hub | Connecting | Point-to-point | Gap | p-value |
|---|---:|---:|---:|---:|
| Qatar via Doha | 79.0% (n=670) | 84.1% (n=290) | −5 pp | 0.063 |
| Singapore via Singapore | 70.8% (n=195) | 78.4% (n=408) | −8 pp | 0.040 |
| Emirates via Dubai | 46.5% (n=613) | 57.3% (n=487) | −11 pp | <0.001 |
| Etihad via Abu Dhabi | 28.3% (n=499) | 39.1% (n=281) | −11 pp | 0.002 |
| Turkish via Istanbul | 38.8% (n=601) | 59.4% (n=374) | −21 pp | <0.001 |

Connecting passengers also rate ground service lower (Emirates 2.98 vs 3.34). Caveat: connecting reviewers fly Business less often (Emirates 23% vs 31%), so part of the gap is cabin mix. The driver model controls for cabin.

## 5. Cabin and traveller type
- Business beats Economy for every carrier except Singapore, where the two are level (78.9% vs 78.7%). The Economy gap is largest at Etihad (27.9% Economy vs 49.6% Business) and Emirates (49.5% vs 65.4%).
- Traveller type matters less than cabin for Emirates and Etihad: the spread across traveller types is 9 and 5 pp, against 16 and 22 pp between Business and Economy. Turkish is the exception, with families least likely to recommend (36% vs 53% for couples).

## 6. Data caveats
- **Self-selected sample.** 24% of reviews give 1/10 and the distribution is J-shaped (figure `05_rating_distribution.png`). Levels are biased; comparisons between airlines and over time are more trustworthy.
- **Platform drift** (section 2): compare against the platform average.
- **No data after June 2019**: this is a pre-pandemic baseline. 2019 is a half year with about 100 reviews per carrier.
- Route is known for 59–68% of peer reviews.
- Skytrax added ground service, traveller type and route to its form in July 2015, and reviews before about 2009 are almost all recorded as "not recommended" (likely a form artefact). The driver model therefore uses Jul 2015 – Jun 2019 only.

## Questions for the model
1. With all aspects, cabin, traveller type and itinerary together, which aspects drive recommending most?
2. Does the hub penalty survive once cabin and aspect ratings are controlled for?
3. What do connecting passengers write about that the ratings do not capture (text / LLM step)?
