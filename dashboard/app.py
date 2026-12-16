"""Gulf Airline CX Intelligence: Streamlit dashboard.

Run locally:   streamlit run dashboard/app.py
Data:          dashboard/data/ (exported by src/export_dashboard_data.py; no review text)
"""
import json
import math
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

DATA = Path(__file__).parent / "data"
REPO_URL = "https://github.com/febrifaresi/gulf-airline-cx-intelligence"

PEERS = ["EK", "EY", "QR", "SQ", "TK"]
NAMES = {"EK": "Emirates", "EY": "Etihad", "QR": "Qatar Airways", "SQ": "Singapore Airlines",
         "TK": "Turkish Airlines"}
HUBS = {"EK": "Dubai", "EY": "Abu Dhabi", "QR": "Doha", "SQ": "Singapore", "TK": "Istanbul"}
COLOR = {"EK": "#257de0", "EY": "#f47230", "QR": "#00b894", "TK": "#f2a600", "SQ": "#ee7fac"}
INK, INK2, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#9c9c9c"
ASPECTS = {"value_for_money": "Value for money", "ground_service": "Ground service",
           "cabin_service": "Cabin staff service", "seat_comfort": "Seat comfort",
           "food_bev": "Food & beverages", "entertainment": "Inflight entertainment"}
FEATURE_LABEL = {**ASPECTS, "cabin": "Cabin class", "traveller_type": "Traveller type",
                 "is_connecting": "Connecting flight"}

st.set_page_config(page_title="Gulf Airline CX Intelligence", page_icon="✈️", layout="wide")


# ------------------------------------------------------------------ data
@st.cache_data
def load():
    t = {p.stem: pd.read_parquet(p) for p in DATA.glob("*.parquet")}
    t["meta"] = json.loads((DATA / "meta.json").read_text(encoding="utf-8"))
    return t


T = load()
META = T["meta"]
TOPIC = META["text_aspect_labels"]


def layout(fig, title=None, height=380, legend=True):
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=10, r=10, t=50 if title else 20, b=10),
                      title=dict(text=title, x=0, font=dict(size=15, color=INK)) if title else None,
                      font=dict(color=INK, size=12), showlegend=legend,
                      legend=dict(orientation="h", y=-0.18, x=0), hoverlabel=dict(bgcolor="white"))
    fig.update_xaxes(gridcolor=GRID, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


def two_prop_p(k1, n1, k2, n2):
    """Two-sided p-value of a two-proportion z-test."""
    if min(n1, n2) == 0:
        return float("nan")
    p = (k1 + k2) / (n1 + n2)
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    if se == 0:
        return float("nan")
    z = (k1 / n1 - k2 / n2) / se
    return math.erfc(abs(z) / math.sqrt(2))


def caption(text):
    st.caption(text)


# ------------------------------------------------------------------ sidebar filters
R = T["peer_reviews"]
with st.sidebar:
    st.markdown("### ✈️ Gulf Airline CX")
    st.caption("Filters apply to every chart built from reviews. Model results are fixed.")
    airlines = st.multiselect("Airlines", PEERS, default=PEERS, format_func=lambda c: NAMES[c])
    years = st.slider("Review year", 2013, 2019, (2014, 2019))
    cabins = st.multiselect("Cabin", ["Economy", "Premium Economy", "Business", "First", "Unknown"],
                            default=["Economy", "Premium Economy", "Business", "First", "Unknown"])
    travellers = st.multiselect("Traveller type", ["Solo Leisure", "Couple Leisure", "Family Leisure", "Business", "Unknown"],
                                default=["Solo Leisure", "Couple Leisure", "Family Leisure", "Business", "Unknown"])
    st.divider()
    st.caption("Source: Skytrax reviews (AirlineQuality.com) via GitHub & Kaggle datasets, cleaned. "
               "Self-selected online reviews: compare airlines and trends rather than absolute levels.")

F = R[R["iata"].isin(airlines) & R["year"].between(*years) & R["cabin"].isin(cabins)
      & R["traveller_type"].isin(travellers)]
ORDER = [c for c in PEERS if c in airlines]


def need_data(df, n=30):
    if len(df) < n:
        st.info("Not enough reviews for these filters. Widen the selection in the sidebar.")
        return False
    return True


# ------------------------------------------------------------------ pages
def page_overview():
    st.title("Gulf Airline CX Intelligence")
    st.markdown("**What makes passengers recommend an airline, and where do Emirates and Etihad win or lose "
                "against Qatar Airways, Singapore Airlines and Turkish Airlines?**")
    if not need_data(F):
        return
    cols = st.columns(len(ORDER))
    for col, code in zip(cols, ORDER):
        d = F[F.iata == code]
        col.metric(NAMES[code], f"{d.recommended.mean():.0%}" if len(d) else "–", help="Share of reviewers who recommend")
        col.caption(f"recommend · {len(d):,} reviews")

    st.subheader("Recommend rate over time")
    mode = st.segmented_control("Show", ["vs platform average", "raw rate"], default="vs platform average",
                                label_visibility="collapsed")
    plat = T["platform_yearly"].set_index("year")["recommend_rate"]
    g = F.groupby(["iata", "year"]).agg(n=("recommended", "size"), rec=("recommended", "mean")).reset_index()
    fig = go.Figure()
    if mode == "raw rate":
        p = plat.loc[years[0]:years[1]]
        fig.add_scatter(x=p.index, y=p.values * 100, name="Platform (all 365 airlines)", mode="lines",
                        line=dict(color=INK2, dash="dash", width=1.5))
    else:
        fig.add_hline(y=0, line=dict(color=INK2, dash="dash", width=1),
                      annotation_text="Platform average", annotation_position="top left")
    for code in ORDER:
        d = g[g.iata == code]
        y = d.rec * 100 if mode == "raw rate" else (d.rec - d.year.map(plat)) * 100
        fig.add_scatter(x=d.year, y=y, name=NAMES[code], mode="lines+markers",
                        line=dict(color=COLOR[code], width=2), marker=dict(size=7),
                        customdata=d.n, hovertemplate="%{x}: %{y:.1f}<br>n=%{customdata}<extra>" + NAMES[code] + "</extra>")
    fig.update_yaxes(title="Recommend rate, %" if mode == "raw rate" else "pp vs platform")
    fig.update_xaxes(dtick=1)
    st.plotly_chart(layout(fig, height=420), width="stretch")
    caption("The platform-wide recommend rate fell from 53% (2014) to 31% (2019 H1) as the review site changed, "
            "so the default view subtracts the platform rate of the same year. 2019 covers January–June only.")

    st.subheader("Key findings")
    c1, c2 = st.columns(2)
    c1.markdown("""
1. **Qatar and Singapore pulled away**, Emirates slid to the platform average, Etihad sits below it.
2. **Emirates leads on the aspect that matters least**: best inflight entertainment, but its gap to Qatar is
   42% cabin staff service and 32% ground service.
""")
    c2.markdown("""
3. **Connecting through the hub costs recommenders**: about −9 pp after controlling for airline, cabin and traveller type.
4. **Text shows what the rating form misses**: connecting passengers complain about disruption recovery
   (customer service, baggage, delays), which explains ~45% of the penalty the ratings left unexplained.
""")


def page_aspects():
    st.title("Service aspects")
    st.markdown("Which parts of the trip drive recommendation, and where does each airline stand?")
    if not need_data(F):
        return
    st.subheader("Mean rating by aspect (1–5)")
    means = F.groupby("iata")[list(ASPECTS)].mean().reindex(ORDER)
    fig = go.Figure()
    labels = [ASPECTS[a] for a in ASPECTS][::-1]
    symbols = {"EK": "circle", "EY": "square", "QR": "diamond", "SQ": "triangle-up", "TK": "x"}
    for code in ORDER:
        n = F[F.iata == code][list(ASPECTS)].notna().sum()
        fig.add_scatter(x=means.loc[code, list(ASPECTS)][::-1], y=labels, mode="markers", name=NAMES[code],
                        marker=dict(color=COLOR[code], size=13, symbol=symbols[code], line=dict(color="white", width=1.5)),
                        customdata=n[list(ASPECTS)][::-1],
                        hovertemplate="%{y}: %{x:.2f}<br>n=%{customdata}<extra>" + NAMES[code] + "</extra>")
    fig.update_xaxes(title="Mean rating", range=[1.8, 4.8])
    st.plotly_chart(layout(fig, height=420), width="stretch")
    caption("Aspects are ordered by their correlation with recommending (top = strongest). Markers differ by airline "
            "as well as by colour.")

    st.subheader("What drives recommending? (driver model)")
    c1, c2 = st.columns(2)
    imp = T["shap_importance"]
    imp_b = imp[imp.model == "B"].sort_values("mean_abs_shap")
    fig = go.Figure(go.Bar(x=imp_b.mean_abs_shap, y=imp_b.feature.map(FEATURE_LABEL), orientation="h",
                           marker_color=COLOR["EK"], text=imp_b.mean_abs_shap.round(2), textposition="outside",
                           hovertemplate="%{y}: %{x:.2f}<extra></extra>"))
    fig.update_xaxes(title="Mean |SHAP| (log-odds)")
    c1.plotly_chart(layout(fig, "Driver importance, model B", height=360, legend=False), width="stretch")
    dep = T["shap_by_rating"]
    fig = go.Figure()
    pal = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
    for col, (a, d) in zip(pal, dep.groupby("aspect", sort=False)):
        fig.add_scatter(x=d.rating, y=d.mean_shap, mode="lines+markers", name=ASPECTS[a], line=dict(color=col, width=2),
                        hovertemplate="rating %{x}: %{y:+.2f}<extra>" + ASPECTS[a] + "</extra>")
    fig.update_xaxes(title="Rating given", dtick=1)
    fig.update_yaxes(title="Effect on log-odds")
    c2.plotly_chart(layout(fig, "Effect of each rating level", height=360), width="stretch")
    caption("LightGBM on all airlines, Jul 2015 – Jun 2019, test AUC 0.98 on unseen years. Model B leaves out value for "
            "money, which behaves like a summary of the trip and masks the other aspects. Associations, not causes.")

    st.subheader("Why is each airline behind Qatar Airways?")
    c1, c2 = st.columns(2)
    who = c1.selectbox("Airline", ["EK", "EY", "TK", "SQ"], format_func=lambda c: NAMES[c], key="gap")
    gd = T["gap_decomposition"]
    d = gd[(gd.airline == who) & (gd.logodds_gap.abs() >= 0.005)].sort_values("logodds_gap", ascending=False)
    fig = go.Figure(go.Bar(x=d.logodds_gap, y=d.feature.map(FEATURE_LABEL), orientation="h",
                           marker_color=[COLOR[who] if v < 0 else NEUTRAL for v in d.logodds_gap],
                           text=[f"{v:+.2f} ({s:.0%})" if v < 0 else f"{v:+.2f}" for v, s in zip(d.logodds_gap, d.share_of_gap)],
                           textposition="outside", hovertemplate="%{y}: %{x:+.2f} log-odds<extra></extra>"))
    lo, hi = d.logodds_gap.min(), d.logodds_gap.max()
    fig.update_xaxes(title=f"Contribution to the gap, {who} minus QR (log-odds)", range=[lo * 1.6, max(hi, 0) + abs(lo) * 0.25])
    c1.plotly_chart(layout(fig, height=340, legend=False), width="stretch")
    who2 = c2.selectbox("Airline", ["EK", "EY", "TK"], format_func=lambda c: NAMES[c], key="whatif")
    w = T["what_if"]
    w = w[w.airline == who2].sort_values("uplift_pp")
    fig = go.Figure(go.Bar(x=w.uplift_pp, y=w.aspect.map(ASPECTS), orientation="h", marker_color=COLOR[who2],
                           text=[f"+{v:.1f} pp (as {b})" for v, b in zip(w.uplift_pp, w.best_peer)], textposition="outside",
                           hovertemplate="%{y}: +%{x:.1f} pp<extra></extra>"))
    fig.update_xaxes(title="Predicted recommend-rate uplift, pp", range=[0, w.uplift_pp.max() * 1.5])
    c2.plotly_chart(layout(fig, height=340, legend=False), width="stretch")
    c2.caption(f"What if one aspect were rated like the best peer's? Baseline {w.baseline.iloc[0]:.0%}. "
               "Model-based simulation; uplifts are not additive.")


def page_hub():
    st.title("The hub transfer")
    st.markdown("All five carriers sell connections through one hub. Do connecting passengers recommend less?")
    d = F[F.form_v2 & F.itinerary.isin(["Connecting via own hub", "Point-to-point"])]
    if not need_data(d):
        return
    rows = []
    for code in ORDER:
        x = d[d.iata == code]
        h, p = x[x.itinerary == "Connecting via own hub"], x[x.itinerary == "Point-to-point"]
        if len(h) and len(p):
            rows.append({"iata": code, "hub": h.recommended.mean() * 100, "p2p": p.recommended.mean() * 100,
                         "n_hub": len(h), "n_p2p": len(p),
                         "p": two_prop_p(h.recommended.sum(), len(h), p.recommended.sum(), len(p))})
    t = pd.DataFrame(rows)
    if t.empty:
        st.info("No airline has both itinerary types for these filters.")
        return
    t["gap"] = t.hub - t.p2p
    t = t.sort_values("gap")
    fig = go.Figure()
    for _, r in t.iterrows():
        y = f"{NAMES[r.iata]} via {HUBS[r.iata]}"
        fig.add_scatter(x=[r.hub, r.p2p], y=[y, y], mode="lines", line=dict(color=GRID, width=4), showlegend=False,
                        hoverinfo="skip")
        fig.add_scatter(x=[r.p2p], y=[y], mode="markers", marker=dict(color=NEUTRAL, size=13, line=dict(color="white", width=1.5)),
                        name="Point-to-point", showlegend=False,
                        hovertemplate=f"Point-to-point: %{{x:.1f}}%<br>n={r.n_p2p}<extra></extra>")
        fig.add_scatter(x=[r.hub], y=[y], mode="markers+text", marker=dict(color=COLOR[r.iata], size=14, line=dict(color="white", width=1.5)),
                        text=[f"{r.gap:+.0f} pp"], textposition="middle left", name="Connecting via own hub",
                        showlegend=False,
                        hovertemplate=f"Via own hub: %{{x:.1f}}%<br>n={r.n_hub}<br>p={r.p:.3f}<extra></extra>")
    fig.update_xaxes(title="Recommend rate, %   (grey = point-to-point, colour = connecting via own hub)",
                     range=[min(t.hub.min(), t.p2p.min()) - 9, max(t.hub.max(), t.p2p.max()) + 4])
    st.plotly_chart(layout(fig, "Recommend rate: connecting via own hub vs point-to-point", height=380), width="stretch")
    st.dataframe(t.assign(airline=t.iata.map(NAMES))[["airline", "n_hub", "hub", "n_p2p", "p2p", "gap", "p"]]
                 .rename(columns={"n_hub": "n via hub", "hub": "via hub %", "n_p2p": "n point-to-point",
                                  "p2p": "point-to-point %", "gap": "gap pp", "p": "p-value"}).round(3),
                 hide_index=True, width="stretch")
    caption("Reviews from July 2015 on (when Skytrax started asking for the route). p-value from a two-proportion z-test.")

    st.subheader("Does the penalty survive controls?")
    h = T["hub_regression"]
    fig = go.Figure(go.Bar(
        x=h.ame_pp, y=[f"{s} (n={n:,})" for s, n in zip(h.spec, h.n)], orientation="h", marker_color=COLOR["EK"],
        error_x=dict(type="data", symmetric=False, array=h.ci_high_pp - h.ame_pp, arrayminus=h.ame_pp - h.ci_low_pp, color=INK2),
        customdata=h[["ci_low_pp", "ci_high_pp"]].values,
        hovertemplate="%{x:.1f} pp (95% CI %{customdata[0]:.1f} to %{customdata[1]:.1f})<extra></extra>"))
    fig.add_scatter(x=h.ci_low_pp - 0.3, y=[f"{s} (n={n:,})" for s, n in zip(h.spec, h.n)], mode="text",
                    text=[f"{v:.1f} pp" for v in h.ame_pp], textposition="middle left", hoverinfo="skip")
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(range=[h.ci_low_pp.min() - 2.5, 0.3])
    fig.update_xaxes(title="Average marginal effect of connecting via own hub, pp (95% CI)")
    st.plotly_chart(layout(fig, height=300, legend=False), width="stretch")
    st.markdown("""
- Controlling for **airline, cabin and traveller type**, connecting via the hub still costs about **9 pp**.
- Adding the **aspect ratings** shrinks it to about **4 pp**: half of the penalty shows up as worse service ratings.
- Adding **complaints found in the review text** shrinks it to about **2 pp**: the text explains ~45% of the rest.
""")
    caption("Logistic regressions on the five hub peers, fixed results (not affected by the filters). "
            "The last two rows use a slightly smaller sample with complete ratings and known cabin/traveller type.")


def page_text():
    st.title("Voice of the passenger")
    st.markdown("The Skytrax form has no rating for delays, connections, baggage or customer service. The text does.")
    d = F[F.form_v2]
    if not need_data(d):
        return
    topics = ["delay_cancellation", "customer_service", "connection_transfer", "baggage", "boarding", "check_in",
              "ground_staff", "cabin_crew", "seat", "food_bev", "entertainment", "lounge"]
    st.subheader("Share of reviews with a negative mention")
    z = d.groupby("iata")[[f"neg_{t}" for t in topics]].mean().reindex(ORDER).T * 100
    ylab = [TOPIC[t] + (" *" if t in META["not_in_form"] else "") for t in topics]
    fig = go.Figure(go.Heatmap(z=z.values, x=[NAMES[c] for c in ORDER], y=ylab,
                               colorscale=[[0, "#f4f8fd"], [0.5, "#84b9f3"], [1, "#1757ac"]],
                               text=[[f"{v:.0f}%" for v in row] for row in z.values], texttemplate="%{text}",
                               hovertemplate="%{y} · %{x}: %{z:.1f}%<extra></extra>", showscale=False))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(side="top")
    st.plotly_chart(layout(fig, height=520, legend=False), width="stretch")
    caption("* not on the Skytrax rating form. Topics tagged by keyword (precision 95%, recall 67% on an annotated test "
            "sample); sentiment by a domain model (79% accurate vs 56% for the VADER lexicon). Mention rates are a lower bound.")

    st.subheader("What rises for connecting passengers?")
    sel = st.multiselect("Airlines to pool", ORDER, default=[c for c in ["EK", "EY"] if c in ORDER] or ORDER[:1],
                         format_func=lambda c: NAMES[c])
    x = d[d.iata.isin(sel) & d.itinerary.isin(["Connecting via own hub", "Point-to-point"])]
    if len(x) >= 30 and x.itinerary.nunique() == 2:
        r = x.groupby("itinerary")[[f"neg_{t}" for t in TOPIC]].mean().T * 100
        r["diff"] = r["Connecting via own hub"] - r["Point-to-point"]
        r = r.sort_values("diff", ascending=False).head(8).iloc[::-1]
        n = x.itinerary.value_counts()
        fig = go.Figure()
        for i, (t, row) in enumerate(r.iterrows()):
            lab = TOPIC[t.replace("neg_", "")]
            fig.add_scatter(x=[row["Point-to-point"], row["Connecting via own hub"]], y=[lab, lab], mode="lines",
                            line=dict(color=GRID, width=4), showlegend=False, hoverinfo="skip")
            fig.add_scatter(x=[row["Point-to-point"]], y=[lab], mode="markers", name=f"Point-to-point (n={n['Point-to-point']})",
                            marker=dict(color=NEUTRAL, size=12), showlegend=i == 0, hovertemplate="%{x:.1f}%<extra></extra>")
            fig.add_scatter(x=[row["Connecting via own hub"]], y=[lab], mode="markers+text", text=[f"{row['diff']:+.0f} pp"],
                            textposition="middle right", name=f"Via own hub (n={n['Connecting via own hub']})",
                            marker=dict(color=COLOR[sel[0]], size=13), showlegend=i == 0,
                            hovertemplate="%{x:.1f}%<extra></extra>")
        fig.update_xaxes(title="Reviews with a negative mention, %")
        st.plotly_chart(layout(fig, height=400), width="stretch")
    else:
        st.info("Not enough connecting and point-to-point reviews for this selection.")

    st.subheader("Which complaints cost the most recommenders?")
    e = T["text_complaint_effects"].assign(topic=lambda t: t.flag.str.replace("neg_", "").map(TOPIC)).sort_values("ame_pp")
    fig = go.Figure(go.Bar(x=e.ame_pp, y=e.topic, orientation="h",
                           marker_color=[COLOR["EY"] if p < 0.05 else NEUTRAL for p in e.p],
                           text=[f"{v:.1f} pp" + ("" if p < 0.05 else " (n.s.)") for v, p in zip(e.ame_pp, e.p)],
                           textposition="outside", hovertemplate="%{y}: %{x:.1f} pp<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="Effect of a negative mention on the chance of recommending, pp",
                     range=[e.ame_pp.min() * 1.45, 1])
    st.plotly_chart(layout(fig, height=320, legend=False), width="stretch")
    caption("Holding airline, cabin, traveller type, itinerary and aspect ratings fixed. Grey = not significant at 5%. "
            "A negative mention of the transfer itself adds nothing once customer service, baggage and delays are in: "
            "a bad transfer hurts through what follows it.")


def page_method():
    st.title("Data & method")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Clean reviews", "78,633")
    c2.metric("Airlines", META["airlines"])
    c3.metric("Data tests passing", META["silver_tests_passed"] + META["gold_tests_passed"])
    c4.metric("Driver model test AUC", "0.98")

    st.subheader("From raw rows to clean reviews")
    w = META["waterfall"]
    steps = list(w.items())
    fig = go.Figure(go.Waterfall(
        x=[k for k, _ in steps[2:]], y=[v for _, v in steps[2:]],
        measure=["absolute", "relative", "relative", "total"],
        text=[f"{v:+,}" if i in (1, 2) else f"{v:,}" for i, (_, v) in enumerate(steps[2:])], textposition="outside",
        decreasing=dict(marker=dict(color=COLOR["EY"])), totals=dict(marker=dict(color=COLOR["EK"])),
        increasing=dict(marker=dict(color=NEUTRAL)), connector=dict(line=dict(color=GRID))))
    st.plotly_chart(layout(fig, height=340, legend=False), width="stretch")
    caption("41,396 GitHub reviews + 65,947 Kaggle reviews (the Kaggle Excel has a blank row after each). "
            "Duplicates: same airline and text within a source; across sources, identical text or same author and date "
            "with ≥80% similar text.")

    st.subheader("Pipeline")
    st.markdown("""
| Layer | What happens | Tests |
|---|---|---|
| **Bronze** | Files as received, as Parquet, plus lineage columns | profiling report |
| **Silver** | One schema, encoding repaired, ratings of 0 → null, airline names + IATA, routes parsed into origin / transit / destination, de-duplication | 13 |
| **Gold** | Star schema: 2 facts + 8 dimensions, *Unknown* member key 0 | 16 |
| **Models** | Driver model (logistic vs LightGBM, SHAP), hub-penalty regressions, text aspects + domain sentiment model | time split, held-out samples |
""")
    st.subheader("Driver model (test = 2018 – Jun 2019)")
    st.dataframe(T["model_metrics"].round(3), hide_index=True, width="stretch")
    st.subheader("Text extraction, validated on sentences labelled by an LLM annotator")
    v = T["text_validation"].set_index("sample").T.round(3)
    st.dataframe(v, width="stretch")
    st.subheader("Caveats")
    st.markdown("""
- Online reviews are self-selected (J-shaped ratings, 24% give 1/10): compare, don't read levels.
- The review site changed over time (fewer verified reviews, a more negative mix); trends are shown against the platform.
- Data ends June 2019: a pre-pandemic baseline.
- Associations, not causes; model what-ifs hold the rest of the trip fixed.
""")
    st.markdown(f"Code, notebooks and full write-ups: [{REPO_URL}]({REPO_URL})")


pg = st.navigation([st.Page(page_overview, title="Overview", icon="📊", default=True),
                    st.Page(page_aspects, title="Service aspects", icon="⭐"),
                    st.Page(page_hub, title="The hub transfer", icon="🔁"),
                    st.Page(page_text, title="Voice of the passenger", icon="💬"),
                    st.Page(page_method, title="Data & method", icon="🧪")])
pg.run()
