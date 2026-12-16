"""What do passengers write about that the ratings do not capture?

Uses gold/fact_aspect_sentiment (text aspects, domain sentiment model) on the driver-model
window (Jul 2015 - Jun 2019) and the five hub peers.

1. Negative-mention rate per text aspect, per airline
2. Connecting via own hub vs point-to-point: which complaints rise?
3. Hub penalty regression again, adding text complaint flags
(A distinctive-words comparison of transfer sentences, Emirates/Etihad vs Qatar, was tried
and dropped: no word reached |z| > 1, the transfer sentences are too few per airline.)

Run:  python src/text_analysis.py
"""
import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from config import GOLD, REPORTS
from text_aspects import TAXONOMY

PEERS = ["EK", "EY", "QR", "SQ", "TK"]
NAMES = {"EK": "Emirates", "EY": "Etihad", "QR": "Qatar Airways", "SQ": "Singapore Airlines", "TK": "Turkish Airlines"}
COLOR = {"EK": "#257de0", "EY": "#f47230", "QR": "#00b894", "TK": "#f2a600", "SQ": "#ee7fac"}
INK, INK2, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#9c9c9c"
FIG = REPORTS / "figures"
LABEL = {k: v[0] for k, v in TAXONOMY.items()}
NOT_IN_FORM = ["delay_cancellation", "connection_transfer", "baggage", "customer_service", "check_in",
               "boarding", "security_immigration", "lounge", "cleanliness"]


def load():
    c = duckdb.connect()
    base = c.execute(f"""
        select f.review_id, a.iata, a.hub_city, f.recommended::int recommended, f.has_route,
               f.is_connecting, ct.city transit_city, cb.cabin, t.traveller_type,
               f.seat_comfort, f.cabin_service, f.food_bev, f.entertainment, f.ground_service
        from '{GOLD}/fact_review.parquet' f
        join '{GOLD}/dim_airline.parquet' a using (airline_key)
        join '{GOLD}/dim_date.parquet' d on d.date_key = f.review_date_key
        join '{GOLD}/dim_city.parquet' ct on ct.city_key = f.transit_city_key
        join '{GOLD}/dim_cabin.parquet' cb using (cabin_key)
        join '{GOLD}/dim_traveller.parquet' t using (traveller_key)
        where a.iata in {tuple(PEERS)} and d.date between '2015-07-01' and '2019-06-30'""").df()
    base["itinerary"] = np.select(
        [base["is_connecting"] & (base["transit_city"] == base["hub_city"]), base["has_route"] & ~base["is_connecting"]],
        ["Connecting via own hub", "Point-to-point"], "Other / unknown")
    fa = c.execute(f"""select s.review_id, d.text_aspect aspect, s.is_negative, s.sentiment
                       from '{GOLD}/fact_aspect_sentiment.parquet' s
                       join '{GOLD}/dim_text_aspect.parquet' d using (text_aspect_key)""").df()
    fa = fa[fa["review_id"].isin(base["review_id"])]
    neg = fa[fa["is_negative"]].assign(v=1).pivot_table(index="review_id", columns="aspect", values="v", fill_value=0)
    neg = neg.reindex(base["review_id"]).fillna(0).astype(int).add_prefix("neg_")
    men = fa.assign(v=1).pivot_table(index="review_id", columns="aspect", values="v", fill_value=0)
    men = men.reindex(base["review_id"]).fillna(0).astype(int).add_prefix("men_")
    return base.join(neg, on="review_id").join(men, on="review_id")


def negative_rates(d):
    cols = [f"neg_{a}" for a in TAXONOMY if f"neg_{a}" in d]
    r = d.groupby("iata")[cols].mean().T * 100
    r.index = [i.replace("neg_", "") for i in r.index]
    return r[PEERS]


def hub_vs_p2p(d, airlines=("EK", "EY")):
    sub = d[d["iata"].isin(airlines) & d["itinerary"].isin(["Connecting via own hub", "Point-to-point"])]
    cols = [f"neg_{a}" for a in TAXONOMY if f"neg_{a}" in d]
    r = sub.groupby("itinerary")[cols].mean().T * 100
    r.index = [i.replace("neg_", "") for i in r.index]
    r["diff_pp"] = r["Connecting via own hub"] - r["Point-to-point"]
    n = sub["itinerary"].value_counts()
    return r.sort_values("diff_pp", ascending=False), n


def hub_penalty_with_text(d):
    x = d[(d["itinerary"] != "Other / unknown") & d["cabin"].ne("Unknown") & d["traveller_type"].ne("Unknown")].copy()
    x["via_own_hub"] = (x["itinerary"] == "Connecting via own hub").astype(int)
    asp = ["seat_comfort", "cabin_service", "food_bev", "entertainment", "ground_service"]
    x = x.dropna(subset=asp)
    text = ["neg_connection_transfer", "neg_delay_cancellation", "neg_baggage", "neg_customer_service",
            "neg_ground_staff", "neg_check_in", "neg_boarding"]
    base = "recommended ~ via_own_hub + C(iata) + C(cabin) + C(traveller_type)"
    specs = [("2: + aspect ratings", base + " + " + " + ".join(asp)),
             ("3: + text complaints", base + " + " + " + ".join(asp) + " + " + " + ".join(text))]
    out, fit3 = [], None
    for name, f in specs:
        r = smf.logit(f, data=x).fit(disp=0)
        me = r.get_margeff(at="overall").summary_frame()
        m = me.loc["via_own_hub"]
        out.append({"spec": name, "n": int(r.nobs), "ame_pp": m["dy/dx"] * 100,
                    "ci_low_pp": m["Conf. Int. Low"] * 100, "ci_high_pp": m["Cont. Int. Hi."] * 100,
                    "p_value": m["Pr(>|z|)"]})
        fit3 = me
    text_effects = fit3.loc[text, ["dy/dx", "Pr(>|z|)"]].rename(columns={"dy/dx": "ame", "Pr(>|z|)": "p"})
    text_effects["ame_pp"] = text_effects["ame"] * 100
    return pd.DataFrame(out), text_effects.drop(columns="ame")


# ------------------------------------------------------------------ figures
def _style(ax, title, subtitle=None):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=22 if subtitle else 10)
    if subtitle:
        ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=9, color=INK2)


def _save(fig, name, y=-0.04):
    fig.text(0.01, y, "Source: Skytrax review text Jul 2015 - Jun 2019; aspects tagged by keyword, "
             "sentiment by a domain model (79% accurate on an annotated test sample).", fontsize=7.5, color=INK2)
    fig.savefig(FIG / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_heatmap(rates):
    show = ["delay_cancellation", "customer_service", "connection_transfer", "baggage", "boarding",
            "check_in", "ground_staff", "cabin_crew", "seat", "food_bev", "entertainment", "lounge"]
    r = rates.loc[show]
    fig, ax = plt.subplots(figsize=(8, 5.2))
    blues = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#f4f8fd", "#84b9f3", "#1757ac"])
    im = ax.imshow(r.values, cmap=blues, aspect="auto", vmin=0, vmax=r.values.max())
    for i in range(r.shape[0]):
        for j in range(r.shape[1]):
            v = r.values[i, j]
            ax.text(j, i, f"{v:.0f}%", ha="center", va="center", fontsize=9,
                    color="white" if v > r.values.max() * 0.6 else INK)
    ax.set_xticks(range(len(PEERS)), [NAMES[p] for p in PEERS], fontsize=9, color=INK)
    ax.set_yticks(range(len(show)), [LABEL[a] + ("  *" if a in NOT_IN_FORM else "") for a in show],
                  fontsize=9, color=INK)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.xaxis.tick_top()
    ax.set_title("Share of reviews with a negative mention, by topic", loc="left", fontsize=12, color=INK, pad=50)
    ax.text(0, 1.085, "* not on the Skytrax rating form: only the text shows it", transform=ax.transAxes,
            fontsize=9, color=INK2)
    fig.subplots_adjust(bottom=0.03)
    _save(fig, "12_text_complaints_heatmap.png", y=-0.01)


def fig_hub_text(hv, n):
    show = hv.drop(index=[i for i in hv.index if abs(hv.loc[i, "diff_pp"]) < 1]).head(8).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    y = np.arange(len(show))
    for i, a in enumerate(show.index):
        p2p, hub = show.loc[a, "Point-to-point"], show.loc[a, "Connecting via own hub"]
        ax.plot([p2p, hub], [i, i], color=GRID, linewidth=3, zorder=1)
        ax.scatter(p2p, i, s=60, color=NEUTRAL, zorder=3, edgecolor="white", linewidth=1.5)
        ax.scatter(hub, i, s=70, color=COLOR["EK"], zorder=4, edgecolor="white", linewidth=1.5)
        ax.text(max(p2p, hub) + 0.8, i, f"{show.loc[a, 'diff_pp']:+.0f} pp", va="center", fontsize=9, color=INK)
    ax.set_yticks(y, [LABEL[a] for a in show.index], fontsize=9, color=INK)
    ax.set_xlabel(f"Reviews with a negative mention, %   (grey = point-to-point, n={n['Point-to-point']}; "
                  f"blue = via own hub, n={n['Connecting via own hub']})", fontsize=8.5, color=INK2)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    _style(ax, "Connecting passengers complain about the transfer itself",
           "Emirates and Etihad combined; topics with the biggest rise for connecting passengers")
    _save(fig, "13_hub_text_complaints.png")


def main():
    d = load()
    rates = negative_rates(d)
    hv, n = hub_vs_p2p(d)
    hub, text_eff = hub_penalty_with_text(d)
    fig_heatmap(rates)
    fig_hub_text(hv, n)
    out = {"negative_mention_rate_pct": rates.round(1), "hub_vs_p2p_EK_EY_pct": hv.round(1),
           "hub_penalty_with_text": hub.round(3), "text_complaint_effects": text_eff.round(3)}
    md = ["# Text analysis results (generated by `src/text_analysis.py`)", ""]
    for k, v in out.items():
        md += [f"## {k}", "", v.to_markdown(), ""]
    (REPORTS / "text_results.md").write_text("\n".join(md), encoding="utf-8")
    return out


if __name__ == "__main__":
    o = main()
    for k, v in o.items():
        print(f"\n== {k}\n{v.to_string()}")
