"""Exploratory analysis of the gold layer -> reports/figures/*.png + reports/eda_tables.md

Every number in the findings comes from the queries below (DuckDB over gold Parquet).
Run:  python src/eda.py
"""
import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import GOLD, REPORTS

FIG = REPORTS / "figures"
PEERS = ["EK", "EY", "QR", "SQ", "TK"]
NAMES = {"EK": "Emirates", "EY": "Etihad", "QR": "Qatar Airways", "SQ": "Singapore Airlines",
         "TK": "Turkish Airlines"}
# Colour follows the airline in every figure (validated default slots 1-5, light mode).
COLOR = {"EK": "#257de0", "EY": "#f47230", "QR": "#00b894", "TK": "#f2a600", "SQ": "#ee7fac"}
INK, INK2, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#9c9c9c"
ASPECT_LABEL = {"ground_service": "Ground service", "seat_comfort": "Seat comfort",
                "cabin_service": "Cabin staff service", "food_bev": "Food & beverages",
                "entertainment": "Inflight entertainment", "value_for_money": "Value for money"}


def con():
    c = duckdb.connect()
    for p in GOLD.glob("*.parquet"):
        c.execute(f"create view {p.stem} as select * from '{p}'")
    return c


def style(ax, title, subtitle=None):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=22 if subtitle else 10, fontweight="medium")
    if subtitle:
        ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=9, color=INK2)


def save(fig, name, source="Source: Skytrax reviews (GitHub + Kaggle), cleaned. Online reviews are self-selected.", y=-0.04):
    fig.text(0.01, y, source, fontsize=7.5, color=INK2)
    fig.savefig(FIG / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _spread(values, min_gap):
    """Nudge end-label y positions apart so they never overlap."""
    order = np.argsort(values)
    out = np.array(values, dtype=float)
    for i in range(1, len(order)):
        a, b = order[i - 1], order[i]
        if out[b] - out[a] < min_gap:
            out[b] = out[a] + min_gap
    return out


# ------------------------------------------------------------------ queries
def q_benchmark(c):
    return c.execute(f"""
        select a.iata, count(*) n, avg(recommended::int) rec, avg(overall_rating) overall
        from fact_review f join dim_airline a using(airline_key)
        where a.iata in {tuple(PEERS)} group by 1 order by rec desc""").df()


def q_trend(c):
    t = c.execute(f"""
        with yr as (select f.*, a.iata, d.year from fact_review f
                    join dim_airline a using(airline_key) join dim_date d on d.date_key = f.review_date_key
                    where d.year between 2014 and 2019)
        select iata, year, count(*) n, avg(recommended::int) rec from yr where iata in {tuple(PEERS)} group by 1,2
        union all
        select 'ALL', year, count(*), avg(recommended::int) from yr group by 2
        order by 1,2""").df()
    allp = t[t.iata == "ALL"].set_index("year")["rec"]
    t["vs_platform_pp"] = (t["rec"] - t["year"].map(allp)) * 100
    return t


def q_aspects(c):
    return c.execute(f"""
        select a.iata, s.aspect, avg(rating) mean_rating, count(*) n
        from fact_aspect_rating r join dim_airline a using(airline_key) join dim_aspect s using(aspect_key)
        where a.iata in {tuple(PEERS)} group by 1,2""").df()


def q_association(c):
    f = c.execute("select recommended::int rec, " + ", ".join(ASPECT_LABEL) + " from fact_review").df()
    rho = f.corr(method="spearman")["rec"].drop("rec").sort_values(ascending=False)
    return rho.rename("spearman_rho").reset_index().rename(columns={"index": "aspect"})


def q_cabin(c):
    return c.execute(f"""
        select a.iata, cb.cabin, count(*) n, avg(recommended::int) rec
        from fact_review f join dim_airline a using(airline_key) join dim_cabin cb using(cabin_key)
        where a.iata in {tuple(PEERS)} and cb.cabin in ('Economy','Business') group by 1,2""").df()


def q_hub(c):
    return c.execute(f"""
        select a.iata, a.hub_city,
               case when f.is_connecting and t.city = a.hub_city then 'Connecting via own hub'
                    when not f.is_connecting then 'Point-to-point' end as itinerary,
               count(*) n, avg(recommended::int) rec, avg(ground_service) ground
        from fact_review f join dim_airline a using(airline_key)
        left join dim_city t on t.city_key = f.transit_city_key
        where a.iata in {tuple(PEERS)} and f.has_route group by 1,2,3
        having itinerary is not null order by 1,3""").df()


def q_rating_dist(c):
    return c.execute("""select overall_rating, count(*) n from fact_review
                        where overall_rating is not null group by 1 order by 1""").df()


# ------------------------------------------------------------------ figures
def fig_trend(t):
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.axhline(0, color=INK2, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(2014, 1.2, "Platform average (all 365 airlines)", fontsize=8, color=INK2)
    ends = []
    for code in PEERS:
        d = t[t.iata == code]
        ax.plot(d["year"], d["vs_platform_pp"], color=COLOR[code], linewidth=2, marker="o", markersize=4)
        ends.append((code, d["vs_platform_pp"].iloc[-1]))
    ys = _spread([e[1] for e in ends], 4.5)
    for (code, y0), y in zip(ends, ys):
        ax.text(2019.12, y, f"{NAMES[code]}  {y0:+.0f}", va="center", fontsize=8.5, color=INK)
        ax.plot([2019.02, 2019.1], [y0, y], color=COLOR[code], linewidth=1)
    ax.set_xlim(2013.8, 2020.6)
    ax.set_xticks(range(2014, 2020), [str(y) if y < 2019 else "2019 H1" for y in range(2014, 2020)])
    ax.set_ylabel("Recommend rate vs platform, pp", fontsize=9, color=INK2)
    style(ax, "Qatar and Singapore pulled away; Emirates fell back to the platform average",
          "Share of reviewers who recommend the airline, minus the share for all airlines that year")
    save(fig, "01_recommend_vs_platform.png")


def fig_aspects(asp, rho):
    order = list(rho["aspect"])[::-1]  # strongest link to recommending at the top
    piv = asp.pivot(index="aspect", columns="iata", values="mean_rating").loc[order]
    best = piv[["QR", "SQ", "TK"]].max(axis=1)
    best_who = piv[["QR", "SQ", "TK"]].idxmax(axis=1)
    fig, ax = plt.subplots(figsize=(8, 4.4))
    y = np.arange(len(order))
    for i in y:
        lo, hi = min(piv.iloc[i][["EK", "EY"]].min(), best.iloc[i]), max(piv.iloc[i][["EK", "EY"]].max(), best.iloc[i])
        ax.plot([lo, hi], [i, i], color=GRID, linewidth=2, zorder=1)
    ax.scatter(best, y, s=70, color=COLOR["QR"], marker="D", zorder=3, edgecolor="white", linewidth=1.5,
               label="Best peer (Qatar / Singapore / Turkish)")
    ax.scatter(piv["EK"], y, s=80, color=COLOR["EK"], zorder=4, edgecolor="white", linewidth=1.5, label="Emirates")
    ax.scatter(piv["EY"], y, s=70, color=COLOR["EY"], marker="s", zorder=4, edgecolor="white", linewidth=1.5, label="Etihad")
    for i in y:
        gap = piv["EK"].iloc[i] - best.iloc[i]
        ax.annotate(f"EK {gap:+.2f} vs {best_who.iloc[i]}", (1.02, i), xycoords=("axes fraction", "data"),
                    va="center", fontsize=8, color=INK2, annotation_clip=False)
    ax.set_yticks(y, [ASPECT_LABEL[a] for a in order], fontsize=9, color=INK)
    ax.set_xlim(2.3, 4.5)
    ax.set_xlabel("Mean rating (1-5)", fontsize=9, color=INK2)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.grid(axis="y", visible=False)
    style(ax, "Emirates leads on entertainment but trails most on cabin and ground service",
          "Aspects ordered by how strongly they go with recommending (top = strongest)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, frameon=False, fontsize=8.5)
    save(fig, "02_aspect_gaps.png", y=-0.1)


def fig_hub(h):
    piv = h.pivot(index="iata", columns="itinerary", values="rec") * 100
    n = h.pivot(index="iata", columns="itinerary", values="n")
    piv["gap"] = piv["Connecting via own hub"] - piv["Point-to-point"]
    piv = piv.sort_values("gap")
    fig, ax = plt.subplots(figsize=(8, 3.9))
    y = np.arange(len(piv))
    for i, code in enumerate(piv.index):
        p2p, hub = piv.loc[code, "Point-to-point"], piv.loc[code, "Connecting via own hub"]
        ax.plot([hub, p2p], [i, i], color=GRID, linewidth=3, zorder=1)
        ax.scatter(p2p, i, s=70, color=NEUTRAL, zorder=3, edgecolor="white", linewidth=1.5)
        ax.scatter(hub, i, s=80, color=COLOR[code], zorder=4, edgecolor="white", linewidth=1.5)
        ax.text(max(p2p, hub) + 2.5, i, f"{piv.loc[code, 'gap']:+.0f} pp", va="center", fontsize=9, color=INK)
    labels = [f"{NAMES[c]} via {h[h.iata == c].hub_city.iloc[0]}\n(n={int(n.loc[c, 'Connecting via own hub'])} / {int(n.loc[c, 'Point-to-point'])})"
              for c in piv.index]
    ax.set_yticks(y, labels, fontsize=8.5, color=INK)
    ax.set_xlim(20, 100)
    ax.set_xlabel("Recommend rate, %   (grey = point-to-point, colour = connecting via own hub)",
                  fontsize=8.5, color=INK2)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.grid(axis="y", visible=False)
    style(ax, "Every carrier loses recommenders when passengers connect through its hub",
          "Qatar loses the least; Turkish, Emirates and Etihad lose 11-21 points")
    save(fig, "03_hub_connection_penalty.png")


def fig_association(rho):
    d = rho.sort_values("spearman_rho")
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.barh([ASPECT_LABEL[a] for a in d["aspect"]], d["spearman_rho"], color="#257de0", height=0.55)
    for i, v in enumerate(d["spearman_rho"]):
        ax.text(v + 0.01, i, f"{v:.2f}", va="center", fontsize=9, color=INK)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Spearman correlation with 'recommended' (all airlines, n≈78k)", fontsize=9, color=INK2)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", labelcolor=INK)
    style(ax, "Value for money and ground service go with recommending the most",
          "Association, not cause; the driver model tests this with all aspects together")
    save(fig, "04_aspect_association.png")


def fig_rating_dist(r):
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.bar(r["overall_rating"], r["n"] / 1000, color="#257de0", width=0.7)
    ax.set_xticks(range(1, 11))
    ax.set_ylabel("Reviews, thousands", fontsize=9, color=INK2)
    ax.set_xlabel("Overall rating (1-10)", fontsize=9, color=INK2)
    share1 = r.loc[r.overall_rating == 1, "n"].iloc[0] / r["n"].sum()
    style(ax, "Reviews pile up at the extremes: a self-selected sample",
          f"{share1:.0%} of reviews give 1/10. Read levels with care; compare airlines and trends instead")
    save(fig, "05_rating_distribution.png")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    c = con()
    tables = {"benchmark": q_benchmark(c), "trend": q_trend(c), "aspects": q_aspects(c),
              "association": q_association(c), "cabin": q_cabin(c), "hub": q_hub(c),
              "rating_dist": q_rating_dist(c)}
    fig_trend(tables["trend"])
    fig_aspects(tables["aspects"], tables["association"])
    fig_hub(tables["hub"])
    fig_association(tables["association"])
    fig_rating_dist(tables["rating_dist"])
    md = ["# EDA tables (generated by `src/eda.py`)", ""]
    for k, v in tables.items():
        md += [f"## {k}", "", v.round(3).to_markdown(index=False), ""]
    (REPORTS / "eda_tables.md").write_text("\n".join(md), encoding="utf-8")
    print("figures:", sorted(p.name for p in FIG.glob("*.png")))
    return tables


if __name__ == "__main__":
    main()
