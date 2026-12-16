"""Driver model: what makes a passenger recommend an airline?

Target   recommended (yes/no)
Window   reviews from Jul 2015 (when Skytrax added ground service, traveller type and route
         to its form) to Jun 2019
Split    by time: train Jul 2015 - Jun 2017, validation Jul - Dec 2017 (early stopping),
         test Jan 2018 - Jun 2019 (never seen while fitting)
Models   logistic regression baseline and LightGBM, each with (A) and without (B)
         value_for_money, which is close to a summary judgement of the whole trip
Explain  SHAP drivers, EK/EY vs best-peer gap decomposition, "match the best peer" what-ifs,
         and a logistic test of the hub-connection penalty with controls

Run:  python src/driver_model.py
"""
import json

import duckdb
import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import statsmodels.formula.api as smf
from sklearn.calibration import calibration_curve
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss, log_loss,
                             roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import GOLD, REPORTS, ROOT

ASPECTS = ["seat_comfort", "cabin_service", "food_bev", "entertainment", "ground_service", "value_for_money"]
LABEL = {"seat_comfort": "Seat comfort", "cabin_service": "Cabin staff service",
         "food_bev": "Food & beverages", "entertainment": "Inflight entertainment",
         "ground_service": "Ground service", "value_for_money": "Value for money",
         "cabin": "Cabin class", "traveller_type": "Traveller type", "is_connecting": "Connecting flight"}
CONTEXT = ["cabin", "traveller_type", "is_connecting"]
FEATURES = {"A": ASPECTS + CONTEXT, "B": [a for a in ASPECTS if a != "value_for_money"] + CONTEXT}
PEERS = ["EK", "EY", "QR", "SQ", "TK"]
COLOR = {"EK": "#257de0", "EY": "#f47230", "QR": "#00b894", "TK": "#f2a600", "SQ": "#ee7fac"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
FIG = REPORTS / "figures"
MODELS = ROOT / "models"
SEED = 42


# ------------------------------------------------------------------ data
def load_data() -> pd.DataFrame:
    c = duckdb.connect()
    df = c.execute(f"""
        select f.review_id, d.date as review_date, a.iata, a.airline, a.hub_city,
               cb.cabin, t.traveller_type, f.is_connecting, ct.city as transit_city,
               {", ".join("f." + x for x in ASPECTS)}, f.recommended::int as recommended
        from '{GOLD}/fact_review.parquet' f
        join '{GOLD}/dim_date.parquet' d on d.date_key = f.review_date_key
        join '{GOLD}/dim_airline.parquet' a using (airline_key)
        join '{GOLD}/dim_cabin.parquet' cb using (cabin_key)
        join '{GOLD}/dim_traveller.parquet' t using (traveller_key)
        join '{GOLD}/dim_city.parquet' ct on ct.city_key = f.transit_city_key
        where f.recommended is not null
          and d.date between '2015-07-01' and '2019-06-30'""").df()
    for c_ in ["cabin", "traveller_type"]:
        df[c_] = pd.Categorical(df[c_])
    df["is_connecting"] = df["is_connecting"].astype(int)
    df["via_own_hub"] = ((df["is_connecting"] == 1) & (df["transit_city"] == df["hub_city"])).astype(int)
    for a in ASPECTS:
        df[a] = df[a].astype("float")
    df["split"] = np.select([df["review_date"] < "2017-07-01", df["review_date"] < "2018-01-01"],
                            ["train", "valid"], "test")
    return df


# ------------------------------------------------------------------ models
def fit_lgbm(df, feats):
    tr, va = df[df.split == "train"], df[df.split == "valid"]
    m = lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.03, num_leaves=31, min_child_samples=50,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                           random_state=SEED, verbose=-1)
    m.fit(tr[feats], tr["recommended"], eval_set=[(va[feats], va["recommended"])],
          callbacks=[lgb.early_stopping(100, verbose=False)])
    return m


def _logit_matrix(df, feats):
    X = pd.get_dummies(df[feats], columns=[c for c in ["cabin", "traveller_type"] if c in feats],
                       dummy_na=True, dtype=float)
    for a in [f for f in feats if f in ASPECTS]:
        X[f"{a}_missing"] = df[a].isna().astype(float)
    return X


def fit_logit(df, feats):
    X = _logit_matrix(df, feats)
    tr = df.split.isin(["train", "valid"])
    pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=2000))
    pipe.fit(X[tr], df.loc[tr, "recommended"])
    return pipe, X.columns


def metrics(y, p):
    return {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "log_loss": log_loss(y, p), "brier": brier_score_loss(y, p),
            "accuracy@0.5": accuracy_score(y, p >= 0.5)}


def evaluate(df):
    te = df[df.split == "test"]
    rows, models, preds = [], {}, {}
    rows.append({"model": "Prior (train recommend rate)", **metrics(
        te["recommended"], np.full(len(te), df.loc[df.split != "test", "recommended"].mean()))})
    for v, feats in FEATURES.items():
        lr, cols = fit_logit(df, feats)
        p = lr.predict_proba(_logit_matrix(df, feats).reindex(columns=cols, fill_value=0)[df.split == "test"])[:, 1]
        rows.append({"model": f"Logistic regression {v}", **metrics(te["recommended"], p)})
        m = fit_lgbm(df, feats)
        p = m.predict_proba(te[feats])[:, 1]
        rows.append({"model": f"LightGBM {v}", "trees": m.best_iteration_, **metrics(te["recommended"], p)})
        models[v], preds[v] = m, p
    return pd.DataFrame(rows), models, preds


# ------------------------------------------------------------------ explain
def shap_values(model, X):
    sv = shap.TreeExplainer(model).shap_values(X)
    return sv[1] if isinstance(sv, list) else sv


def gap_decomposition(df, model, feats, target="EK", ref="QR"):
    """Mean SHAP per feature for the target airline minus the reference airline:
    how much of the gap in predicted log-odds each feature explains."""
    sub = df[df.iata.isin([target, ref])]
    sv = pd.DataFrame(shap_values(model, sub[feats]), columns=feats, index=sub.index)
    g = sv.groupby(sub["iata"]).mean().T
    out = (g[target] - g[ref]).rename("logodds_gap").to_frame()
    out["share_of_gap"] = out["logodds_gap"] / out["logodds_gap"].sum()
    return out.sort_values("logodds_gap")


def match_best_peer(df, model, feats, target="EK"):
    """For each aspect alone: give the target airline's reviews the rating distribution of the
    best peer on that aspect (quantile mapping, ranks kept) and re-score. Reports the change in
    the mean predicted recommend rate, in percentage points."""
    sub = df[df.iata == target].copy()
    base = model.predict_proba(sub[feats])[:, 1].mean()
    rows = []
    for a in [f for f in feats if f in ASPECTS]:
        peers = {p: df.loc[df.iata == p, a].dropna() for p in ["QR", "SQ", "TK"]}
        best = max(peers, key=lambda p: peers[p].mean())
        x = sub.copy()
        rated = x[a].notna()
        pct = x.loc[rated, a].rank(pct=True, method="average")
        x.loc[rated, a] = np.quantile(peers[best], pct.clip(0, 1)).round()
        p = model.predict_proba(x[feats])[:, 1].mean()
        rows.append({"aspect": a, "best_peer": best, "airline_mean": sub[a].mean(),
                     "best_peer_mean": peers[best].mean(), "uplift_pp": (p - base) * 100})
    return base, pd.DataFrame(rows).sort_values("uplift_pp", ascending=False)


def hub_penalty(df):
    """Logistic regression on the five hub peers, reviews with a known route.
    Spec 1 controls for airline, cabin and traveller type; spec 2 adds the aspect ratings.
    Average marginal effect of connecting via the airline's own hub, in pp."""
    d = df[df.iata.isin(PEERS)].copy()
    d = d[d["cabin"].notna() & d["traveller_type"].notna()]
    d["cabin"], d["traveller_type"] = d["cabin"].astype(str), d["traveller_type"].astype(str)
    base = "recommended ~ via_own_hub + C(iata) + C(cabin) + C(traveller_type)"
    asp = " + ".join(a for a in ASPECTS if a != "value_for_money")
    out = []
    for name, f, data in [("1: airline + cabin + traveller", base, d),
                          ("2: + aspect ratings (no value for money)", base + " + " + asp,
                           d.dropna(subset=[a for a in ASPECTS if a != "value_for_money"]))]:
        r = smf.logit(f, data=data).fit(disp=0)
        me = r.get_margeff(at="overall").summary_frame().loc["via_own_hub"]
        out.append({"spec": name, "n": int(r.nobs), "odds_ratio": float(np.exp(r.params["via_own_hub"])),
                    "ame_pp": float(me["dy/dx"] * 100), "ci_low_pp": float(me["Conf. Int. Low"] * 100),
                    "ci_high_pp": float(me["Cont. Int. Hi."] * 100), "p_value": float(me["Pr(>|z|)"])})
    return pd.DataFrame(out)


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
    fig.text(0.01, y, "Source: Skytrax reviews Jul 2015 - Jun 2019, cleaned. Test set = 2018 - Jun 2019.",
             fontsize=7.5, color=INK2)
    fig.savefig(FIG / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_importance(imp_a, imp_b):
    order = imp_a.sort_values().index
    fig, ax = plt.subplots(figsize=(8, 4.2))
    y = np.arange(len(order))
    ax.barh(y + 0.2, imp_a.reindex(order).values, height=0.38, color="#257de0", label="Model A: with value for money")
    ax.barh(y - 0.2, imp_b.reindex(order).fillna(0).values, height=0.38, color="#f47230",
            label="Model B: without value for money")
    for i, f in enumerate(order):
        ax.text(imp_a[f] + 0.01, i + 0.2, f"{imp_a[f]:.2f}", va="center", fontsize=8, color=INK)
        if f in imp_b:
            ax.text(imp_b[f] + 0.01, i - 0.2, f"{imp_b[f]:.2f}", va="center", fontsize=8, color=INK)
    ax.set_yticks(y, [LABEL[f] for f in order], fontsize=9, color=INK)
    ax.set_xlabel("Mean |SHAP| on the test set (log-odds)", fontsize=9, color=INK2)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    _style(ax, "Without value for money, cabin staff and ground service lead",
           "What moves the predicted chance of recommending, all airlines")
    ax.legend(loc="lower right", frameon=False, fontsize=8.5)
    _save(fig, "06_shap_importance.png")


def fig_dependence(df, model, feats):
    te = df[df.split == "test"]
    sv = pd.DataFrame(shap_values(model, te[feats]), columns=feats, index=te.index)
    show = [a for a in ["cabin_service", "ground_service", "seat_comfort", "food_bev", "entertainment"] if a in feats]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    palette = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
    ends = []
    for col, a in zip(palette, show):
        g = sv[a].groupby(te[a]).mean()
        ax.plot(g.index, g.values, marker="o", color=col, linewidth=2, markersize=5)
        ends.append((a, g.values[-1]))
    vals = np.array([e[1] for e in ends])
    order = np.argsort(vals)
    ys = vals.copy()
    for i in range(1, len(order)):  # keep end labels at least 0.2 apart
        if ys[order[i]] - ys[order[i - 1]] < 0.2:
            ys[order[i]] = ys[order[i - 1]] + 0.2
    for (a, _), y in zip(ends, ys):
        ax.text(5.1, y, LABEL[a], va="center", fontsize=8.5, color=INK)
    ax.axhline(0, color=INK2, linewidth=0.8)
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.set_xlim(0.8, 6.3)
    ax.set_xlabel("Rating given (1-5)", fontsize=9, color=INK2)
    ax.set_ylabel("Effect on log-odds of recommending", fontsize=9, color=INK2)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    _style(ax, "Going from 1 to 5 on staff or ground service moves the needle most",
           "Mean SHAP value at each rating, model B, test set")
    _save(fig, "07_shap_by_rating.png")


def fig_gap(dec, target, ref, name):
    d = dec.drop(index=[i for i in dec.index if abs(dec.loc[i, "logodds_gap"]) < 0.005])
    fig, ax = plt.subplots(figsize=(8, 3.8))
    cols = [COLOR[target] if v < 0 else "#9c9c9c" for v in d["logodds_gap"]]
    ax.barh([LABEL[i] for i in d.index], d["logodds_gap"], color=cols, height=0.55)
    for i, v in enumerate(d["logodds_gap"]):
        ax.text(v + (0.03 if v >= 0 else -0.03), i, f"{v:+.2f}", va="center",
                ha="left" if v >= 0 else "right", fontsize=8.5, color=INK)
    ax.axvline(0, color=INK2, linewidth=0.8)
    lo = d["logodds_gap"].min()
    ax.set_xlim(lo * 1.35, max(0.25, d["logodds_gap"].max() * 1.6))
    ax.tick_params(axis="y", labelcolor=INK)
    ax.set_xlabel(f"Contribution to the gap in predicted log-odds, {target} minus {ref}", fontsize=9, color=INK2)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    total = dec["logodds_gap"].sum()
    top = dec.index[0]
    _style(ax, f"{LABEL[top]} explains the largest part of the {target}-{ref} gap",
           f"SHAP gap decomposition, model B. Total gap {total:+.2f} log-odds")
    _save(fig, name)


def fig_whatif(base_ek, wi_ek, base_ey, wi_ey):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    order = wi_ek.sort_values("uplift_pp")["aspect"]
    for ax, code, base, wi in [(axes[0], "EK", base_ek, wi_ek), (axes[1], "EY", base_ey, wi_ey)]:
        w = wi.set_index("aspect").reindex(order)
        ax.barh([LABEL[a] for a in order], w["uplift_pp"], color=COLOR[code], height=0.55)
        for i, (v, b) in enumerate(zip(w["uplift_pp"], w["best_peer"])):
            ax.text(v + 0.3, i, f"+{v:.1f} pp (as {b})", va="center", fontsize=8, color=INK)
        ax.set_xlim(0, max(wi_ek["uplift_pp"].max(), wi_ey["uplift_pp"].max()) * 1.45)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=9, length=0)
        ax.tick_params(axis="y", labelcolor=INK)
        ax.set_title(f"{'Emirates' if code == 'EK' else 'Etihad'}: baseline {base * 100:.0f}% recommend",
                     loc="left", fontsize=10, color=INK)
        ax.set_xlabel("Predicted recommend rate uplift, pp", fontsize=9, color=INK2)
    fig.suptitle("If one aspect were rated like the best peer's, how many more would recommend?",
                 x=0.01, ha="left", fontsize=12, color=INK, y=1.04)
    fig.tight_layout()
    _save(fig, "10_what_if_match_best_peer.png", y=-0.06)


def fig_calibration(y, p):
    frac, mean = calibration_curve(y, p, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(figsize=(5, 4.4))
    ax.plot([0, 1], [0, 1], color=INK2, linewidth=1, linestyle=(0, (4, 3)))
    ax.plot(mean, frac, marker="o", color="#257de0", linewidth=2)
    ax.set_xlabel("Predicted probability (decile mean)", fontsize=9, color=INK2)
    ax.set_ylabel("Observed recommend rate", fontsize=9, color=INK2)
    ax.grid(color=GRID, linewidth=0.8)
    _style(ax, "Ranks well, but over-predicts a little in unseen years",
           f"Test years were more negative ({y.mean():.0%} recommend) than training. Dashed = perfect")
    _save(fig, "11_calibration.png")


# ------------------------------------------------------------------ main
def main():
    FIG.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    df = load_data()
    split_counts = df.groupby("split").agg(n=("recommended", "size"), recommend_rate=("recommended", "mean"),
                                           start=("review_date", "min"), end=("review_date", "max"))
    res, models, preds = evaluate(df)
    te = df[df.split == "test"]
    imp = {}
    for v, feats in FEATURES.items():
        sv = shap_values(models[v], te[feats])
        imp[v] = pd.Series(np.abs(sv).mean(0), index=feats)
        models[v].booster_.save_model(str(MODELS / f"lgbm_{v}.txt"))
    fig_importance(imp["A"], imp["B"])
    fig_dependence(df, models["B"], FEATURES["B"])
    dec_ek = gap_decomposition(df, models["B"], FEATURES["B"], "EK", "QR")
    dec_ey = gap_decomposition(df, models["B"], FEATURES["B"], "EY", "QR")
    fig_gap(dec_ek, "EK", "QR", "08_gap_EK_vs_QR.png")
    fig_gap(dec_ey, "EY", "QR", "09_gap_EY_vs_QR.png")
    base_ek, wi_ek = match_best_peer(df, models["B"], FEATURES["B"], "EK")
    base_ey, wi_ey = match_best_peer(df, models["B"], FEATURES["B"], "EY")
    fig_whatif(base_ek, wi_ek, base_ey, wi_ey)
    fig_calibration(te["recommended"], preds["B"])
    hub = hub_penalty(df)
    out = {"split": split_counts, "metrics": res, "shap_importance": pd.DataFrame(imp).round(3),
           "gap_EK_vs_QR": dec_ek, "gap_EY_vs_QR": dec_ey, "what_if_EK": wi_ek, "what_if_EY": wi_ey,
           "hub_penalty": hub}
    md = ["# Driver model results (generated by `src/driver_model.py`)", ""]
    for k, v in out.items():
        md += [f"## {k}", "", v.round(3).to_markdown(), ""]
    md += [f"Baseline predicted recommend rate in the window: EK {base_ek:.3f}, EY {base_ey:.3f}", ""]
    (REPORTS / "model_results.md").write_text("\n".join(md), encoding="utf-8")
    (MODELS / "features.json").write_text(json.dumps(FEATURES, indent=2))
    return out


if __name__ == "__main__":
    o = main()
    for k in ["split", "metrics", "shap_importance", "hub_penalty"]:
        print(f"\n== {k}\n", o[k].round(3).to_string())
