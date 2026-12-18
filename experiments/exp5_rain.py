"""Sec. 6.4, fig_rain.pdf.  Real data, binary outcome: rain at noon (ERA5 > 0.1 mm in the hour ending at 12:00 local time) in 30 French cities,
2024-05 -> 2026-10.  Forecasts are the raw ensemble probabilities of precipitation (> 0.1 mm in the hour) issued by
GFS, ECMWF and ICON (Open-Meteo Historical Forecast API), used as they are.

F1 = raw GFS.  Candidates:
  A  raw ICON                                    switch to the model with the best Brier score
  B  raw ECMWF                                   switch to another, independently built model
  C  logistic stacking of (GFS, ECMWF)           built on top of F1
Users: cost-loss users (protect at cost C, or lose L if it rains); with t = C/L, protect iff p > t.  Since W is
binary, these are all the two-action users, covered by the threshold certificate of Sec. 5.5 with lambda_u = L.
Days are split into three folds by ISO week mod 3 (stacking / g_hat / evaluation), with cross-fitting.
Input: data/rain.csv (fetch_rain.py).  Output: results/rain.json.  Runtime: ~1 min.
"""
import json
import warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import SplineTransformer
from sklearn.pipeline import make_pipeline
from common import hoeffding, bernstein, block_boot

TS = np.round(np.arange(0.02, 0.981, 0.02), 2)
USERS = {"event organiser": 0.1, "commuter": 0.3, "farmer": 0.6}
EPS = 0.005


def logit(p):
    """Logit of probabilities clipped to [EPS, 1 - EPS] (raw ensemble probabilities can be 0 or 1)."""
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


class Pool:
    """g(p1, p2) = sigmoid(a logit p1 + b logit p2 + c)   (3 parameters)."""

    def __init__(self, spline=False):
        self.spline = spline

    def fit(self, p1, p2, y):
        X = np.column_stack([logit(p1), logit(p2)])
        if self.spline:  # richer learner: additive cubic splines of the two logits
            self.m = make_pipeline(SplineTransformer(n_knots=6, degree=3), LogisticRegression(C=10.0, max_iter=2000))
        else:
            self.m = LogisticRegression(C=1e4, max_iter=2000)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.m.fit(X, y)
        return self

    def predict(self, p1, p2):
        return self.m.predict_proba(np.column_stack([logit(p1), logit(p2)]))[:, 1]


def expense(p, y, t):
    """Cost-loss expense in units of L, for every t: protect (cost t) iff p > t, else lose 1 if rain."""
    act = p[:, None] > t[None, :]
    return np.where(act, t[None, :], y[:, None])


def cert_bin(p1, p2, y, delta=0.05):
    """Threshold certificate for binary W: sup_t D_hat(t) + Hoeffding / empirical Bernstein (R = 2)."""
    r = y - p2
    n = len(r)
    grid = np.unique(np.concatenate([p1, p2, [0.0]]))
    A = (p1[:, None] > grid[None, :]).astype(float) - (p2[:, None] > grid[None, :])
    D = (A * r[:, None]).mean(0)
    Vbar = (np.abs(A) * r[:, None] ** 2).sum(0).max() / (n - 1)
    s = max(D.max(), 0.0)
    return dict(supD=s, epsH=s + hoeffding(2.0, n, delta), epsB=s + bernstein(Vbar, 2.0, n, delta))


if __name__ == "__main__":
    d = pd.read_csv("data/rain.csv").dropna().reset_index(drop=True)
    d["date"] = pd.to_datetime(d.time)
    # Same event as the forecasts (> 0.1 mm in the hour).  ERA5 values are rounded to 0.1 mm by the archive, so a
    # recorded 0.1 (true amount in [0.05, 0.15)) is counted as dry; ">= 0.1" would count it as rain.
    y = (np.round(d.precipitation, 1) > 0.1).astype(float).values
    P = {m: d[f"p_{m}"].values / 100 for m in ("gfs", "ecmwf", "icon")}
    wk = d.date.dt.isocalendar()
    fold, week_id = wk.week.values % 3, (wk.year * 100 + wk.week).values
    print("n", len(d), "rain rate", y.mean().round(3), {m: round(float(((p - y) ** 2).mean()), 4) for m, p in P.items()})
    out = {"n": len(d), "rate": y.mean(), "users": USERS, "ts": TS.tolist(), "rot": [], "cand": {}, "rel": {}}
    for m, p in P.items():  # reliability diagrams of the raw forecasts
        b = np.clip((p * 10).astype(int), 0, 9)
        out["rel"][m] = dict(x=[float(p[b == k].mean()) for k in range(10) if (b == k).sum() > 30],
                             y=[float(y[b == k].mean()) for k in range(10) if (b == k).sum() > 30])
    cands = ["A", "B", "C"]
    E = {c: {"F1": [], "F2": [], "F3": []} for c in cands}
    BR = {c: {"F1": [], "F2": [], "F3": []} for c in cands}
    idx = []
    for r in range(3):  # cross-fitting: fold r fits the stacking, r+1 fits g_hat, r+2 is tested / evaluated
        tr, fm, ev = fold == r, fold == (r + 1) % 3, fold == (r + 2) % 3
        stack = Pool().fit(P["gfs"][tr], P["ecmwf"][tr], y[tr])
        F2s = {"A": P["icon"], "B": P["ecmwf"], "C": stack.predict(P["gfs"], P["ecmwf"])}
        p1 = P["gfs"]
        rot = {}
        for c in cands:
            p2 = F2s[c]
            res = {}
            for lname, sp in (("pool", False), ("spline", True)):
                g = Pool(spline=sp).fit(p1[fm], p2[fm], y[fm])
                g3 = g.predict(p1[ev], p2[ev])
                dlt = (p2[ev] - y[ev]) ** 2 - (g3 - y[ev]) ** 2
                n = ev.sum()
                res[lname] = dict(delta=dlt.mean(), tH=hoeffding(2.0, n, 0.05), tB=bernstein(dlt.var(ddof=1), 2.0, n, 0.05))
                res[lname]["rejH"], res[lname]["rejB"] = bool(res[lname]["delta"] > res[lname]["tH"]), bool(res[lname]["delta"] > res[lname]["tB"])
                if lname == "pool":
                    F3 = g3
            res["cert"] = cert_bin(p1[ev], p2[ev], y[ev])
            rot[c] = res
            for nm, p in (("F1", p1[ev]), ("F2", p2[ev]), ("F3", F3)):
                E[c][nm].append(expense(p, y[ev], TS))
                BR[c][nm].append((p - y[ev]) ** 2)
        idx.append(np.where(ev)[0])
        out["rot"].append(rot)
        print("rotation", r, json.dumps({c: {k: {kk: round(float(vv), 4) for kk, vv in v.items()} for k, v in rot[c].items()} for c in cands}))
    idx = np.concatenate(idx)
    yev = y[idx]
    perf = TS[None, :] * yev[:, None]  # perfect forecast: protect exactly when it rains
    for c in cands:
        L = {k: np.vstack(v) for k, v in E[c].items()}
        B = {k: np.concatenate(v) for k, v in BR[c].items()}
        den = L["F1"].mean(0) - perf.mean(0)
        res = {"brier": {k: float(v.mean()) for k, v in B.items()}}
        for nm in ("F2", "F3"):
            V = (L[nm] - L["F1"]) / den[None, :] * 100
            lo, hi = block_boot(V, week_id[idx], B=1000)
            res[nm] = dict(mean=V.mean(0).tolist(), lo=lo.tolist(), hi=hi.tolist())
        # certified bound on the harm of every cost-loss user, in % of her excess expense (pooled over rotations)
        epsB = np.mean([rot[c]["cert"]["epsB"] for rot in out["rot"]])
        epsH = np.mean([rot[c]["cert"]["epsH"] for rot in out["rot"]])
        res["certB_rel"] = (100 * epsB / den).tolist()
        res["certH_rel"] = (100 * epsH / den).tolist()
        out["cand"][c] = res
        print(c, "Brier", {k: round(v, 4) for k, v in res["brier"].items()},
              {u: (round(res["F2"]["mean"][list(TS).index(t)], 1), round(res["F3"]["mean"][list(TS).index(t)], 1)) for u, t in USERS.items()})
    json.dump(out, open("results/rain.json", "w"), default=float)
