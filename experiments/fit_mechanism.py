"""Sec. 6.1 / App. H: fit the downstream mechanism Y = b_z + a_h (th_h - T)_+ + a_c (T - th_c)_+ + eps (2015-2024).

T = population-weighted ERA5 daily mean temperature over the 30 cities; Y = French daily mean load (GW, RTE).
One intercept per year, one weekend effect; the thresholds (th_h, th_c) are chosen on a 0.5 degC grid.
Input: data/{cities,era5,rte_daily}.csv.  Output: results/mechanism.json.  Runtime: seconds.
"""
import json
import numpy as np
import pandas as pd

cities = pd.read_csv("data/cities.csv")
era = pd.read_csv("data/era5.csv").merge(cities[["city", "pop"]], on="city")
T = era.groupby("date").apply(lambda g: np.average(g.t_obs, weights=g["pop"]), include_groups=False).rename("T")
rte = pd.read_csv("data/rte_daily.csv").set_index("date")
d = rte.join(T, how="inner").reset_index()
d["date"] = pd.to_datetime(d["date"])
d = d[(d.date.dt.year >= 2015) & (d.date.dt.year <= 2024)]
d["Y"] = d.load_mw / 1000
d["wkend"] = (d.date.dt.dayofweek >= 5).astype(float)
d["year"] = d.date.dt.year
hol = ((d.date.dt.month == 8) | ((d.date.dt.month == 12) & (d.date.dt.day >= 24)) | ((d.date.dt.month == 1) & (d.date.dt.day <= 2)))
d = d[~hol]  # drop holiday periods (not part of the mechanism)

best = None  # least squares for every pair of thresholds; keep the smallest residual sum of squares
for th in np.arange(12, 19.01, 0.5):
    for tc in np.arange(18, 25.01, 0.5):
        X = np.column_stack([pd.get_dummies(d.year).values.astype(float), d.wkend, np.clip(th - d["T"], 0, None), np.clip(d["T"] - tc, 0, None)])
        beta, res, *_ = np.linalg.lstsq(X, d.Y.values, rcond=None)
        sse = ((d.Y.values - X @ beta) ** 2).sum()
        if best is None or sse < best[0]:
            best = (sse, th, tc, beta, X)
sse, th, tc, beta, X = best
resid = d.Y.values - X @ beta
ny = d.year.nunique()
base_wd = float(beta[ny - 1])  # last year (2024) baseline
mech = dict(a_h=float(beta[-2]), th_h=float(th), a_c=float(beta[-1]), th_c=float(tc), sigma=float(resid.std()),
            base=(base_wd, base_wd + float(beta[ny])))
print(mech, "R2", 1 - resid.var() / d.Y.var(), "n", len(d))
json.dump(mech, open("results/mechanism.json", "w"))
