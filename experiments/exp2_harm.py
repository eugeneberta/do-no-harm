"""Sec. 6.2, fig_harm.pdf: who is harmed by each update, and the corrected forecast F3 = g_hat(F1, F2).

Exact risks of F1, F2 and Gamma12 for the three users on 5 * 10^5 samples; then REPS times: run the test on
N_TEST samples and evaluate the fitted g as F3.  Risks are reported relative to the avoidable risk of F1.
Output: results/exp2_harm.json.  Runtime: ~15 min.
"""
import json
import numpy as np
from common import load_mechanism, make_users, risk, oracle_risk, brier_exp, reject_test
from synth import sample, SCEN

N_TEST = 20_000          # data available to the forecasting team (split in two for the test)
REPS = 20
mech = load_mechanism()
users = make_users(mech)


def rel(rF, r1, ro):
    """Risk change relative to F1, in % of the avoidable risk R(F1) - R(delta_W)."""
    return 100 * (rF - r1) / (r1 - ro)


if __name__ == "__main__":
    out = {}
    for sc in SCEN:
        big = sample(500_000, sc, np.random.default_rng(7))
        F1, F2, Ga = big["F1"], big["F2"], big["Gall"]
        res = {"brier": {}, "users": {u.short: {} for u in users}, "rejH": [], "rejB": []}
        b1 = brier_exp(F1, Ga).mean()
        res["brier"]["F2"] = float(100 * (brier_exp(F2, Ga).mean() - b1) / b1)
        res["brier"]["G12"] = float(100 * (brier_exp(big["G12"], Ga).mean() - b1) / b1)
        base = {}
        for u in users:
            r1, ro = risk(u, F1, Ga), oracle_risk(u, Ga)
            base[u.short] = (r1, ro)
            res["users"][u.short]["F2"] = rel(risk(u, F2, Ga), r1, ro)
            res["users"][u.short]["G12"] = rel(risk(u, big["G12"], Ga), r1, ro)
            res["users"][u.short]["F3"] = []
        res["brier"]["F3"] = []
        for k in range(REPS):
            rng = np.random.default_rng(1000 + k)
            a, b = sample(N_TEST // 2, sc, rng), sample(N_TEST // 2, sc, rng)
            t = reject_test(a["F1"], a["F2"], a["w"], b["F1"], b["F2"], b["w"])
            res["rejH"].append(bool(t["rejH"]))
            res["rejB"].append(bool(t["rejB"]))
            F3 = t["g"].predict(F1, F2)
            res["brier"]["F3"].append(float(100 * (brier_exp(F3, Ga).mean() - b1) / b1))
            for u in users:
                r1, ro = base[u.short]
                res["users"][u.short]["F3"].append(rel(risk(u, F3, Ga), r1, ro))
        out[sc] = res
        print(sc, json.dumps({k: (np.mean(v) if isinstance(v, list) else v) for k, v in res["brier"].items()}),
              {u: {k: (round(np.mean(v), 1)) for k, v in d.items()} for u, d in res["users"].items()},
              "rejB", np.mean(res["rejB"]), "rejH", np.mean(res["rejH"]), flush=True)
    json.dump(out, open("results/exp2_harm.json", "w"))
