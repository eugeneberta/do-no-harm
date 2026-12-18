"""Sec. 6.2, fig_reject.pdf: level and power of the rejection test (Prop. 5.3), Hoeffding vs empirical Bernstein.

For each scenario S0-S3 and sample size n, draws REPS independent samples, fits the pool g on one half and runs
the test on the other half.  Also computes the true gap E[d(F2, Gamma12)] on 10^6 samples (Table 1).
Output: results/exp1_reject.json (resumable: finished (scenario, n) pairs are skipped).  Runtime: ~1 h on 6 cores.
"""
import json
import os

import numpy as np
from joblib import Parallel, delayed

from common import reject_test, brier_div
from synth import sample, SCEN

NS = [250, 500, 1000, 2000, 5000, 10_000, 20_000, 50_000, 100_000]
REPS = 200
ALPHA = 0.05


def one(sc, n, seed):
    """One repetition: returns [Delta_hat, Hoeffding threshold, Bernstein threshold]."""
    rng = np.random.default_rng(seed)
    a, b = sample(n // 2, sc, rng), sample(n - n // 2, sc, rng)
    r = reject_test(a["F1"], a["F2"], a["w"], b["F1"], b["F2"], b["w"], alpha=ALPHA)
    return [r["delta"], r["tH"], r["tB"]]


if __name__ == "__main__":
    path = "results/exp1_reject.json"
    out = json.load(open(path)) if os.path.exists(path) else {"ns": NS, "reps": REPS, "alpha": ALPHA, "gap": {}, "runs": {}}
    big = {sc: sample(1_000_000, sc, np.random.default_rng(99)) for sc in SCEN}
    for sc in SCEN:
        out["gap"][sc] = float(brier_div(big[sc]["F2"], big[sc]["G12"]).mean())
    del big
    for sc in SCEN:
        for n in NS:
            if f"{sc}_{n}" in out["runs"]:
                continue
            reps = REPS
            res = Parallel(n_jobs=6)(delayed(one)(sc, n, 10_000 * NS.index(n) + 1000 * SCEN.index(sc) + k) for k in range(reps))
            res = np.array(res)
            out["runs"][f"{sc}_{n}"] = res.tolist()
            print(sc, n, "rejH", (res[:, 0] > res[:, 1]).mean(), "rejB", (res[:, 0] > res[:, 2]).mean(), flush=True)
            json.dump(out, open(path, "w"))
