"""Sec. 6.3, fig_certify.pdf: certified slack (Prop. 5.7) vs n for the threshold, linear and Gaussian-RKHS classes.

Under S0, S1, S2: true CE of each class on 10^6 samples (2 * 10^4 for the RKHS), then the certified slack with
both bounds for REPS samples of each size, and the coverage P(true CE <= eps_hat) over 300 samples of size 10^4.
Output: results/exp3_certify.json.  Runtime: ~1 h (dominated by the O(n^2) RKHS estimate).
"""
import json
import numpy as np
from common import (load_mechanism, make_users, risk, cert_thresholds, cert_linear, cert_rkhs, true_ce_thresholds,
                    true_ce_linear, true_ce_rkhs, median_bandwidth)
from synth import sample

SC = ["S0", "S1", "S2"]
NS_FAST = [1000, 2000, 5000, 10_000, 20_000, 50_000, 100_000, 200_000, 500_000, 1_000_000]
NS_RKHS = [500, 1000, 2000, 5000, 10_000, 20_000]
REPS = 5
mech = load_mechanism()
load, peaker, reserve = make_users(mech)

if __name__ == "__main__":
    out = {"ns_fast": NS_FAST, "ns_rkhs": NS_RKHS, "truth": {}, "thr": {}, "lin": {}, "rkhs": {}, "ell": {}, "coverage": {}}
    for sc in SC:
        big = sample(1_000_000, sc, np.random.default_rng(5))
        F1, F2, G12, Ga = big["F1"], big["F2"], big["G12"], big["Gall"]
        ell = median_bandwidth(*[sample(2000, sc, np.random.default_rng(6))[k] for k in ("F1", "F2")])
        out["ell"][sc] = ell
        sub = slice(0, 20_000)
        out["truth"][sc] = dict(
            thr=true_ce_thresholds(F1, F2, G12), lin=float(true_ce_linear(F1, F2, G12)),
            rkhs=float(true_ce_rkhs(F1[sub], F2[sub], G12[sub], ell)),
            harm_peaker=(risk(peaker, F2, Ga) - risk(peaker, F1, Ga)) / peaker.lam,
            harm_load=(risk(load, F2, Ga) - risk(load, F1, Ga)) / load.lin_norm())
        print(sc, out["truth"][sc], flush=True)
        del big
        for cls, ns, fn in (("thr", NS_FAST, cert_thresholds), ("lin", NS_FAST, cert_linear), ("rkhs", NS_RKHS, None)):
            rows = []
            for n in ns:
                for k in range(REPS):
                    d = sample(n, sc, np.random.default_rng(100_000 * k + n))
                    c = cert_rkhs(d["F1"], d["F2"], d["w"], ell) if cls == "rkhs" else fn(d["F1"], d["F2"], d["w"])
                    rows.append([n, k, c["ce"], c["V"], c["epsH"], c["epsB"]])
                print(sc, cls, n, np.round(np.median(np.array(rows)[-REPS:, 2:], 0), 5), flush=True)
            out[cls][sc] = rows
        # coverage of the certificate: P(true CE <= eps_hat) at n = 10^4
        for cls, fn in (("thr", cert_thresholds), ("lin", cert_linear)):
            hits = []
            for k in range(300):
                d = sample(10_000, sc, np.random.default_rng(7_000_000 + k))
                c = fn(d["F1"], d["F2"], d["w"])
                hits.append([c["epsH"] >= out["truth"][sc][cls], c["epsB"] >= out["truth"][sc][cls]])
            out["coverage"][f"{cls}_{sc}"] = np.mean(hits, 0).tolist()
            print("coverage", cls, sc, np.mean(hits, 0), flush=True)
    json.dump(out, open("results/exp3_certify.json", "w"), default=float)
