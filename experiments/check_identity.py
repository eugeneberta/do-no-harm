"""Sanity checks of the semi-synthetic generator (App. H); prints, writes nothing.

For each scenario: Brier scores of F1, F2 and Gamma12, the gap E[d(F2, Gamma12)], and each user's risk change
for F2 and Gamma12.  Under S0 (contract holds), it also checks numerically the identity of Theorem 4.13
(the do-no-harm contract), R(F1) - R(F2) = E[d_S(F1, F2)], for the three users.  Runtime: about a minute.
"""
import numpy as np

from common import COLD, brier_exp, brier_div, load_mechanism, make_users, oracle_risk, risk
from synth import SCEN, sample

rng = np.random.default_rng(0)
users = make_users(load_mechanism())
for sc in SCEN:
    d = sample(400_000, sc, rng)
    F1, F2, G12, Ga = d["F1"], d["F2"], d["G12"], d["Gall"]
    b1, b2, b12 = [brier_exp(F, Ga).mean() for F in (F1, F2, G12)]
    line = f"{sc}: Brier F1 {b1:.4f} F2 {b2:.4f} G12 {b12:.4f} gap {brier_div(F2, G12).mean():.5f} |"
    for u in users:
        r1, r2, r12, ro = risk(u, F1, Ga), risk(u, F2, Ga), risk(u, G12, Ga), oracle_risk(u, Ga)
        line += f" {u.short}: {100 * (r2 - r1) / (r1 - ro):+.1f}% / G12 {100 * (r12 - r1) / (r1 - ro):+.1f}%"
    print(line)
    if sc == "S0":
        for u in users:
            # divergence d_S(F1, F2) = E_{W ~ F2}[S(F1, W) - S(F2, W)]; under the contract F2 = Gamma12
            dS = ((u.scores(F1) - u.scores(F2)) * F2).sum(1).mean()
            print("  identity", u.short, "R(F1) - R(F2) =", round(risk(u, F1, Ga) - risk(u, F2, Ga), 5), " E[d_S] =", round(dS, 5))
print("P(T < 0)", COLD[d["w"]].mean())
