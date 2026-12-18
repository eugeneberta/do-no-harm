"""Semi-synthetic temperature forecasts with exact posteriors.

Regime R in {winter, summer} (prob 1/2 each), T | R ~ N(mu_R, s_R^2), W = bin(T).
NWP-like signals X_k = T + e_k, e_k ~ N(0, sigma_k(R)^2) independent.
Every forecast below is a Gaussian posterior (or a deterministic distortion of one) that
reveals (R, its linear statistic), so Gamma_12 = L(W | F1, F2) is an exact Gaussian conditioning.

Scenarios (F1 = L(W | R, X1) throughout):
  S0  built on top          F2 = L(W | R, X1, X2)               contract holds
  S1  better, independent   F2 = L(W | R, X2)                   Blackwell-dominates F1, contract fails
  S2  forgetting            F2 = L(W | R, X3), X3 summer-tuned  better Brier, harms winter users
  S3  uninformative         F2 = sharpened F1 + random shift    no new information
"""
import numpy as np

from common import gauss_bins, to_bin

MU = np.array([5.0, 18.0])      # winter, summer climatological mean (degC)
S = np.array([4.0, 3.0])        # climatological sd
SIG = {                          # forecast error sd per regime
    "X1": np.array([2.0, 2.0]),  # old model
    "X2": np.array([1.3, 1.3]),  # better model
    "X3": np.array([3.2, 0.7]),  # summer-tuned model: poor in winter, excellent in summer
}
SCEN = ["S0", "S1", "S2", "S3"]
LABEL = {"S0": "built on top", "S1": "better, independent", "S2": "forgetting", "S3": "uninformative"}
SHARP, JITTER = 0.6, 0.8         # S3: sd multiplied by SHARP, mean shifted by N(0, (JITTER sd1)^2)


def posterior(R, X, keys):
    """Mean and sd of the Gaussian posterior of T given the regime R and the signals X[k], k in keys."""
    prec = 1 / S[R] ** 2
    num = MU[R] / S[R] ** 2
    for k in keys:
        prec = prec + 1 / SIG[k][R] ** 2
        num = num + X[k] / SIG[k][R] ** 2
    return num / prec, 1 / np.sqrt(prec)


def sample(n, scen, rng):
    """Draw n days of scenario scen.  Returns F1, F2 (n, K), G12 = Gamma12 = L(W | F1, F2) (exact),
    Gall = L(W | R, X1, X2, X3) (used to compute risks without the noise of W), the bin w and the regime R."""
    R = rng.integers(0, 2, n)
    T = MU[R] + S[R] * rng.standard_normal(n)
    X = {k: T + SIG[k][R] * rng.standard_normal(n) for k in SIG}
    m1, s1 = posterior(R, X, ["X1"])
    F1 = gauss_bins(m1, s1)
    if scen == "S0":
        F2 = gauss_bins(*posterior(R, X, ["X1", "X2"]))
        G12 = F2
    elif scen == "S1":
        F2 = gauss_bins(*posterior(R, X, ["X2"]))
        G12 = gauss_bins(*posterior(R, X, ["X1", "X2"]))
    elif scen == "S2":
        F2 = gauss_bins(*posterior(R, X, ["X3"]))
        G12 = gauss_bins(*posterior(R, X, ["X1", "X3"]))
    elif scen == "S3":
        F2 = gauss_bins(m1 + JITTER * s1 * rng.standard_normal(n), SHARP * s1)
        G12 = F1  # the shift is independent noise: (F1, F2) carries no more than F1
    else:
        raise ValueError(scen)
    Gall = gauss_bins(*posterior(R, X, ["X1", "X2", "X3"]))  # law of W given everything
    w = to_bin(T)
    return dict(F1=F1, F2=F2, G12=G12, Gall=Gall, w=w, R=R)
