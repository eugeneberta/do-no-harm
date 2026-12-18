"""Shared tools for the semi-synthetic experiments of Section 6 (and the bootstrap / plot style of all of them).

Outcome space: daily mean temperature in K = 16 bins of 2 degC.  Forecasts are arrays of shape (n, K) whose rows
lie in the simplex; outcomes w are integer bin indices of shape (n,).

Contents
  * outcome space and Brier score
  * downstream users (Sec. 6.1): mechanism, load forecaster, peaker operator, reserve sizer, their exact risks
  * concentration bounds: Hoeffding (as in the paper) and empirical Bernstein (Remark 6.8)
  * rejection test (Prop. 5.3) with the logarithmic-pool learner
  * certificates (Prop. 5.7) for the threshold, linear and Gaussian-RKHS classes (Sec. 5.5), and their true values
  * block bootstrap over weeks, plotting style
"""
import json
import os

import numpy as np
from scipy.special import ndtr
from scipy.stats import norm

# ----------------------------------------------------------------------------- outcome space
EDGES = np.arange(-2.0, 26.1, 2.0)  # interior edges -2, 0, ..., 26  -> 16 bins
K = len(EDGES) + 1
CENTERS = np.concatenate([[EDGES[0] - 1.0], (EDGES[:-1] + EDGES[1:]) / 2, [EDGES[-1] + 1.0]])
COLD = CENTERS < 0  # the event {T < 0 degC}


def to_bin(t):
    """Bin index (0..K-1) of temperatures t."""
    return np.searchsorted(EDGES, t, side="right")


def gauss_bins(mean, sd):
    """Probabilities of the K bins under N(mean, sd^2); mean, sd of shape (n,)."""
    z = (EDGES[None, :] - mean[:, None]) / sd[:, None]
    c = ndtr(z)
    c = np.concatenate([np.zeros((len(mean), 1)), c, np.ones((len(mean), 1))], axis=1)
    p = np.diff(c, axis=1)
    p = np.clip(p, 0, None)
    return p / p.sum(1, keepdims=True)


def onehot(w):
    """Dirac forecasts delta_w as an (n, K) array."""
    e = np.zeros((len(w), K))
    e[np.arange(len(w)), w] = 1.0
    return e


# ----------------------------------------------------------------------------- scores
def brier_exp(F, P):
    """E_{W ~ P}[ ||F - delta_W||^2 / 2 ], row-wise (P can be one-hot).  The factor 1/2 puts the score in [0, 1]
    and makes it coincide with the binary Brier score (p - w)^2 when there are two outcomes."""
    return 0.5 * ((F ** 2).sum(1) - 2 * (F * P).sum(1) + 1.0)


def brier_div(F, G):
    """Divergence of the Brier score, d(F, G) = ||F - G||^2 / 2, row-wise."""
    return 0.5 * ((F - G) ** 2).sum(1)


# ----------------------------------------------------------------------------- downstream users
class Mechanism:
    """Daily national load Y = b_z + a_h (th_h - t_W)_+ + a_c (t_W - th_c)_+ + eps, in GW.

    Defaults are overwritten by the fit on RTE data (fit_mechanism.py -> results/mechanism.json, see load_mechanism).
    The day-type baseline b_z cancels in every induced score below, so the users' scores do
    not depend on Z (Assumption C2 holds and the contract need not include Z).
    """

    def __init__(self, a_h=2.3, th_h=15.0, a_c=0.6, th_c=21.0, sigma=2.0, base=(55.0, 48.0)):
        self.a_h, self.th_h, self.a_c, self.th_c, self.sigma, self.base = a_h, th_h, a_c, th_c, sigma, base

    def m(self):  # temperature-dependent part of the mean load, per bin
        return self.a_h * np.clip(self.th_h - CENTERS, 0, None) + self.a_c * np.clip(CENTERS - self.th_c, 0, None)


class LoadForecaster:
    """Squared loss on Y; Bayes action = predictive mean.  S(f,w) = (<f,m> - m_w)^2 + sigma^2."""
    name = "Load forecaster"
    short = "load"

    def __init__(self, mech):
        self.mu = mech.m()
        self.sigma = mech.sigma

    def scores(self, F):
        a = F @ self.mu
        return (a[:, None] - self.mu[None, :]) ** 2 + self.sigma ** 2

    def lin_norm(self):
        """Smallest 2||mu - c 1||^2 (shifting mu by a constant does not change the test function)."""
        return 2 * ((self.mu - self.mu.mean()) ** 2).sum()


class ReserveSizer:
    """Pinball loss at level tau on Y; Bayes action = tau-quantile of the predictive mixture."""
    name = "Reserve sizer"
    short = "reserve"

    def __init__(self, mech, tau=0.95):
        self.mu = mech.m()
        self.sigma = mech.sigma
        self.tau = tau

    def action(self, F, iters=60):
        lo = np.full(len(F), self.mu.min() - 6 * self.sigma)
        hi = np.full(len(F), self.mu.max() + 6 * self.sigma)
        for _ in range(iters):
            mid = (lo + hi) / 2
            cdf = (F * ndtr((mid[:, None] - self.mu[None, :]) / self.sigma)).sum(1)
            up = cdf < self.tau
            lo = np.where(up, mid, lo)
            hi = np.where(up, hi, mid)
        return (lo + hi) / 2

    def scores(self, F):
        a = self.action(F)
        u = (a[:, None] - self.mu[None, :]) / self.sigma
        return (a[:, None] - self.mu[None, :]) * (ndtr(u) - self.tau) + self.sigma * norm.pdf(u)


class PeakerOperator:
    """Two actions: commission peaking capacity (cost c) or not (penalty p if a cold spell T < 0 occurs).
    Bayes action: commission iff p * F(T<0) > c.  Covered by the threshold class with lambda_u = p."""
    name = "Peaker operator"
    short = "peaker"

    def __init__(self, c=1.0, p=5.0):
        self.c, self.p = c, p
        self.lam = p
        self.t = c / p

    def scores(self, F):
        act = (F[:, COLD].sum(1) * self.p > self.c)
        S = np.where(act[:, None], self.c, self.p * COLD[None, :].astype(float))
        return S


def load_mechanism(path="results/mechanism.json"):
    """Mechanism fitted on RTE data if available, else the defaults."""
    return Mechanism(**json.load(open(path))) if os.path.exists(path) else Mechanism()


def make_users(mech):
    """The three users of Sec. 6.1, in the order used in the figures."""
    return [LoadForecaster(mech), PeakerOperator(), ReserveSizer(mech)]


def risk(user, F, P):
    """Expected loss E[S_u(F, W)] computed as the mean of <S_u(F_j, .), P_j> (P_j = law of W given data)."""
    return float((user.scores(F) * P).sum(1).mean())


def oracle_risk(user, P):
    """Risk of the perfect forecast delta_W, averaged with W ~ P_j."""
    S = user.scores(np.eye(K))  # S[w', w] = score of announcing delta_{w'} when w happens
    return float((P * np.diag(S)[None, :]).sum(1).mean())


# ----------------------------------------------------------------------------- concentration bounds
def hoeffding(R, n, a):
    """One-sided Hoeffding deviation at level a for the mean of n variables with range R."""
    return R * np.sqrt(np.log(1 / a) / (2 * n))


def bernstein(V, R, n, a):
    """Empirical Bernstein (Maurer & Pontil 2009, Thm 4), variables with range R, sample variance V.
    Thm 4 is stated for [0, 1]-valued variables; rescaling by R gives sqrt(2 V log(2/a) / n) + 7 R log(2/a) / (3(n-1))."""
    L = np.log(2 / a)
    return np.sqrt(2 * V * L / n) + 7 * R * L / (3 * (n - 1))


# ----------------------------------------------------------------------------- rejection test
class LogPool:
    """Generalised logarithmic pooling: g(F1, F2)_w  propto  exp(a log F1_w + b log F2_w + c_w).
    K + 2 parameters, fitted by maximum likelihood.  For Gaussian posteriors with conditionally independent
    signals, log L(W | F1, F2) = log F1 + log F2 - log prior + const, so the family is (nearly) well specified."""

    def __init__(self, ridge=1e-4):
        self.ridge = ridge

    def _logits(self, th, L1, L2):
        return th[0] * L1 + th[1] * L2 + th[2:][None, :]

    def fit(self, F1, F2, w):
        from scipy.optimize import minimize
        from scipy.special import logsumexp
        L1, L2 = np.log(np.clip(F1, 1e-6, 1)), np.log(np.clip(F2, 1e-6, 1))
        Y = onehot(w)
        n = len(w)

        def f(th):
            Z = self._logits(th, L1, L2)
            lse = logsumexp(Z, axis=1)
            P = np.exp(Z - lse[:, None])
            loss = (lse - (Z * Y).sum(1)).mean() + self.ridge * (th[2:] ** 2).sum()
            G = (P - Y) / n
            grad = np.concatenate([[(G * L1).sum(), (G * L2).sum()], G.sum(0) + 2 * self.ridge * th[2:]])
            return loss, grad

        th0 = np.concatenate([[0.0, 1.0], np.zeros(K)])
        self.th = minimize(f, th0, jac=True, method="L-BFGS-B").x
        return self

    def predict(self, F1, F2):
        from scipy.special import softmax
        L1, L2 = np.log(np.clip(F1, 1e-6, 1)), np.log(np.clip(F2, 1e-6, 1))
        return softmax(self._logits(self.th, L1, L2), axis=1)


def reject_test(F1a, F2a, wa, F1b, F2b, wb, alpha=0.05, learner=None):
    """Split test of Prop. 5.3 with the Brier score (R = 2): fit g on part a, evaluate on part b.
    Rejects when the held-out Brier gain of g over F2 exceeds the Hoeffding (tH) or Bernstein (tB) threshold;
    the fitted g is returned, since g(F1, F2) is the corrected forecast F3 of Sec. 5.3."""
    g = (learner or LogPool()).fit(F1a, F2a, wa)
    G = g.predict(F1b, F2b)
    E = onehot(wb)
    d = brier_exp(F2b, E) - brier_exp(G, E)
    n = len(d)
    delta, V = d.mean(), d.var(ddof=1)
    tH, tB = hoeffding(2.0, n, alpha), bernstein(V, 2.0, n, alpha)
    return dict(delta=delta, tH=tH, tB=tB, rejH=delta > tH, rejB=delta > tB, g=g)


# ----------------------------------------------------------------------------- certificates (Prop. 5.7)
def cert_thresholds(F1, F2, w, delta=0.05):
    """Threshold class on the event {T < 0}: h_t = (1{p1 > t} - 1{p2 > t}) e_cold, R = 2.
    Exact scan.  Returns sup_t D_hat(t), the variance proxy sup_t mean(l_t^2), and both certified slacks."""
    p1, p2 = F1[:, COLD].sum(1), F2[:, COLD].sum(1)
    r = COLD[w].astype(float) - p2
    n = len(r)
    # D_hat(t) = n^-1 sum over points with value > t of their weight; points (p1_j, +r_j), (p2_j, -r_j).
    v = np.concatenate([p1, p2])
    wt = np.concatenate([r, -r])
    o = np.argsort(v, kind="mergesort")
    vs, cum = v[o], np.cumsum(wt[o])
    tot = cum[-1]
    cand = np.unique(np.concatenate([vs, [0.0]]))  # D is constant between consecutive candidates
    idx = np.searchsorted(vs, cand, side="right") - 1
    below = np.where(idx >= 0, cum[np.maximum(idx, 0)], 0.0)
    sup_D = max(((tot - below) / n).max(), 0.0)
    # variance proxy: sup_t n^-1 sum_j 1{lo_j <= t < hi_j} r_j^2  (sweep, removals before additions at ties)
    lo, hi = np.minimum(p1, p2), np.maximum(p1, p2)
    ev_t = np.concatenate([hi, lo])
    ev_v = np.concatenate([-r ** 2, r ** 2])
    ev_k = np.concatenate([np.zeros(n), np.ones(n)])
    o = np.lexsort((ev_k, ev_t))
    Vbar = max(np.cumsum(ev_v[o]).max(), 0.0) / (n - 1)
    R = 2.0
    return dict(ce=sup_D, V=Vbar, epsH=sup_D + hoeffding(R, n, delta), epsB=sup_D + bernstein(Vbar, R, n, delta))


def true_ce_thresholds(F1, F2, G12, grid=2001):
    """True CE of the threshold class, with the exact residual Gamma12 - F2 in place of delta_W - F2 (grid over t)."""
    p1, p2, g = F1[:, COLD].sum(1), F2[:, COLD].sum(1), G12[:, COLD].sum(1)
    ts = np.linspace(0, 1, grid)
    r = g - p2
    best = 0.0
    for t in ts:
        best = max(best, np.mean(((p1 > t).astype(float) - (p2 > t)) * r))
    return best


def cert_linear(F1, F2, w, delta=0.05, chunk=200_000):
    """Linear class h_Theta(v) = Theta^T (f2 - f1), nuclear-norm unit ball, R = 4.
    CE_hat = ||C_hat||_op.  Variance proxy: lambda_max of mean (b b^T) kron (a a^T) (Frobenius relaxation)."""
    a = F2 - F1
    b = onehot(w) - F2
    n = len(a)
    C = a.T @ b / n
    ce = np.linalg.norm(C, 2)
    # sup_Theta mean(l_Theta^2) over the nuclear ball <= over the Frobenius ball = lambda_max(mean vec(A_j) vec(A_j)^T),
    # with A_j = a_j b_j^T; accumulated in chunks to bound memory.
    M = np.zeros((K * K, K * K))
    for s in range(0, n, chunk):
        X = (b[s:s + chunk, :, None] * a[s:s + chunk, None, :]).reshape(-1, K * K)
        M += X.T @ X
    Vbar = np.linalg.eigvalsh(M / n)[-1] * n / (n - 1)
    R = 4.0
    return dict(ce=ce, V=Vbar, epsH=ce + hoeffding(R, n, delta), epsB=ce + bernstein(Vbar, R, n, delta), C=C)


def true_ce_linear(F1, F2, G12):
    """True CE of the linear class: ||E[(F2 - F1)(Gamma12 - F2)^T]||_op."""
    return np.linalg.norm((F2 - F1).T @ (G12 - F2) / len(F1), 2)


def _kernel_blocks(X, ell, rows=2000):
    """Yield row blocks of the Gaussian Gram matrix of X (bandwidth ell), to keep memory O(rows * n)."""
    n = len(X)
    sq = (X ** 2).sum(1)
    for s in range(0, n, rows):
        D = sq[s:s + rows, None] + sq[None, :] - 2 * X[s:s + rows] @ X.T
        yield s, np.exp(-np.clip(D, 0, None) / (2 * ell ** 2))


def cert_rkhs(F1, F2, w, ell, delta=0.05):
    """Gaussian kernel k(v,v') = exp(-||v-v'||^2 / 2 ell^2) I_K on v = (f1, f2), unit ball, R = 4.
    CE_hat^2 = n^-2 sum_ij k_ij <r_i, r_j>.  Variance proxy: ||G||_F / n >= lambda_max(G) / n."""
    X = np.hstack([F1, F2])
    r = onehot(w) - F2
    n = len(r)
    s1 = s2 = 0.0  # s1 = sum_ij G_ij, s2 = ||G||_F^2 with G_ij = k_ij <r_i, r_j>
    for s, Kb in _kernel_blocks(X, ell):
        Gb = Kb * (r[s:s + len(Kb)] @ r.T)
        s1 += Gb.sum()
        s2 += (Gb ** 2).sum()
    ce = np.sqrt(max(s1, 0.0)) / n
    Vbar = np.sqrt(s2) / n * n / (n - 1)
    R = 4.0
    return dict(ce=ce, V=Vbar, epsH=ce + hoeffding(R, n, delta), epsB=ce + bernstein(Vbar, R, n, delta))


def true_ce_rkhs(F1, F2, G12, ell):
    """U-statistic with the exact conditional residual rbar = Gamma12 - F2."""
    X = np.hstack([F1, F2])
    r = G12 - F2
    n = len(r)
    s1 = 0.0
    for s, Kb in _kernel_blocks(X, ell):
        Gb = Kb * (r[s:s + len(Kb)] @ r.T)
        s1 += Gb.sum() - np.trace(Gb[:, s:s + len(Kb)])
    return np.sqrt(max(s1, 0.0) / (n * (n - 1)))


def median_bandwidth(F1, F2, m=2000, seed=0):
    """Median heuristic: median pairwise distance between the v = (f1, f2) of m points."""
    rng = np.random.default_rng(seed)
    X = np.hstack([F1, F2])
    i = rng.choice(len(X), size=min(m, len(X)), replace=False)
    D = np.sqrt(((X[i, None, :] - X[None, i, :]) ** 2).sum(-1))
    return float(np.median(D[np.triu_indices(len(i), 1)]))


# ----------------------------------------------------------------------------- block bootstrap (real data)
def block_boot(vals, weeks, B=2000, seed=0):
    """Bootstrap over ISO weeks of the mean of vals (n, m); returns the 2.5% and 97.5% quantiles.
    Whole weeks are resampled, which keeps the dependence across cities and consecutive days."""
    rng = np.random.default_rng(seed)
    uw = np.unique(weeks)
    idx = [np.where(weeks == u)[0] for u in uw]
    sums = np.array([vals[i].sum(0) for i in idx])
    cnts = np.array([len(i) for i in idx])
    bs = []
    for _ in range(B):
        s = rng.integers(0, len(uw), len(uw))
        bs.append(sums[s].sum(0) / cnts[s].sum())
    return np.quantile(np.array(bs), [0.025, 0.975], axis=0)


# ----------------------------------------------------------------------------- plotting style
COL = dict(F1="#8a8984", F2="#eb6834", F3="#2a78d6", oracle="#0b0b0b",
           S0="#1baf7a", S1="#6250d6", S2="#e34948", S3="#eda100", ink="#0b0b0b", muted="#6b6a66", grid="#e4e3df")
MARK = dict(S0="o", S1="s", S2="D", S3="^")


def setup_mpl():
    """Matplotlib style of the paper figures (LaTeX text, light grid)."""
    import matplotlib as mpl
    mpl.rcParams.update({
        "text.usetex": True, "font.family": "serif", "font.serif": ["Computer Modern Roman"],
        "text.latex.preamble": r"\usepackage{amsmath}\usepackage{amssymb}\usepackage{xcolor}",
        "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "legend.fontsize": 7.5,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#52514e", "axes.linewidth": 0.6, "xtick.color": "#52514e", "ytick.color": "#52514e",
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.grid": True, "grid.color": COL["grid"],
        "grid.linewidth": 0.5, "axes.axisbelow": True, "lines.linewidth": 1.6, "lines.markersize": 4,
        "legend.frameon": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
    })
