"""All figures of the paper, from the cached results/*.json, written to ../figures/.

  fig1  fig_reject.pdf      rejection rate and lower confidence bound vs n     (exp1_reject.py)
  fig2  fig_harm.pdf        risk change of the users for F2 and F3              (exp2_harm.py)
  fig3  fig_certify.pdf     certified slack vs n for three classes              (exp3_certify.py)
  fig4  fig_rain.pdf        real probability-of-rain forecasts, full figure     (exp5_rain.py)
  fig5  fig_rain_intro.pdf  the same three updates, as the example of Section 1 (exp5_rain.py)

Usage: python plots.py [fig1 fig2 ...]   (all figures by default; a few seconds each, needs a LaTeX install)
"""
import json
import sys
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from common import COL, MARK, setup_mpl

setup_mpl()
FIG = "../figures/"
TW = 6.3  # text width (in)
SCN = {"S0": "S0  built on top", "S1": "S1  better, independent", "S2": "S2  forgetting", "S3": "S3  uninformative"}


def logx_n(ax):
    """Log-scaled sample-size axis."""
    ax.set_xscale("log")
    ax.set_xlabel(r"sample size $n$")


# ----------------------------------------------------------------------------- fig_reject.pdf (Sec. 6.2)
def fig1():
    """(a) rejection rate vs n, (b) lower confidence bound on the gap, for S0-S3 and both thresholds."""
    r = json.load(open("results/exp1_reject.json"))
    ns, alpha = np.array(r["ns"]), r["alpha"]
    fig, axs = plt.subplots(1, 2, figsize=(TW, 2.25), gridspec_kw=dict(wspace=0.45))
    for sc in ["S0", "S1", "S2", "S3"]:
        R = np.array([r["runs"][f"{sc}_{n}"] for n in ns])  # (n, reps, 3)
        d, tH, tB = R[..., 0], R[..., 1], R[..., 2]
        for ls, t, lab in (("-", tB, "B"), ("--", tH, "H")):
            axs[0].plot(ns, (d > t).mean(1), ls=ls, color=COL[sc], marker=MARK[sc], ms=3.2 if ls == "-" else 0,
                        mfc="white" if ls == "--" else COL[sc])
            axs[1].plot(ns, (d - t).mean(1), ls=ls, color=COL[sc], marker=MARK[sc], ms=3.2 if ls == "-" else 0)
        if sc != "S0":
            axs[1].axhline(r["gap"][sc], color=COL[sc], lw=0.8, ls=":")
    axs[0].axhline(alpha, color=COL["muted"], lw=0.8, ls=":")
    axs[0].text(ns[0], alpha + 0.03, r"$\alpha=0.05$", color=COL["muted"], fontsize=7)
    axs[0].set_ylabel("rejection rate")
    axs[0].set_ylim(-0.03, 1.03)
    axs[0].set_title("(a) Rejecting the update", loc="left")
    axs[1].axhline(0, color=COL["ink"], lw=0.6)
    axs[1].set_ylim(-0.03, 0.095)
    axs[1].set_ylabel(r"lower bound on $\mathbf{E}[d_S(F_2,\Gamma_{12})]$")
    axs[1].set_title("(b) Lower confidence bound on the gap", loc="left")
    axs[1].text(ns[-1], 0.086, "dotted: true gap", ha="right", fontsize=7, color=COL["muted"])
    for ax in axs:
        logx_n(ax)
    h = [Line2D([], [], color=COL[s], marker=MARK[s], ms=3.5, label=SCN[s]) for s in ["S0", "S1", "S2", "S3"]]
    h += [Line2D([], [], color=COL["muted"], ls="-", label="emp. Bernstein"), Line2D([], [], color=COL["muted"], ls="--", label="Hoeffding")]
    fig.legend(handles=h, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.15), handlelength=1.8, columnspacing=1.5)
    fig.savefig(FIG + "fig_reject.pdf")


# ----------------------------------------------------------------------------- fig_harm.pdf (Sec. 6.2)
ROWS = [("brier", "Brier score"), ("load", "Load forecaster"), ("peaker", "Peaker operator"), ("reserve", "Reserve sizer")]


def bars(ax, rows, f2, f3, f3lo, f3hi, g12=None, xlim=None):
    """Horizontal bars of the relative risk change of F2 and F3 (range over fits), with ticks at Gamma12."""
    y = np.arange(len(rows))[::-1]
    hgt = 0.34
    ax.barh(y + hgt / 2 + 0.02, f2, height=hgt, color=COL["F2"], label=r"$F_2$ (update)")
    ax.barh(y - hgt / 2 - 0.02, f3, height=hgt, color=COL["F3"], label=r"$F_3=\hat g(F_1,F_2)$")
    ax.errorbar(f3, y - hgt / 2 - 0.02, xerr=[f3 - f3lo, f3hi - f3], fmt="none", ecolor=COL["ink"], elinewidth=0.7, capsize=1.5)
    if g12 is not None:
        ax.scatter(g12, y - hgt / 2 - 0.02, marker="|", s=40, color=COL["ink"], lw=1.2, zorder=4, label=r"$\Gamma_{12}$ (exact)")
    ax.axvline(0, color=COL["ink"], lw=0.7)
    ax.set_yticks(y)
    ax.grid(axis="y", visible=False)
    if xlim:
        ax.set_xlim(*xlim)


def fig2():
    """One panel per scenario: change of the Brier score and of the three users' risk, for F2 and F3."""
    r = json.load(open("results/exp2_harm.json"))
    fig, axs = plt.subplots(2, 2, figsize=(0.82 * TW, 3.7), sharey=True, sharex=True, gridspec_kw=dict(wspace=0.08, hspace=0.5))
    axs = axs.ravel()
    for ax, sc in zip(axs, ["S0", "S1", "S2", "S3"]):
        d = r[sc]
        f2 = [d["brier"]["F2"]] + [d["users"][k]["F2"] for k, _ in ROWS[1:]]
        F3 = [np.array(d["brier"]["F3"])] + [np.array(d["users"][k]["F3"]) for k, _ in ROWS[1:]]
        g12 = [d["brier"]["G12"]] + [d["users"][k]["G12"] for k, _ in ROWS[1:]]
        bars(ax, ROWS, np.array(f2), np.array([v.mean() for v in F3]), np.array([v.min() for v in F3]),
             np.array([v.max() for v in F3]), g12=np.array(g12), xlim=(-75, 105))
        ax.set_yticklabels([lab for _, lab in ROWS])
        rb, rh = np.mean(d["rejB"]), np.mean(d["rejH"])
        ax.set_title(SCN[sc].replace("  ", " ") + "\n" + f"rejected: B {100 * rb:.0f}\\%, H {100 * rh:.0f}\\%", loc="left", fontsize=8.2)
        if sc in ("S2", "S3"):
            ax.set_xlabel(r"change vs $F_1$ (\%)")
        ax.axvspan(0, 105, color=COL["S2"], alpha=0.05, lw=0)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.55, 1.03))
    fig.savefig(FIG + "fig_harm.pdf")


# ----------------------------------------------------------------------------- fig_certify.pdf (Sec. 6.3)
def fig3():
    """Certified slack vs n for the threshold, linear and RKHS classes, Hoeffding and Bernstein."""
    r = json.load(open("results/exp3_certify.json"))
    fig, axs = plt.subplots(1, 3, figsize=(TW, 2.35), gridspec_kw=dict(wspace=0.3))
    titles = {"thr": r"(a) thresholds $\to$ peaker", "lin": r"(b) linear $\to$ load forecaster", "rkhs": "(c) Gaussian RKHS"}
    for ax, cls in zip(axs, ["thr", "lin", "rkhs"]):
        for sc in ["S0", "S1", "S2"]:
            rows = np.array(r[cls][sc])
            ns = np.unique(rows[:, 0])
            med = lambda j: np.array([np.median(rows[rows[:, 0] == n, j]) for n in ns])
            ax.plot(ns, med(5), color=COL[sc], marker=MARK[sc], ms=3)
            ax.plot(ns, med(4), color=COL[sc], ls="--")
            tr = r["truth"][sc][cls]
            if tr > 0:
                ax.axhline(tr, color=COL[sc], ls=":", lw=0.9)
        ax.set_yscale("log")
        if cls == "rkhs":
            from matplotlib.ticker import FixedLocator, NullLocator
            ax.yaxis.set_major_locator(FixedLocator([0.01, 0.02, 0.05, 0.1, 0.2]))
            ax.yaxis.set_minor_locator(NullLocator())
            ax.set_yticklabels(["0.01", "0.02", "0.05", "0.1", "0.2"])
        logx_n(ax)
        ax.set_title(titles[cls], loc="left", fontsize=8.5)
    axs[0].set_ylabel(r"certified slack $\hat\varepsilon$")
    h = [Line2D([], [], color=COL[s], marker=MARK[s], ms=3.5, label=SCN[s]) for s in ["S0", "S1", "S2"]]
    h += [Line2D([], [], color=COL["muted"], label="emp. Bernstein"), Line2D([], [], color=COL["muted"], ls="--", label="Hoeffding"),
          Line2D([], [], color=COL["muted"], ls=":", label=r"true $\mathrm{CE}_\mathcal{G}$")]
    fig.legend(handles=h, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.15), handlelength=1.8)
    fig.savefig(FIG + "fig_certify.pdf")


# ----------------------------------------------------------------------------- fig_rain.pdf, fig_rain_intro.pdf
RAIN = {"A": "switch to ICON", "B": "switch to ECMWF", "C": "stacked (on top)"}  # candidates of exp5_rain.py


def rain_panel(ax, r, c, cert=True, ylim=(-75, 110)):
    """Change of expense of every cost-loss user vs F1 (raw GFS), for the candidate c and its correction F3.
    With cert, also the certified bound on her harm.  Returns the number of rotations (out of three) in which
    the test rejects the candidate, with the Bernstein and with the Hoeffding threshold."""
    ts, d = np.array(r["ts"]), r["cand"][c]
    for nm in ("F2", "F3"):
        ax.fill_between(ts, d[nm]["lo"], d[nm]["hi"], color=COL[nm], alpha=0.2, lw=0)
        ax.plot(ts, d[nm]["mean"], color=COL[nm])
    if cert:
        ax.plot(ts, d["certB_rel"], color=COL["muted"], ls="--", lw=1.0)
    ax.axhline(0, color=COL["ink"], lw=0.6)
    ax.set_ylim(*ylim)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.5, 1])
    ax.set_xticklabels(["0", "0.5", "1"])
    ax.set_xlabel(r"cost/loss ratio $C/L$")
    ax.text(0.5, 0.03, f"Brier score of $F_2$: {d['brier']['F2']:.3f}\nBrier score of $F_3$: {d['brier']['F3']:.3f}",
            transform=ax.transAxes, ha="center", va="bottom", fontsize=6.3, color=COL["muted"], zorder=5,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    return sum(rot[c]["pool"]["rejB"] for rot in r["rot"]), sum(rot[c]["pool"]["rejH"] for rot in r["rot"])


def fig4():
    """Real rain forecasts (Sec. 6.4): reliability of the raw models and expense change of all cost-loss users."""
    r = json.load(open("results/rain.json"))  # written by exp5_rain.py
    fig = plt.figure(figsize=(6.6, 2.35))
    # (a) reliability diagram of the three raw forecasts
    ax = fig.add_axes([0.0, 0.05, 0.2, 0.7])
    mc = {"gfs": COL["F1"], "ecmwf": COL["S1"], "icon": COL["S3"]}
    ml = {"gfs": r"GFS ($F_1$)", "ecmwf": "ECMWF", "icon": "ICON"}
    ax.plot([0, 1], [0, 1], color=COL["ink"], lw=0.6)
    for m in ("gfs", "ecmwf", "icon"):
        ax.plot(r["rel"][m]["x"], r["rel"][m]["y"], color=mc[m], marker="o", ms=2.5, lw=1.2, label=ml[m])
    ax.set_xlabel("forecast probability")
    ax.set_ylabel("observed frequency")
    ax.set_title("(a) raw forecasts", loc="left", fontsize=8.2)
    ax.legend(fontsize=6.5, loc="upper left")
    ax.set_aspect("equal")
    # (b-d) change of expense of every cost-loss user vs F1, with the certified bound on her harm
    for k, (c, x0) in enumerate(zip("ABC", [0.3, 0.535, 0.77])):
        ax = fig.add_axes([x0, 0.0, 0.205, 0.8])
        rb, rh = rain_panel(ax, r, c)
        if k == 0:
            ax.set_ylabel(r"change in expense vs $F_1$ (\%)")
        else:
            ax.set_yticklabels([])
        ax.set_title(f"({'bcd'[k]}) {c}: {RAIN[c]}\nrejected: B {rb}/3, H {rh}/3", loc="left", fontsize=8.2)
    h = [Line2D([], [], color=COL["F2"], label=r"$F_2$ (update)"), Line2D([], [], color=COL["F3"], label=r"$F_3=\hat g(F_1,F_2)$"),
         Line2D([], [], color=COL["muted"], ls="--", label="certified bound on the harm (Bernstein)")]
    fig.legend(handles=h, loc="upper center", ncol=3, bbox_to_anchor=(0.62, 1.07))
    fig.savefig(FIG + "fig_rain.pdf", bbox_inches="tight")


def fig5():
    """Example of Section 1: panels (b-d) of fig_rain.pdf, without the reliability diagram and the certificates."""
    r = json.load(open("results/rain.json"))
    ylim = (-80, 70)
    fig, axs = plt.subplots(1, 3, figsize=(TW, 2.05), gridspec_kw=dict(wspace=0.08))
    for k, (ax, c) in enumerate(zip(axs, "ABC")):
        rb, _ = rain_panel(ax, r, c, cert=False, ylim=ylim)
        ax.axhspan(0, ylim[1], color=COL["S2"], alpha=0.05, lw=0)
        if k == 0:
            ax.set_ylabel(r"change in expense vs $F_1$ (\%)")
            ax.text(0.97, 0.96, "harmed", transform=ax.transAxes, ha="right", va="top", fontsize=7, color=COL["muted"])
        else:
            ax.set_yticklabels([])
        verdict = {3: "rejected", 0: "not rejected"}.get(rb, f"rejected in {rb}/3 folds")
        ax.set_title(f"({'abc'[k]}) {RAIN[c]}\ntest: {verdict}", loc="left", fontsize=8.2)
    h = [Line2D([], [], color=COL["F2"], label=r"$F_2$ (candidate update)"),
         Line2D([], [], color=COL["F3"], label=r"$F_3=\hat g(F_1,F_2)$ (forecast learned by the test)")]
    fig.legend(handles=h, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.13))
    fig.savefig(FIG + "fig_rain_intro.pdf")


if __name__ == "__main__":
    for f in (sys.argv[1:] or ["fig1", "fig2", "fig3", "fig4", "fig5"]):
        globals()[f]()
