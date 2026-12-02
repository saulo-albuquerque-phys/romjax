"""PP plot from the pp_test.py outputs: credible level of the truth against its expected fraction.

For calibrated posteriors the credible levels are U(0,1): each parameter's empirical CDF follows
the diagonal within the binomial band. Per parameter, the KS p-value against U(0,1); combined,
Fisher's method (an indicator only: the parameters share injections, so not independent).

    python scripts/pp_plot.py pp_dir/ [--out figures/fig_pp]
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

LABELS = {"mtot": r"$M$", "q": r"$q$", "chi1": r"$\chi_1$", "chi2": r"$\chi_2$", "d_l": r"$d_L$",
          "cos_iota": r"$\cos\iota$", "psi": r"$\psi$", "ra": r"$\alpha$", "sin_dec": r"$\sin\delta$",
          "t_c": r"$t_c$", "phi_c": r"$\phi_c$"}
# ten or eleven series (phi_c when it is sampled): one hue family would not separate them; a qualitative cycle, identity also in the legend
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#a35bd6", "#d4a017", "#e0457b", "#3fb6c8", "#7a6a55",
          "#5c7cfa", "#9a9893", "#0b3d2e"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pp_dir")
    ap.add_argument("--out", default="figures/fig_pp")
    a = ap.parse_args()
    recs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(a.pp_dir, "pp_*.json")))]
    n = len(recs)
    names = list(recs[0]["credible_level"])
    cl = np.array([[r["credible_level"][k] for k in names] for r in recs])
    snr = np.array([r["snr"] for r in recs])
    x = np.linspace(0, 1, 201)
    fig, ax = plt.subplots(figsize=(3.6, 3.6))
    for q in (0.68, 0.95, 0.997):          # binomial bands around the diagonal for n injections
        lo, hi = stats.binom.interval(q, n, x)
        ax.fill_between(x, lo / n, hi / n, color="#22222210", lw=0)
    pvals = {}
    for j, k in enumerate(names):
        pvals[k] = float(stats.kstest(cl[:, j], "uniform").pvalue)
        ax.plot(x, [np.mean(cl[:, j] <= v) for v in x], color=COLORS[j], lw=1.1,
                label=f"{LABELS[k]} ({pvals[k]:.2f})")
    combined = float(stats.combine_pvalues(list(pvals.values()), method="fisher")[1])
    ax.plot([0, 1], [0, 1], color="#6b6b6b", lw=0.8, ls="--")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel("credible interval", fontsize=8); ax.set_ylabel("fraction of injections in it", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=6, frameon=False, loc="upper left", title=f"N = {n}, combined p = {combined:.2f}",
              title_fontsize=6.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(f"{a.out}.{ext}", bbox_inches="tight", dpi=200)
    summary = dict(n=n, ks_pvalues=pvals, fisher_combined=combined, snr_median=float(np.median(snr)),
                   snr_range=[float(snr.min()), float(snr.max())],
                   wall_min_median=float(np.median([r["wall_s"] for r in recs]) / 60))
    json.dump(summary, open(f"{a.out}.json", "w"), indent=1)
    print(f"N = {n}  SNR median {summary['snr_median']:.1f} [{snr.min():.1f}, {snr.max():.1f}]")
    print("KS p: " + "  ".join(f"{k} {p:.3f}" for k, p in pvals.items()) + f"  | Fisher {combined:.2f}")
    print("wrote", a.out + ".pdf")


if __name__ == "__main__":
    main()
