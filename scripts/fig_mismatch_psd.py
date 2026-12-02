"""Figure: noise-weighted mismatch of the SEOBNRv5HM surrogate vs total mass (results/mismatch_psd_SEOBNRv5HM.json).

    python scripts/fig_mismatch_psd.py results/mismatch_psd_SEOBNRv5HM.json figures/fig_mismatch_psd.pdf
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# reference categorical slots 1-3 (validated palette), plus line style and marker per series
STYLE = {0.0: ("#2a78d6", "-", "o", r"$\iota=0$"), 1.0472: ("#eb6834", "-", "s", r"$\iota=\pi/3$"),
         1.5708: ("#1baf7a", "-", "^", r"$\iota=\pi/2$")}


def main(src, out):
    d = json.load(open(src))
    S = d["systems"]
    masses = [float(m) for m in d["settings"]["masses"]]
    incl = [float(i) for i in d["settings"]["inclinations"]]
    x22 = np.array([s["x22_start"] for s in S])
    m_all = x22.max() / (d["settings"]["f_low"] * 4.925490947641267e-06)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.4, 5.2), layout='constrained')   # one column
    for ax in (a1, a2):
        ax.axvspan(min(masses), m_all, color="0.92", lw=0)
        ax.set_xscale("log")
        ax.set_xlabel(r"total mass $M$ [$M_\odot$]")
        ax.grid(True, which="major", color="0.88", lw=0.6)
        tk = [20, 40, 60, 100, 200, 300]; ax.set_xticks(tk); ax.set_xticklabels([str(m) for m in tk]); ax.minorticks_off()
    for iota in incl:
        key = min(STYLE, key=lambda k: abs(k - iota))
        c, ls, mk, lab = STYLE[key]
        mm = np.array([[s["mm"][f"{M:g}|{iota:.4f}"]["mismatch"] for s in S] for M in masses])
        rho = np.array([[s["mm"][f"{M:g}|{iota:.4f}"]["rho_star"] for s in S] for M in masses])
        a1.plot(masses, np.median(mm, 1), ls, color=c, marker=mk, ms=4, lw=1.6, label=lab)
        a1.plot(masses, np.quantile(mm, 0.9, axis=1), "--", color=c, marker=mk, ms=3, lw=1.2, mfc="white",
                label="_")
        a2.plot(masses, np.quantile(rho, 0.1, axis=1), ls, color=c, marker=mk, ms=4, lw=1.6, label="_")
        a2.plot(masses, rho.min(1), ":", color=c, marker=mk, ms=3, lw=1.2, mfc="white", label="_")
    a1.set_yscale("log"); a1.set_ylabel("$h_+$ mismatch, O4 noise\n(solid: median; dashed: 90%)")
    a2.set_yscale("log"); a2.set_ylabel("indistinguishable below SNR\n(solid: 90% of systems; dotted: all)")
    h, l = a1.get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncol=3, frameon=False, fontsize=8)
    fig.savefig(out)
    print("wrote", out)


if __name__ == "__main__":
    main(*sys.argv[1:])
