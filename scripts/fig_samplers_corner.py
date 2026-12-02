"""Corner plot: the paper injection's posterior from five samplers on the same surrogate likelihood (and bilby).

    python scripts/fig_samplers_corner.py OUT.pdf \
        NSS=data/pe_paper2/seobnrv5hm_injection_seed5.npz bilby=data/pe/seobnrv5hm_posterior.npz \
        NUTS=results/pe_gpu/nuts_injection.npz flowMC=results/pe_gpu/jim_flowmc_injection.npz \
        jimNSS=results/pe_gpu/jim_nss_injection.npz

Colours: the reference palette's categorical slots 1-5 in fixed order (romjax NSS and bilby keep the blue and
orange of the paper's other corner plots); each sampler also has its own line style, so identity never
rests on colour alone. Contours at 50% and 90%; ranges pooled over all runs; grey lines at the injection.
"""
import json
import sys

import corner
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PARAMS = ["mtot", "q", "chi1", "chi2", "d_l", "cos_iota", "ra", "sin_dec"]
LABELS = {"mtot": r"$M$ [$M_\odot$]", "q": r"$q$", "chi1": r"$\chi_1$", "chi2": r"$\chi_2$",
          "d_l": r"$d_L$ [Mpc]", "cos_iota": r"$\cos\iota$", "ra": r"$\alpha$", "sin_dec": r"$\sin\delta$"}
STYLE = {  # name: (legend label, colour, line style, line width)
    "NSS": ("romjax + nested sampling", "#2a78d6", "-", 1.4),
    "bilby": ("bilby + SEOBNRv5HM (dynesty)", "#eb6834", "-", 1.4),
    "NUTS": ("romjax + NUTS (blackjax)", "#1baf7a", "--", 1.3),
    "flowMC": ("romjax + jim flowMC (MALA)", "#eda100", ":", 1.6),
    "jimNSS": ("romjax + jim nested sampling", "#e87ba4", "-.", 1.2),
}


def big_fonts(fig, tick=17, label=26):
    """Corner figures are ~2 in per panel and printed at the text width: scale the text with them."""
    for ax in fig.axes:
        ax.tick_params(labelsize=tick)
        ax.xaxis.label.set_size(label)
        ax.yaxis.label.set_size(label)


def load(path):
    d = np.load(path, allow_pickle=True)
    names = [str(x) for x in d["names"]]
    X = d["samples"]
    cols = []
    for p in PARAMS:
        if p in names:
            cols.append(X[:, names.index(p)].astype(float))
        elif p == "sin_dec" and "dec" in names:
            cols.append(np.sin(X[:, names.index("dec")].astype(float)))
        else:
            raise KeyError(f"{path}: no {p}")
    truth = json.loads(str(d["truth"])) if "truth" in d else {}
    return np.column_stack(cols), truth


def main(out, *specs):
    runs = {k: v for k, v in (s.split("=", 1) for s in specs)}
    data, truth = {}, {}
    for k, p in runs.items():
        data[k], t = load(p)
        truth = truth or t
    if "sin_dec" not in truth and "dec" in truth:
        truth["sin_dec"] = float(np.sin(truth["dec"]))
    allx = np.concatenate(list(data.values()))
    rngs = [tuple(np.percentile(allx[:, j], [0.3, 99.7])) for j in range(len(PARAMS))]
    plt.rcParams.update({"font.size": 9})
    fig = None
    for k in runs:
        lab, col, ls, lw = STYLE[k]
        X = data[k]
        fig = corner.corner(
            X, fig=fig, weights=np.full(len(X), 1.0 / len(X)), range=rngs, bins=40, smooth=1.0, smooth1d=1.0,
            plot_datapoints=False, plot_density=False, fill_contours=False, levels=(0.5, 0.9), color=col,
            contour_kwargs=dict(linestyles=ls, linewidths=lw), hist_kwargs=dict(color=col, lw=lw, ls=ls),
            labels=[LABELS[p] for p in PARAMS], label_kwargs=dict(fontsize=24), max_n_ticks=3, labelpad=0.12,
            truths=[truth.get(p) for p in PARAMS] if k == list(runs)[-1] else None, truth_color="#6b6b6b")
    handles = [plt.Line2D([], [], color=STYLE[k][1], ls=STYLE[k][2], lw=STYLE[k][3] + 0.4, label=STYLE[k][0])
               for k in runs]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.97, 0.97), frameon=False, fontsize=30,
               handlelength=2.4)
    for h in fig.legends[-1].get_lines():
        h.set_linewidth(4)
    big_fonts(fig, tick=16, label=24)
    fig.savefig(out, dpi=150 if out.endswith(".png") else None, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    main(*sys.argv[1:])
