"""Mismatch colour maps of the champion surrogates (data/maps/<MODEL>_champion.npz).

One figure per model: three panels (chi2 = -0.6, 0, +0.6), q on x, chi1 on y,
log10 h+ mismatch on ONE colour scale shared by every model, so the figures
compare across models. Systems the TEOBResumS attachment filter flags are
drawn in neutral grey (the model fails there, not the surrogate).

    python scripts/map_figure.py [MODEL ...]      # default: every map present
"""

from __future__ import annotations

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, LogNorm

MAPS = "data/maps"
OUT = os.environ.get("ROMJAX_FIG_OUT", "figures")
NQ, NCHI = 48, 48
VMIN, VMAX = 1e-10, 1e-2          # shared by every model
# single-hue sequential ramp (blue 100 -> 700): light = accurate, dark = poor
BLUE = ["#f4f8fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
CMAP = LinearSegmentedColormap.from_list("blue_seq", BLUE)
GREY = ListedColormap(["#9a9893"])
INK, MUTED = "#222222", "#6b6b6b"


def figure(model):
    d = np.load(os.path.join(MAPS, f"{model}_champion.npz"))
    th = d["theta"]
    chi2s = np.unique(th[:, 2])
    q = th[:NQ, 0]
    c1 = th[:NQ * NCHI:NQ, 1]
    mm = d["mm"].reshape(len(chi2s), NCHI, NQ)
    flag = d["flagged"].reshape(len(chi2s), NCHI, NQ)
    ok = d["done"] & ~d["flagged"]
    stats = (np.median(d["mm"][ok]), np.quantile(d["mm"][ok], 0.9), d["mm"][ok].max())

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 8.5,
                         "ytick.labelsize": 8.5, "axes.labelsize": 11})
    fig, axes = plt.subplots(1, len(chi2s), figsize=(3.4, 1.65), sharey=True,      # one column
                             gridspec_kw=dict(wspace=0.08))
    for k, ax in enumerate(axes):
        z = np.clip(mm[k], VMIN, VMAX)
        im = ax.pcolormesh(q, c1, np.ma.masked_where(flag[k], z), cmap=CMAP,
                           norm=LogNorm(VMIN, VMAX), shading="nearest", rasterized=True)
        if flag[k].any():
            ax.pcolormesh(q, c1, np.ma.masked_where(~flag[k], np.ones_like(z)), cmap=GREY,
                          shading="nearest", rasterized=True)
        ax.set_title(rf"$\chi_2 = {chi2s[k]:+.1f}$", color=INK, fontsize=9, pad=3)
        ax.set_xlabel(r"$q$", labelpad=1)
        ax.set_xticks([2, 4, 6, 8])
        ax.tick_params(length=2)
    axes[0].set_ylabel(r"$\chi_1$")
    cb = fig.colorbar(im, ax=axes, fraction=0.05, pad=0.025, extend="max", aspect=12)
    cb.set_label(r"$h_+$ mismatch", color=INK, fontsize=10)
    cb.set_ticks([1e-10, 1e-8, 1e-6, 1e-4, 1e-2])
    cb.ax.tick_params(labelsize=8.5)
    cb.outline.set_edgecolor(MUTED)
    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig_map_{model}.{ext}"), bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"{model}: median {stats[0]:.2e}, 90% {stats[1]:.2e}, max {stats[2]:.2e} -> {OUT}/fig_map_{model}.pdf")


def main():
    models = sys.argv[1:] or sorted(f.split("_champion")[0] for f in os.listdir(MAPS) if f.endswith("_champion.npz"))
    for m in models:
        d = np.load(os.path.join(MAPS, f"{m}_champion.npz"))
        if not d["done"].all():
            print(f"{m}: map not finished ({int(d['done'].sum())}/{len(d['done'])}), skipped")
            continue
        figure(m)


if __name__ == "__main__":
    main()
