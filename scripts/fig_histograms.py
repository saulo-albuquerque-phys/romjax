"""Regressor comparison per waveform model, from the ladder report.json files.

(a) fig_histograms: h+ mismatch of TPS, GPR and the tuned MLP trained on 24k rows,
    on the same test set (rows 24000+, all systems), one panel per model;
(b) fig_accuracy_cost: median h+ mismatch against GPU cost per waveform (all modes,
    batch 512, models/timing/timing_A100.json), one point per build (6k/12k/24k).

    python scripts/fig_histograms.py
"""

from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# NRHybSur3dq8, the control case, is not part of the regressor comparison
MODELS = ["SEOBNRv5HM", "IMRPhenomTHM", "TEOBResumS"]
OUT = os.environ.get("ROMJAX_FIG_OUT", "figures")
ONLY = os.environ.get("ROMJAX_FIG_ONLY", "").split(",") if os.environ.get("ROMJAX_FIG_ONLY") else None
# regressor = hue (categorical slots 1-3, as in fig_seob_timing)
REG = {"model_0_default": ("TPS", "#2a78d6"), "model_5_gpr": ("GPR", "#eb6834"),
       "model_9_mlp_tuned": ("MLP", "#1baf7a")}
MARK = {"6k": "o", "12k": "s", "24k": "D"}
INK, MUTED, GRID = "#222222", "#6b6b6b", "#e4e3df"
BATCH = "512"


def _axes_style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, length=2)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def per_system(model, build):
    path = f"models/{model}/{build}/report.json"
    if not os.path.exists(path):
        return None
    return np.asarray(json.load(open(path))["per_system"]["h+ all modes"])


def histograms():
    fig, axes = plt.subplots(1, 3, figsize=(6.0, 2.2), sharey=True, gridspec_kw=dict(wspace=0.08))
    bins = np.linspace(-11, -1, 61)
    for ax, model in zip(axes, MODELS):
        for b, (name, c) in REG.items():
            mm = per_system(model, f"{b}_ladder_24k")
            if mm is None:
                continue
            x = np.log10(mm)
            ax.hist(x, bins=bins, histtype="step", lw=1.4, color=c, label=name)
            ax.axvline(np.median(x), color=c, lw=0.8, ls=":")
        _axes_style(ax)
        ax.set_title(model, color=INK, fontsize=8)
        ax.set_xlim(-11, -1)
        ax.set_xlabel(r"$\log_{10}$ $h_+$ mismatch", color=INK)
    axes[0].set_ylabel("number of systems", color=INK)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=7, labelcolor=INK, ncol=3,
               loc="lower center", bbox_to_anchor=(0.5, 0.98))
    return fig


def accuracy_cost():
    t = json.load(open("models/timing/timing_A100.json"))["results"]
    fig, axes = plt.subplots(1, 3, figsize=(6.0, 2.3), gridspec_kw=dict(wspace=0.35))
    for ax, model in zip(axes, MODELS):
        for b, (name, c) in REG.items():
            xs, ys = [], []
            for n in MARK:
                mm = per_system(model, f"{b}_ladder_{n}")
                r = t.get(f"{model}:{b}_ladder_{n}", {}).get("us_per_system", {}).get(BATCH)
                if b == "model_9_mlp_tuned" and r is None:       # the network's cost does not depend on N
                    r = t.get(f"{model}:{b}_ladder_24k", {}).get("us_per_system", {}).get(BATCH)
                if mm is None or r is None:
                    continue
                xs.append(r["modes"]); ys.append(np.median(mm))
                ax.scatter(r["modes"], np.median(mm), color=c, marker=MARK[n], s=18, zorder=3,
                           edgecolor="white", linewidth=0.5)
            if len(xs) > 1:
                ax.plot(xs, ys, color=c, lw=0.8, zorder=2)
        _axes_style(ax)
        ax.set_yscale("log")
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        # one log cost axis for all panels: the regressors differ by ~10% in cost, by up to 1e3 in accuracy
        ax.set_xscale("log")
        ax.set_xlim(8, 30)
        ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([10, 20, 30]))
        ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_title(model, color=INK, fontsize=8)
        ax.set_xlabel(rf"$\mu$s per waveform (batch {BATCH})", color=INK, fontsize=7)
    axes[0].set_ylabel(r"median $h_+$ mismatch", color=INK)
    h = [plt.Line2D([], [], color=c, marker="o", ls="-", lw=0.8, ms=4, label=name) for name, c in REG.values()]
    h += [plt.Line2D([], [], color=MUTED, marker=m, ls="", ms=4, label=n) for n, m in MARK.items()]
    fig.legend(handles=h, frameon=False, fontsize=7, labelcolor=INK, ncol=6, loc="lower center",
               bbox_to_anchor=(0.5, 0.98))
    return fig


def main():
    plt.rcParams.update({"font.size": 8})
    os.makedirs(OUT, exist_ok=True)
    for name, fn in [("fig_histograms", histograms), ("fig_accuracy_cost", accuracy_cost)]:
        if ONLY and name not in ONLY:
            continue
        fig = fn()
        for ext in ("pdf", "png"):
            fig.savefig(os.path.join(OUT, f"{name}.{ext}"), bbox_inches="tight", dpi=200)
        plt.close(fig)
        print("wrote", os.path.join(OUT, name + ".pdf"))


if __name__ == "__main__":
    main()
