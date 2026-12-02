"""SEOBNRv5HM flagship figures: the TPS dataset ladder.

(a) histogram of the held-out h+ mismatch of TPS at 6k / 12k / 24k training
    waveforms, all 1000 test systems (rows 24000+), from the ladder report.json;
(b) throughput (waveforms per second) against batch size on the GPU, from
    models/timing/timing_*.json (notebooks/colab_timing.ipynb), with the
    source model's own rate as a horizontal reference when it is recorded.

    python scripts/fig_seob_ladder.py
"""

from __future__ import annotations

import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MODEL = "SEOBNRv5HM"
OUT = os.environ.get("ROMJAX_FIG_OUT", "figures")
ONLY = os.environ.get("ROMJAX_FIG_ONLY", "").split(",") if os.environ.get("ROMJAX_FIG_ONLY") else None
SIZES = ["6k", "12k", "24k"]
# ordinal: one hue, light -> dark with N (blue 250 / 450 / 650); line style as a second cue
STYLE = {"6k": ("#86b6ef", ":"), "12k": ("#2a78d6", "--"), "24k": ("#104281", "-")}
INK, MUTED, GRID = "#222222", "#6b6b6b", "#e4e3df"


def _axes_style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, length=2)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def histogram():
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(3.4, 4.6), gridspec_kw=dict(hspace=0.38))
    bins = np.linspace(-10, -3, 57)
    for n in SIZES:
        r = json.load(open(f"models/{MODEL}/model_0_default_ladder_{n}/report.json"))
        mm = np.log10(np.asarray(r["per_system"]["h+ all modes"]))
        c, ls = STYLE[n]
        lab = f"{r['n_train'] // 1000}k: median {10 ** np.median(mm):.1e}, max {10 ** mm.max():.1e}"
        ax.hist(mm, bins=bins, histtype="step", lw=1.6, color=c, ls=ls, label=lab)
        x = np.sort(mm)
        bx.step(x, 1.0 - np.arange(len(x)) / len(x), where="post", color=c, ls=ls, lw=1.6)
    for a in (ax, bx):
        _axes_style(a)
        a.set_xlabel(r"$\log_{10}$ $h_+$ mismatch", color=INK, fontsize=10)
        a.tick_params(labelsize=8.5)
        a.set_xlim(-10, -3)
    ax.set_ylabel("number of systems", color=INK, fontsize=10)
    bx.set_yscale("log")
    bx.set_ylim(8e-4, 1.2)
    bx.set_ylabel("fraction of systems above", color=INK, fontsize=10)
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, fontsize=8, labelcolor=INK, ncol=1,
               loc="lower center", bbox_to_anchor=(0.5, 0.91))
    return fig


def timing():
    files = sorted(glob.glob("models/timing/timing_*.json"))
    if not files:
        print("no models/timing/timing_*.json yet: run notebooks/colab_timing.ipynb")
        return None
    t = json.load(open(files[-1]))
    # regressor = hue (categorical slots 1-3: TPS blue, GPR orange, MLP aqua); N = depth/line style
    curves = [(f"model_0_default_ladder_{n}", f"TPS {n}", STYLE[n][0], STYLE[n][1]) for n in SIZES]
    # GPR at 6k/12k coincides with TPS at the same N (a kernel sum of the same size): 24k only
    curves += [("model_5_gpr_ladder_24k", "GPR 24k", "#eb6834", "-")]
    curves += [("model_9_mlp_tuned_ladder_24k", "MLP (cost independent of N)", "#1baf7a", "-")]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=False, gridspec_kw=dict(wspace=0.3))
    for ax, what, lab in zip(axes, ("modes", "grad"), ("all modes", "gradient")):
        for key, name, c, ls in curves:
            r = t["results"].get(f"{MODEL}:{key}")
            if r is None:
                continue
            per = r["us_per_system"]
            b = np.array(sorted(int(k) for k in per))
            ax.loglog(b, [1e6 / per[str(k)][what] for k in b], color=c, ls=ls, lw=1.4, marker="o", ms=2.5,
                      label=name)
        # the source model's own call on one CPU core, without our alignment/interpolation
        # (the conservative reference: scripts/time_sources.py)
        src = None
        if os.path.exists("models/timing/source_rate.json"):
            src = 1.0 / json.load(open("models/timing/source_rate.json"))["models"][MODEL]["model_call_median_s"]
        if src and what == "modes":
            ax.axhline(src, color=MUTED, lw=1.0)
            ax.text(1.1, src * 1.4, "pySEOBNR, 1 CPU core", color=MUTED, fontsize=6.5)
        _axes_style(ax)
        ax.set_xlabel("batch size", color=INK)
        ax.set_ylabel(f"waveforms per second ({lab})", color=INK)
    axes[0].legend(frameon=False, fontsize=6, labelcolor=INK, loc="lower right", bbox_to_anchor=(1.0, 0.1))
    return fig


def main():
    plt.rcParams.update({"font.size": 8})
    os.makedirs(OUT, exist_ok=True)
    for name, fn in [("fig_seob_ladder_hist", histogram), ("fig_seob_timing", timing)]:
        if ONLY and name not in ONLY:
            continue
        fig = fn()
        if fig is None:
            continue
        for ext in ("pdf", "png"):
            fig.savefig(os.path.join(OUT, f"{name}.{ext}"), bbox_inches="tight", dpi=200)
        plt.close(fig)
        print("wrote", os.path.join(OUT, name + ".pdf"))


if __name__ == "__main__":
    main()
