"""One system, every mode: the source model against its surrogate (the paper's mode overlay).

Draws --n fresh systems from the training box (never seen by the build), generates each with the
source model at the dataset's settings, and plots the one whose h+ mismatch is closest to the
champion's test-set median -- a typical system, not a chosen one. Per panel: Re h_lm of the model
(black), the surrogate (dashed), and the residual amplified to ~1/10 of the signal (blue), with
that mode's own mismatch (overall phase maximised; the time-domain target the surrogate fits).

    PYTHONPATH=src python scripts/fig_modes.py SEOBNRv5HM models/SEOBNRv5HM/model_0_default_ladder_24k/surrogate.npz
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os

import jax
jax.config.update("jax_enable_x64", True)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from romjax import sources as S
from romjax.grid import DEFAULT_GRID
from romjax.surrogate import Surrogate
from romjax.validate import held_out_mismatch

_spec = importlib.util.spec_from_file_location("gen", os.path.join(os.path.dirname(__file__), "generate_dataset.py"))
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)

TRUTH, SUR, RES, INK, MUTED = "#222222", "#eb6834", "#2a78d6", "#222222", "#6b6b6b"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("surrogate")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=None)
    ap.add_argument("--theta", default=None, help="JSON written by an earlier run: plot its system, no new draws")
    ap.add_argument("--residual", action="store_true", help="also draw the amplified residual")
    ap.add_argument("--xlim", type=float, nargs=2, default=(-200.0, 65.0))
    ap.add_argument("--width", type=float, default=3.4, help="inches; 3.4 = one column")
    a = ap.parse_args()
    sur = Surrogate.load(a.surrogate)
    modes = [tuple(int(v) for v in m) for m in sur.modes]
    settings = S.BEST_SETTINGS[a.model]
    rep = json.load(open(os.path.join(os.path.dirname(a.surrogate), "report.json")))
    per = np.asarray(rep["per_system"]["h+ all modes"])
    target = float(np.median(per[len(per) // 2:]))           # half B, as the champions table
    rng = np.random.default_rng(a.seed)
    th = np.column_stack([rng.uniform(1.0, 8.0, a.n), rng.uniform(-0.8, 0.8, a.n), rng.uniform(-0.8, 0.8, a.n)])
    if a.theta:
        th = np.asarray([json.load(open(a.theta))["theta"]])
        a.n = 1
    hs = [gen.modes_on_grid(a.model, t, modes, settings)[0] for t in th]
    mm = np.asarray(held_out_mismatch(sur, hs, th, modes, DEFAULT_GRID, log=None)["per_system"]["h+ all modes"])
    i = int(np.argmin(np.abs(np.log(mm) - np.log(target))))
    print(f"{a.n} fresh systems, h+ mismatch median {np.median(mm):.1e}; plotting #{i}: "
          f"q={th[i, 0]:.2f} chi=({th[i, 1]:+.2f},{th[i, 2]:+.2f}), h+ {mm[i]:.1e} (test median {target:.1e})")

    t = np.asarray(DEFAULT_GRID.t); W = DEFAULT_GRID.taper
    pred = sur.modes_td(float(th[i, 0]), float(th[i, 1]), float(th[i, 2]))
    plt.rcParams.update({"font.size": 9})
    fig, axes = plt.subplots(len(modes), 1, figsize=(a.width, 0.78 * len(modes)), sharex=True,
                             gridspec_kw=dict(hspace=0.15))
    for ax, lm in zip(axes, modes):
        x = np.asarray(hs[i][modes.index(lm)], complex) * W
        y = np.asarray(pred[lm])
        d = x - y
        m = 1.0 - abs(np.vdot(x, y)) / np.sqrt(np.real(np.vdot(x, x) * np.vdot(y, y)))
        g = 10.0 ** np.floor(np.log10(0.1 * np.abs(x).max() / np.abs(d).max()))
        ax.plot(t, x.real, color=TRUTH, lw=0.9, label=a.model)
        ax.plot(t, y.real, color=SUR, lw=0.9, ls=(0, (3, 2)), label="surrogate")
        if a.residual:
            ax.plot(t, g * d.real, color=RES, lw=0.7, label="residual (amplified)")
        ax.set_xlim(*a.xlim)
        ax.set_ylabel(rf"Re $h_{{{lm[0]}{lm[1]}}}$", color=INK, fontsize=10)
        ax.text(0.02, 0.93, f"mismatch {m:.1e}" + (f"   residual $\\times${g:,.0f}" if a.residual else ""),
                transform=ax.transAxes, fontsize=8, va="top", color=INK)
        ax.yaxis.set_major_locator(plt.MaxNLocator(3))
        ax.tick_params(labelsize=8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=MUTED, length=2)
    axes[0].legend(fontsize=8.5, ncol=3, loc="lower right", frameon=False, bbox_to_anchor=(1.0, 0.98))
    axes[-1].set_xlabel(r"$t/M$", color=INK, fontsize=10)
    out = a.out or f"figures/fig_modes_{a.model}"
    for ext in ("pdf", "png"):
        fig.savefig(f"{out}.{ext}", bbox_inches="tight", dpi=200)
    if not a.theta:
        json.dump(dict(theta=th[i].tolist(), hplus_mismatch=float(mm[i]), test_median=target, n=a.n, seed=a.seed),
                  open(f"{out}.json", "w"), indent=1)
    print("wrote", out + ".pdf")


if __name__ == "__main__":
    main()
