"""How the greedy reduced basis represents a waveform: the paper's explanatory figure.

For two targets of the SEOBNRv5HM champion -- the (2,2) amplitude A22 and the (2,2) phase residual
P22 (phase minus its leading-order trend) -- and one fresh system (the typical one of fig_modes):

  left    the first basis vectors, in the order the greedy algorithm picked them (each a training
          waveform, Gram-Schmidt orthonormalised against the earlier ones);
  middle  the target and its projection onto the first n vectors, sum_{k<=n} c_k e_k with
          c_k = <T, e_k>, converging as n grows;
  right   (the residual |T - P_n T| along the waveform was a fourth panel, dropped for paper_3)
          the relative error ||T - P_n T|| / ||T|| against n, down to the full basis, with the
          greedy tolerance (the worst training residual the basis guarantees).

The surrogate's regression predicts exactly these c_k as functions of (q, chi1, chi2).

    PYTHONPATH=src python scripts/fig_greedy.py
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from romjax import sources as S
from romjax.coords import symmetric_mass_ratio
from romjax.grid import DEFAULT_GRID
from romjax.surrogate import Surrogate

_spec = importlib.util.spec_from_file_location("gen", os.path.join(os.path.dirname(__file__), "generate_dataset.py"))
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)

INK, MUTED, GRID_C = "#222222", "#6b6b6b", "#e4e3df"
# ordinal: n = 1, 2, 4, 8 -> one hue, light to dark
STEPS = [(1, "#9ec5f4"), (2, "#5a9be8"), (4, "#2a78d6"), (8, "#104281")]
# basis vectors are identities, not an order of magnitude: categorical slots 1-4 in fixed order
VEC = ["#2a78d6", "#eb6834", "#1baf7a", "#a35bd6"]
LABEL = {"A22": r"$A_{22}$ (scaled)", "P22": r"$\Phi_{22}-\Phi_{22}^{\rm 0PN}$ [rad]",
         "Re_21": r"${\rm Re}\,c_{21}$"}


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, length=2)
    ax.grid(True, color=GRID_C, lw=0.5)
    ax.set_axisbelow(True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="SEOBNRv5HM")
    ap.add_argument("--surrogate", default="models/SEOBNRv5HM/model_0_default_ladder_24k/surrogate.npz")
    ap.add_argument("--system", default="figures/fig_modes_SEOBNRv5HM.json", help="the system of fig_modes")
    ap.add_argument("--out", default="figures/fig_greedy")
    a = ap.parse_args()
    sur = Surrogate.load(a.surrogate)
    modes = [tuple(int(v) for v in m) for m in sur.modes]
    th = np.array(json.load(open(a.system))["theta"])
    h = gen.modes_on_grid(a.model, th, modes, S.BEST_SETTINGS[a.model])[0]
    T = sur.representation.targets(h, modes, DEFAULT_GRID, symmetric_mass_ratio(th[0]))
    t = np.asarray(DEFAULT_GRID.t)
    tol = float(sur.config.get("reducer", {}).get("tol", 1e-12))

    plt.rcParams.update({"font.size": 9.5})
    fig, axes = plt.subplots(3, 3, figsize=(7.4, 6.2),
                             gridspec_kw=dict(width_ratios=[1.0, 1.0, 0.8], wspace=0.5, hspace=0.45))
    # where the vectors differ (a) and where the partial sums do (b), per target
    WIN_A = {"A22": (-150, 80), "P22": (-150, 80), "Re_21": (-150, 80)}
    WIN_B = {"A22": (-60, 40), "P22": (-25, 60), "Re_21": (-60, 40)}
    for row, name in enumerate(("A22", "P22", "Re_21")):
        E = np.asarray(sur.bases[name], float)               # (n, Nt), orthonormal, greedy order
        y = np.asarray(T[name], float)
        c = E @ y
        ax0, ax1, ax3 = axes[row]

        # (a) the first four basis vectors near merger, one colour each (categorical slots, fixed order)
        za = (t > WIN_A[name][0]) & (t < WIN_A[name][1])
        for k in range(4):
            ax0.plot(t[za], E[k][za], color=VEC[k], lw=0.9, label=rf"$e_{{{k + 1}}}$")
        ax0.set_ylabel(LABEL[name], color=INK)

        # (b) target and partial sums, close to the peak where they differ
        zb = (t > WIN_B[name][0]) & (t < WIN_B[name][1])
        for n, col in STEPS:
            ax1.plot(t[zb], (c[:n] @ E[:n])[zb], color=col, lw=1.2, label=f"$n={n}$")
        # drawn last and dashed: it coincides with the larger partial sums
        ax1.plot(t[zb], y[zb], color=INK, lw=1.4, ls=(0, (3, 2)), label="target", zorder=5)

        # (d) error against n
        ns = np.arange(1, len(E) + 1)
        err = [np.linalg.norm(y - c[:n] @ E[:n]) / np.linalg.norm(y) for n in ns]
        ax3.semilogy(ns, err, color="#2a78d6", lw=1.1, marker="o", ms=2)
        ax3.axhline(np.sqrt(tol), color=MUTED, lw=0.8, ls="--")
        ax3.text(1, np.sqrt(tol) * 0.6, "greedy tolerance", fontsize=8.5, color=INK, ha="left", va="top")
        ax3.set_xlabel("basis size $n$", color=INK)
        ax3.set_ylabel(r"$\|T-P_nT\|/\|T\|$", color=INK)
        for ax in (ax0, ax1, ax3):
            style(ax)
        for ax in (ax0, ax1):
            ax.set_xlabel(r"$t/M$", color=INK)
    axes[0, 0].legend(fontsize=8, frameon=False, loc="upper left", ncol=2, handlelength=1.2)
    axes[0, 1].legend(fontsize=8, frameon=False, loc="lower center", handlelength=1.6)
    for ext in ("pdf", "png"):
        fig.savefig(f"{a.out}.{ext}", bbox_inches="tight", dpi=200)
    print("wrote", a.out + ".pdf")


if __name__ == "__main__":
    main()
