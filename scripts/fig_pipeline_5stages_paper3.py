"""The paper's pipeline infographic, with the building pipeline condensed into the five stages of the text.

(a) building a surrogate: the source model, then one row of the five stages of the text, defaults in bold;
(b) evaluating it in JAX: the same panels as the earlier pipeline figure.

Writes new files next to the original figure, which it never touches:
    fig_pipeline_5stages.{pdf,png}        both panels
    fig_build_5stages.{pdf,png}           panel (a) alone

    PYTHONPATH=src python scripts/fig_pipeline_5stages_paper3.py
"""

from __future__ import annotations

import json

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from romjax.surrogate import Surrogate

INK, MUTED, RULE = "#222222", "#6b6b6b", "#c9c8c4"
FILL_A, EDGE_A = "#eaf2fc", "#2a78d6"      # offline stages
FILL_B, EDGE_B = "#e8f7f0", "#1baf7a"      # online (JAX) stages
VEC = ["#2a78d6", "#eb6834", "#1baf7a", "#a35bd6"]
W_IN, H_OLD, H_A, H_B = 7.2, 7.4, 2.5, 3.48   # inches: width, original height, height of (a), height of (b)
H = H_A + H_B
S = H_OLD / H                              # the original's vertical fractions -> this figure's

SOURCE = ["$\\theta\\mapsto h_{\\ell m}(t)$", "a black box", None, "pySEOBNR", "IMRPhenomTHM", "TEOBResumS", "gwsurrogate"]
STAGES = [
    ("Building a\ntraining dataset", [
        "$\\theta=(q,\\chi_1,\\chi_2)$",
        "drawn over the box,",
        "denser near $q=1$",
        None,
        "source model run at",
        "every system;",
        "quality filter"]),
    ("Choosing waveform\nrepresentation", [
        "$t/M\\in[-5000,130)$",
        "peak at $t=0$, phase",
        "fixed mod $4\\pi$",
        None,
        "slow targets $T$:",
        "$A_{22},\\ \\ \\Phi_{22}-\\Phi^{\\rm 0PN}$",
        "${\\rm Re}\\,c_{\\ell m},\\ \\ {\\rm Im}\\,c_{\\ell m}$",
        "$c_{\\ell m}=h_{\\ell m}\\,e^{-im\\Phi_{22}/2}$"]),
    ("Base reduction\nper target signal", [
        "one per target,",
        "to tolerance $10^{-12}$:",
        "$\\mathbf{greedy}$ or PCA",
        None,
        "projection",
        "$c_k=\\langle T,e_k\\rangle$",
        "$\\approx$600 coefficients",
        "for seven modes"]),
    ("Regression\n\u201ctraining\u201d", [
        "coefficients against",
        "fit coordinates",
        "$(\\ln q,\\,\\hat\\chi,\\,\\chi_a)\\mapsto c_k$",
        None,
        "$\\mathbf{thin}$-$\\mathbf{plate\\ spline}$,",
        "Gaussian process",
        "or neural network"]),
    ("Mode\nreconstruction", [
        "$T\\simeq\\sum_k\\,c_k\\,e_k$",
        None,
        "$\\Phi^{\\rm 0PN}$ added back",
        "$h_{22}=A_{22}\\,e^{i\\Phi_{22}}$",
        "$h_{\\ell m}=c_{\\ell m}\\,e^{im\\Phi_{22}/2}$",
        None,
        "validated on",
        "held-out systems"]),
]


def box(ax, x, y, w, h, fill, edge, title=None, body=None, num=None, body_y=0.075):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.012", mutation_aspect=W_IN / H,
                                fc=fill, ec=edge, lw=1.0, transform=ax.transAxes))
    if num is not None:
        ax.text(x + 0.012, y + h - 0.016 * S, num, ha="left", va="top", fontsize=7, color=edge, weight="bold",
                transform=ax.transAxes)
    if title:
        ax.text(x + w / 2, y + h - 0.016 * S, title, ha="center", va="top", fontsize=8.2, weight="bold",
                color=INK, transform=ax.transAxes)
    if body:
        ax.text(x + w / 2, y + h - body_y * S, body, ha="center", va="top", fontsize=7.0, color=INK,
                linespacing=1.4, transform=ax.transAxes)


def arrow(ax, p0, p1):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=10, color=MUTED, lw=1.1,
                                 transform=ax.transAxes))


def inset(fig, x, y, w, h, draw, title):
    """A small plot at figure-fraction coordinates."""
    t = fig.add_axes([x, y, w, h])
    draw(t)
    t.set_xticks([]); t.set_yticks([])
    for s in t.spines.values():
        s.set_color(RULE); s.set_linewidth(0.6)
    if title:
        t.set_title(title, fontsize=6.6, pad=2, color=MUTED)
    return t


def panel_a(ax, H, n):
    """The five stages in one row at the top of a figure of height H inches."""
    f = lambda inch: 1 - inch / H                  # inches below the top edge -> axes fraction
    ax.text(0.015, f(0.11), "(a)  Building a surrogate  (offline, once per model)", fontsize=9, weight="bold",
            color=INK, va="top")
    gap, left = 0.020, 0.112                       # left: the width of the source-model text
    x0, x1 = 0.011 + left + gap, 0.986             # the last box ends where panel (b)'s does
    w = (x1 - x0 - (n - 1) * gap) / n
    top, hin, step = 0.40, 1.96, 0.150

    def column(xc, lines, y):
        for s in lines:
            if s is None:
                y += 0.08
                continue
            ax.text(xc, f(y), s, ha="center", va="center", fontsize=6.3, color=INK)
            y += step

    ax.text(0.011 + left / 2, f(top + 0.34), "Source model", ha="center", va="center", fontsize=7.4, weight="bold",
            color=INK)
    column(0.011 + left / 2, SOURCE, top + 0.68)
    arrow(ax, (0.011 + left + 0.001, f(top + hin / 2)), (x0 - 0.001, f(top + hin / 2)))
    for i, (title, lines) in enumerate(STAGES):
        x = x0 + i * (w + gap)
        # the rounding is in x-fractions; mutation_aspect keeps the corners round
        ax.add_patch(FancyBboxPatch((x, f(top + hin)), w, hin / H, boxstyle="round,pad=0,rounding_size=0.012",
                                    mutation_aspect=W_IN / H, fc=FILL_A, ec=EDGE_A, lw=1.0, transform=ax.transAxes))
        ax.text(x + w / 2, f(top + 0.13), str(i + 1), ha="center", va="center", fontsize=6.8, color=EDGE_A, weight="bold")
        ax.text(x + w / 2, f(top + 0.34), title, ha="center", va="center", fontsize=6.6, weight="bold", color=INK,
                linespacing=1.25)
        column(x + w / 2, lines, top + 0.68)
        if i < n - 1:
            arrow(ax, (x + w + 0.001, f(top + hin / 2)), (x + w + gap - 0.001, f(top + hin / 2)))


def main():
    alone = plt.figure(figsize=(W_IN, H_A))
    ax = alone.add_axes([0, 0, 1, 1]); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    panel_a(ax, H_A, 5)
    out = "figures"
    for ext in ("pdf", "png"):
        alone.savefig(f"{out}/fig_build_5stages.{ext}", dpi=220)
    sur = Surrogate.load("models/SEOBNRv5HM/model_0_default_ladder_24k/surrogate.npz")
    th = json.load(open("figures/fig_modes_SEOBNRv5HM.json"))["theta"]
    t = np.asarray(sur.t)
    T = {k: np.asarray(v) for k, v in sur.targets(*th).items()}
    A = np.asarray(sur.slow_parts(*th)[0])
    hm = sur.modes_td(*th)
    h22, h33 = np.asarray(hm[(2, 2)]), np.asarray(hm[(3, 3)])
    E = np.asarray(sur.bases["A22"])
    z = (t > -150) & (t < 80)
    zz = (t > -400) & (t < 80)

    fig = plt.figure(figsize=(W_IN, H))
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    w, gap = 0.225, 0.022
    x = [0.015 + i * (w + gap) for i in range(4)]

    panel_a(ax, H, 5)

    # =============== (b) evaluating, JAX: four wide panels with plots inside
    ax.text(0.015, 0.455 * S, "(b)  Evaluating it  (one JAX function: jitted, batched, differentiable)",
            fontsize=9, weight="bold", color=INK, va="top")
    yb, hb = 0.05 * S, 0.365 * S
    box(ax, x[0], yb, w, hb, FILL_B, EDGE_B, "Input $\\to$ regressor",
        "$\\theta=(q,\\chi_1,\\chi_2)$\n$\\downarrow$\nfit coordinates\n$(\\ln q,\\,\\hat\\chi,\\,\\chi_a)$\n"
        "$\\downarrow$\none kernel row (or network)\nper system\n$\\downarrow$\n"
        "coefficients $c_k(\\theta)$\nfor all 14 targets\n\n0.5$-$2.5 $\\mu$s, batched", num="1", body_y=0.055)
    box(ax, x[1], yb, w, hb, FILL_B, EDGE_B, "Coefficients",
        "each $c_k(\\theta)$ is a smooth map,\ninterpolated through the training\nsystems ($\\approx$600 maps)",
        num="2", body_y=0.045)
    box(ax, x[2], yb, w, hb, FILL_B, EDGE_B, "Basis sums",
        "$T(t)=\\sum_k c_k\\,e_k(t)$", num="3", body_y=0.045)
    box(ax, x[3], yb, w, hb, FILL_B, EDGE_B, "Modes",
        "$h_{22}=A_{22}\\,e^{i\\Phi_{22}}$\n$h_{\\ell m}=c_{\\ell m}\\,e^{im\\Phi_{22}/2}$", num="4", body_y=0.045)
    for i in range(3):
        arrow(ax, (x[i] + w + 0.002, yb + hb / 2), (x[i + 1] - 0.002, yb + hb / 2))

    iw, ih = w - 0.05, 0.085 * S                           # inset size, figure fractions
    ix = [xi + 0.025 for xi in x]
    lo_y, hi_y = yb + 0.052 * S, yb + 0.158 * S


    # panel 2: one coefficient map as a surface over (ln q, chi_hat) at chi_a = 0 (there chi1 = chi2 = chi_hat),
    # with the training systems that lie within |chi_a| < 0.01 of that slice
    a0, _ = sur.offsets[sur.names.index("P22")]
    kk = a0 + 1                                    # the second coefficient of Phi_22
    f = jax.jit(jax.vmap(sur.coefficients))
    lq, ch = np.linspace(0.0, np.log(8.0), 36), np.linspace(-0.8, 0.8, 36)
    LQ, CH = np.meshgrid(lq, ch)
    Z = np.asarray(f(jnp.exp(LQ.ravel()), jnp.asarray(CH.ravel()), jnp.asarray(CH.ravel())))[:, kk].reshape(LQ.shape)
    C = np.asarray(sur.params["centers"]) * np.asarray(sur.x_std) + np.asarray(sur.x_mean)
    near = C[np.abs(C[:, 2]) < 0.01]
    near = near[np.random.default_rng(0).choice(len(near), min(160, len(near)), replace=False)]
    zc = np.asarray(f(jnp.exp(jnp.asarray(near[:, 0])), jnp.asarray(near[:, 1]), jnp.asarray(near[:, 1])))[:, kk]
    a3 = fig.add_axes([x[1] + 0.005, yb + 0.05 * S, w - 0.01, 0.235 * S], projection="3d")
    a3.plot_surface(LQ, CH, Z, cmap="Blues", linewidth=0, antialiased=True, alpha=0.9, rstride=1, cstride=1)
    a3.scatter(near[:, 0], near[:, 1], zc, s=2.5, color="#0d366b", depthshade=False)
    a3.view_init(elev=24, azim=-58)
    a3.set_xlabel("$\\ln q$", fontsize=6.5, labelpad=-12); a3.set_ylabel("$\\hat\\chi$", fontsize=6.5, labelpad=-12)
    a3.set_xticklabels([]); a3.set_yticklabels([]); a3.set_zticklabels([])
    a3.tick_params(length=0)
    for axis in (a3.xaxis, a3.yaxis, a3.zaxis):
        axis.pane.set_facecolor((1, 1, 1, 0.6)); axis.pane.set_edgecolor(RULE)
        axis._axinfo["grid"]["color"] = (0.85, 0.85, 0.83, 1)
    a3.set_facecolor((0, 0, 0, 0))
    for axis in (a3.xaxis, a3.yaxis, a3.zaxis):
        axis.line.set_color(MUTED); axis.line.set_linewidth(0.6)
    ax.text(x[1] + w / 2, yb + 0.012 * S, "shown: $c_2$ of $\\Phi_{22}$ at $\\chi_a=0$;\ndots: training systems on that slice",
            ha="center", va="bottom", fontsize=6.6, color=MUTED, linespacing=1.3)

    def vecs(a):
        for k in range(3):
            a.plot(t[z], E[k][z], color=VEC[k], lw=0.8)
    def amp(a):
        a.plot(t[z], A[z], color=EDGE_A, lw=1.0)
    inset(fig, ix[2], hi_y, iw, ih, vecs, "$e_1, e_2, e_3$ of $A_{22}$, near merger")
    inset(fig, ix[2], lo_y, iw, ih, amp, "reconstructed $A_{22}(t)$")

    def w22(a):
        a.plot(t[zz], h22.real[zz], color=INK, lw=0.6)
    def w33(a):
        a.plot(t[zz], h33.real[zz], color=INK, lw=0.6)
    inset(fig, ix[3], hi_y, iw, ih, w22, "Re $h_{22}(t)$")
    inset(fig, ix[3], lo_y, iw, ih, w33, "Re $h_{33}(t)$")
    ax.text(x[3] + w / 2, yb + 0.006 * S, "then resample, FFT, antenna\npatterns $\\to$ likelihood",
            ha="center", va="bottom", fontsize=6.6, color=MUTED, linespacing=1.3)

    for ext in ("pdf", "png"):
        fig.savefig(f"{out}/fig_pipeline_5stages.{ext}", dpi=220, bbox_inches="tight", pad_inches=0.03)
    print("wrote fig_pipeline_5stages and fig_build_5stages")


if __name__ == "__main__":
    main()
