"""Section III.A figure (one column): (a) the training density in q of the SEOBNRv5HM champion, (b) one coefficient map.

(a) the q histogram of the 24 000 training systems of model_0_default_ladder_24k, against the design
    density and a uniform draw of as many systems;
(b) one coefficient over (ln q, chi_hat) at chi_a = 0 (there chi_hat = chi_eff), with the training systems
    that lie within 0.01 of that slice.

    PYTHONPATH=src python scripts/fig_design_coefficients.py [TARGET INDEX]
"""

from __future__ import annotations

import sys

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from romjax.surrogate import Surrogate

INK, MUTED, RULE = "#222222", "#6b6b6b", "#c9c8c4"
BLUE, GREY = "#2a78d6", "#8a8a86"
Q_MAX, CHI_MAX, Q_KNEE, Q_W = 8.0, 0.8, 2.0, 4.0
SUR = "models/SEOBNRv5HM/model_0_default_ladder_24k/surrogate.npz"
OUT = "figures/fig_design_coefficients"

plt.rcParams.update({"font.size": 7, "axes.labelsize": 7.5, "axes.titlesize": 7.5, "xtick.labelsize": 6.5,
                     "ytick.labelsize": 6.5, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.labelcolor": INK, "legend.fontsize": 6.5, "legend.frameon": False})


def theta_from_fit(lq, chat, cha):
    """Invert (ln q, chi_hat, chi_a) -> (q, chi1, chi2): chi_hat is linear in (chi1, chi2) at fixed q."""
    q = np.exp(lq)
    eta = q / (1 + q) ** 2
    a1 = q / (1 + q) - 38 * eta / 113                  # chi_hat (1 - 76 eta / 113) = a1 chi1 + a2 chi2
    a2 = 1 / (1 + q) - 38 * eta / 113
    rhs = chat * (1 - 76 * eta / 113)
    chi2 = (rhs - 2 * a1 * cha) / (a1 + a2)            # chi1 = chi2 + 2 chi_a
    return q, chi2 + 2 * cha, chi2


def design_density(q):
    d = 1 + (Q_W - 1) * np.clip((Q_KNEE - q) / (Q_KNEE - 1), 0, None)
    norm = (Q_MAX - 1) + (Q_W - 1) * (Q_KNEE - 1) / 2
    return d / norm


def style3d(a):
    a.tick_params(length=0, pad=-3)
    for axis in (a.xaxis, a.yaxis, a.zaxis):
        axis.pane.set_facecolor((1, 1, 1, 0)); axis.pane.set_edgecolor(RULE)
        axis._axinfo["grid"]["color"] = (0.88, 0.88, 0.86, 1)
        axis.line.set_color(MUTED); axis.line.set_linewidth(0.6)
    a.set_facecolor((0, 0, 0, 0))


def main(target="P22", k=1):
    sur = Surrogate.load(SUR)
    X = np.asarray(sur.params["centers"]) * np.asarray(sur.x_std) + np.asarray(sur.x_mean)   # (ln q, chi_hat, chi_a)
    q, c1, c2 = theta_from_fit(*X.T)
    assert np.all(np.abs(np.c_[c1, c2]) < CHI_MAX + 1e-9) and np.all((q >= 1 - 1e-9) & (q <= Q_MAX + 1e-9))

    fig = plt.figure(figsize=(3.4, 4.6))       # one column
    # ---------------- (a) the design density in q
    h = fig.add_axes([0.17, 0.08, 0.79, 0.33])
    bins = np.linspace(1, Q_MAX, 57)
    h.hist(q, bins=bins, density=True, color=BLUE, alpha=0.35, lw=0)
    h.hist(q, bins=bins, density=True, histtype="step", color=BLUE, lw=1.0, label=f"{len(q):,} training systems".replace(",", " "))
    g = np.linspace(1, Q_MAX, 400)
    h.plot(g, design_density(g), color=INK, lw=1.0, label="design density")
    h.axhline(1 / (Q_MAX - 1), color=GREY, lw=1.0, ls=(0, (4, 2)), label="uniform")
    h.set_xlabel("$q$", labelpad=1); h.set_ylabel("density of $q$"); h.set_xlim(1, Q_MAX); h.set_ylim(0, None)
    h.legend(loc="upper right"); h.spines[["top", "right"]].set_visible(False)

    # ---------------- (b) one coefficient on the slice chi_a = 0, where chi_hat = chi_eff
    a0, _ = sur.offsets[sur.names.index(target)]
    kk = a0 + k
    f = jax.jit(jax.vmap(sur.coefficients))
    n = 121
    LQ, V = np.meshgrid(np.linspace(0, np.log(Q_MAX), n), np.linspace(-CHI_MAX, CHI_MAX, n))
    qq, x1, x2 = theta_from_fit(LQ, V, np.zeros_like(LQ))
    Z = np.asarray(f(jnp.asarray(qq.ravel()), jnp.asarray(x1.ravel()), jnp.asarray(x2.ravel())))[:, kk]
    Z = Z.reshape(LQ.shape) / 1e3
    near = np.abs(X[:, 2]) < 0.01
    qn, n1, n2 = theta_from_fit(X[near, 0], X[near, 1], np.zeros(near.sum()))
    zn = np.asarray(f(jnp.asarray(qn), jnp.asarray(n1), jnp.asarray(n2)))[:, kk] / 1e3
    lo, hi = Z.min(), Z.max()
    a3 = fig.add_axes([0.0, 0.45, 0.92, 0.56], projection="3d")
    a3.plot_surface(LQ, V, Z, cmap="Blues", vmin=lo - 0.25 * (hi - lo), vmax=hi, linewidth=0,
                    antialiased=True, alpha=0.85, rstride=1, cstride=1)
    a3.scatter(X[near, 0], X[near, 1], zn, s=1.6, color="#0d366b", depthshade=False, linewidths=0)
    a3.set_xlabel("$\\ln q$", labelpad=-5); a3.set_ylabel("$\\hat\\chi$", labelpad=-5)
    a3.set_zlabel("$c_{%d}\\;/\\;10^3$" % (k + 1), labelpad=-4)
    a3.set_xticks([0, 1, 2]); a3.set_yticks([-0.8, 0, 0.8])
    a3.tick_params(axis="z", labelsize=5.5)
    a3.view_init(elev=24, azim=-58); style3d(a3); a3.set_box_aspect(None, zoom=0.9)
    print(near.sum(), "systems on the slice")
    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT}.{ext}", dpi=220)
    print("wrote", OUT, target, k, "range", lo, hi, "x1e3")


if __name__ == "__main__":
    main(*(sys.argv[1], int(sys.argv[2])) if len(sys.argv) > 2 else ())
