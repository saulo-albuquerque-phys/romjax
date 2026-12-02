"""Gradients of the surrogate against finite differences of the surrogate and of the source model.

For each point (q, chi1, chi2) and each parameter p, the derivative of h_+(t) (all modes, inclination
pi/3, tapered at the start, on the surrogate's grid) is computed three ways:

  AD     jax.jacfwd of the surrogate                                     (what a gradient-based sampler uses)
  FD_s   central difference of the surrogate, step h_p                   (checks the AD implementation)
  FD_m   central difference of the source model, generated and aligned exactly as the dataset was
         (generate_dataset.modes_on_grid, but complex128), at two steps  (checks the surrogate's derivative)

and compared by the relative error ||a - b|| / ||b||. FD_m at two steps shows its own truncation and noise
level: where the two steps disagree by more than AD differs from them, the source model's derivative is
not resolved and the comparison says nothing more.

    PYTHONPATH=src python scripts/gradient_check.py \
        --surrogate models/SEOBNRv5HM/model_0_default_ladder_24k/surrogate.npz --model SEOBNRv5HM \
        --out results/gradient_check_SEOBNRv5HM.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
from scipy.interpolate import CubicSpline

from romjax import sources as S
from romjax.surrogate import Surrogate
from romjax.validate import plus_polarisation, sYlm_real


def plus_polarisation_jnp(modes_dict, modes, inclination):
    """validate.plus_polarisation without np.asarray, so jax can trace it."""
    hp = 0.0
    for l, m in modes:
        yp, ym = sYlm_real(l, m, inclination), sYlm_real(l, -m, inclination)
        hp = hp + (yp + (-1) ** l * ym) * jnp.real(modes_dict[(l, m)])
    return hp

IOTA = np.pi / 3
PARAMS = ("q", "chi1", "chi2")
# a spread over the box, plus the SEOBNRv5HM attachment switch at chi2 = -0.6 (upper edge chi1 = 0.517 at q = 5)
POINTS = [
    (1.2, 0.1, -0.2), (2.5, 0.4, -0.2), (4.0, -0.5, 0.3), (6.0, 0.6, 0.6), (7.5, -0.3, -0.7),
    (5.0, 0.48, -0.6), (5.0, 0.55, -0.6),
]


def modes_on_grid_c128(model, theta, modes, settings, grid):
    """scripts/generate_dataset.modes_on_grid, returning complex128 (the dataset stores complex64)."""
    q, c1, c2 = (float(v) for v in theta)
    t, h = S.generate(model, q, c1, c2, modes, grid.dt, grid.t_start - 20.0, grid.t_end + 4.0, settings)
    t = np.asarray(t, float)
    a22 = np.abs(h[(2, 2)])
    k = min(max(int(np.argmax(a22)), 1), len(t) - 2)
    y0, y1, y2 = a22[k - 1], a22[k], a22[k + 1]
    denom = y0 - 2 * y1 + y2
    t_peak = t[k] + (0.5 * (y0 - y2) / denom * grid.dt if denom != 0 else 0.0)
    phi22 = np.unwrap(np.angle(h[(2, 2)]))
    phi_start = float(np.angle(h[(2, 2)][0]))
    phi0 = float(CubicSpline(t, phi22)(t_peak) - phi22[0] + phi_start)
    for lm in list(h):
        h[lm] = h[lm] * np.exp(-1j * lm[1] * phi0 / 2.0)
    t = t - t_peak
    out = {}
    for lm in modes:
        hlm = h[tuple(lm)]
        amp = np.abs(hlm)
        if amp.min() > 1e-3 * amp.max():
            out[tuple(lm)] = CubicSpline(t, amp)(grid.t) * np.exp(1j * CubicSpline(t, np.unwrap(np.angle(hlm)))(grid.t))
        else:
            out[tuple(lm)] = CubicSpline(t, hlm.real)(grid.t) + 1j * CubicSpline(t, hlm.imag)(grid.t)
    return out


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--surrogate", required=True)
    ap.add_argument("--model", default="SEOBNRv5HM")
    ap.add_argument("--steps", type=float, nargs=2, default=(1e-2, 4e-3), help="FD steps for the model")
    ap.add_argument("--step-sur", type=float, default=1e-4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    sur = Surrogate.load(a.surrogate)
    grid, modes = sur.grid, list(sur.modes)
    W = jnp.asarray(grid.taper)
    settings = dict(S.BEST_SETTINGS[a.model])

    def hp_sur(th):
        m = sur.modes_td(th[0], th[1], th[2])
        return plus_polarisation_jnp(m, modes, IOTA) * W

    jac = jax.jit(jax.jacfwd(hp_sur))
    hp_j = jax.jit(hp_sur)

    def hp_model(th):
        m = modes_on_grid_c128(a.model, th, modes, settings, grid)
        return np.asarray(plus_polarisation(m, modes, IOTA)) * grid.taper

    rows = []
    for pt in POINTS:
        t0 = time.time()
        th = np.array(pt, float)
        J = np.asarray(jac(jnp.asarray(th)))                  # (Nt, 3)
        h0 = np.asarray(hp_j(jnp.asarray(th)))
        rec = dict(point=list(pt), norm_h=float(np.linalg.norm(h0)), params={})
        for k, p in enumerate(PARAMS):
            e = np.zeros(3); e[k] = 1.0
            ad = J[:, k]
            fs = (np.asarray(hp_j(jnp.asarray(th + a.step_sur * e))) - np.asarray(hp_j(jnp.asarray(th - a.step_sur * e)))) / (2 * a.step_sur)
            fm = []
            for st in a.steps:
                fm.append((hp_model(th + st * e) - hp_model(th - st * e)) / (2 * st))
            r = dict(norm_ad_over_h=float(np.linalg.norm(ad) / np.linalg.norm(h0)),
                     ad_vs_fd_sur=rel(ad, fs),
                     ad_vs_fd_model=[rel(ad, f) for f in fm],
                     fd_model_step1_vs_step2=rel(fm[0], fm[1]))
            rec["params"][p] = r
            print(f"({pt[0]:.2f},{pt[1]:+.2f},{pt[2]:+.2f}) d/d{p:4s}: |dh|/|h| {r['norm_ad_over_h']:8.2f}  "
                  f"AD vs FD(sur) {r['ad_vs_fd_sur']:.1e}  AD vs FD(model) {r['ad_vs_fd_model'][0]:.1e} / "
                  f"{r['ad_vs_fd_model'][1]:.1e}  FD(model) steps differ {r['fd_model_step1_vs_step2']:.1e}", flush=True)
        rec["seconds"] = time.time() - t0
        rows.append(rec)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(dict(settings=vars(a) | dict(iota=IOTA, surrogate=sur.describe()), points=rows), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
