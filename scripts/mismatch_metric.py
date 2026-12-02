"""Coefficient-space weights that approximate the (2,2) mismatch, for loss functions.

For a small phase error dphi(t) and amplitude error dA(t), the phase-maximised
mismatch of the (2,2) mode is, to second order,

    MM ~ 1/2 [ <dphi^2> - <dphi>^2 ]  +  1/2 |dA_perp|^2 / |A|^2,

with <.> the average weighted by A(t)^2 (a constant phase error costs nothing,
a drift does) and dA_perp the part of dA not parallel to A (a rescaling costs
nothing either). With the orthonormal bases, dphi = sum_k dc_k e_k(t), so the
phase term is 1/2 dc^T G dc with

    G_kl = <e_k e_l> - <e_k><e_l>,     A^2 averaged over the training systems.

Writes models/<MODEL>/mismatch_metric.npz: G (P22), a22_norm2 (mean |A|^2 of
the A22 target), and checks the approximation against the build's exact (2,2)
mismatch for any surrogates given (--check variant ...).

Usage: python scripts/mismatch_metric.py SEOBNRv5HM [--check model_0_default model_9_mlp_tuned]
"""

from __future__ import annotations

import argparse
import json
import os

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from romjax.coords import varma_coordinates_np
from romjax.regression import predict_fn
from romjax.surrogate import Surrogate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--variant", default="model_0_default", help="whose bases and coefficient export to use")
    ap.add_argument("--check", nargs="*", default=[])
    ap.add_argument("--out-root", default="models")
    a = ap.parse_args()
    here = os.path.join(a.out_root, a.model)
    sur = Surrogate.load(os.path.join(here, a.variant, "surrogate.npz"))
    d = np.load(os.path.join(here, f"coefficients_{a.variant}.npz"))
    names = [str(n) for n in d["names"]]
    off = dict(zip(names, [tuple(int(v) for v in o) for o in d["offsets"]]))
    tr, te = ~d["is_test"], d["is_test"]
    eA, eP = np.asarray(sur.bases["A22"]), np.asarray(sur.bases["P22"])        # (K, Nt), orthonormal rows
    (a0, a1), (p0, p1) = off["A22"], off["P22"]
    A = d["Y"][tr, a0:a1] @ eA                                                 # (n_train, Nt) A22 targets
    w = np.mean(A ** 2 / np.sum(A ** 2, axis=1, keepdims=True), axis=0)       # mean normalised A^2(t)
    m = eP @ w                                                                 # <e_k>
    G = (eP * w) @ eP.T - np.outer(m, m)
    a22_norm2 = float(np.mean(np.sum(A ** 2, axis=1)))
    out = os.path.join(here, "mismatch_metric.npz")
    np.savez(out, G=G, a22_norm2=a22_norm2, w=w)
    ev = np.linalg.eigvalsh(G)
    print(f"wrote {out}: G {G.shape}, eigenvalues {ev.min():.1e}..{ev.max():.1e}, mean |A22|^2 {a22_norm2:.3e}")

    # ---- does it predict the exact (2,2) mismatch of a build? ----
    X = varma_coordinates_np(d["theta"][te]); Yt = d["Y"][te]
    for v in a.check:
        s = Surrogate.load(os.path.join(here, v, "surrogate.npz"))
        f = jax.jit(jax.vmap(lambda x: predict_fn(s.regressor)(s.params, x)))
        P = np.asarray(f(jnp.asarray((X - np.asarray(s.x_mean)) / np.asarray(s.x_std)))) \
            * np.asarray(s.y_std) + np.asarray(s.y_mean)
        dP = P[:, p0:p1] - Yt[:, p0:p1]
        dA = P[:, a0:a1] - Yt[:, a0:a1]
        Ac = Yt[:, a0:a1]
        mm_phase = 0.5 * np.einsum("ik,kl,il->i", dP, G, dP)
        par = np.sum(dA * Ac, axis=1) / np.sum(Ac ** 2, axis=1)
        mm_amp = 0.5 * np.sum((dA - par[:, None] * Ac) ** 2, axis=1) / np.sum(Ac ** 2, axis=1)
        exact = json.load(open(os.path.join(here, v, "report.json")))["held_out"]["(2, 2)"]
        print(f"{v:22s} approx (2,2) mismatch median {np.median(mm_phase + mm_amp):.1e} "
              f"(phase {np.median(mm_phase):.1e}, amplitude {np.median(mm_amp):.1e}) | exact median "
              f"{exact['median']:.1e}, max {exact['max']:.1e} vs approx max {np.max(mm_phase + mm_amp):.1e}")


if __name__ == "__main__":
    main()
