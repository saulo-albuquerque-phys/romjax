"""Frequency coverage over a posterior: does each sample's template reach down to the analysis' f_low?

For each posterior sample, M f of the (2,2) at the end of the grid's start taper (from the surrogate's own
phase, as in mismatch_psd.py), then f_22 = x22 / (M T_sun) in Hz; the (l, m) mode starts at m/2 times that.
Reports, per mode, the fraction of samples whose mode starts above f_low (part of the band missing), and
the quantiles of the (2,2) start frequency.

    PYTHONPATH=src python scripts/coverage_posterior.py SURROGATE POSTERIOR.npz DATA.npz
"""
import sys

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from romjax.surrogate import Surrogate

T_SUN = 4.925490947641267e-06


def main(sur_path, post, data, batch=256):
    sur = Surrogate.load(sur_path)
    g = sur.grid
    i0 = int(np.searchsorted(g.t, g.t_start + g.taper_len))
    i1 = i0 + 50
    dt = g.t[i1] - g.t[i0]

    def x22(th):
        _, ph = sur.amp_phase(th[0], th[1], th[2])
        return jnp.abs(ph[i1] - ph[i0]) / dt / (2 * jnp.pi)

    f = jax.jit(jax.vmap(x22))
    P = np.load(post, allow_pickle=True)
    names = [str(x) for x in P["names"]]
    X = P["samples"]
    th = X[:, [names.index(p) for p in ("q", "chi1", "chi2")]]
    xs = np.concatenate([np.asarray(f(jnp.asarray(th[i:i + batch]))) for i in range(0, len(th), batch)])
    f22 = xs / (X[:, names.index("mtot")] * T_SUN)
    f_low = float(np.load(data)["f_low"])
    print(f"{len(X)} samples; f_low = {f_low:g} Hz; M from {X[:, names.index('mtot')].min():.1f}")
    print(f"(2,2) start frequency [Hz]: median {np.median(f22):.2f}, 99% {np.percentile(f22, 99):.2f}, "
          f"max {f22.max():.2f}")
    for m in (2, 1, 3, 4, 5):
        fm = f22 * m / 2
        print(f"  m = {m}: fraction starting above f_low {np.mean(fm > f_low):.4f}; "
              f"median start {np.median(fm):.1f} Hz")


if __name__ == "__main__":
    main(*sys.argv[1:4])
