"""Convert a romjax posterior's t_c (peak of |h22|) to pySEOBNR's convention (peak of sum_lm |h_lm|^2).

For each sample, the surrogate's own modes give the delay Delta(q, chi1, chi2) [in M] from the |h22| peak to
the peak of the summed mode amplitude; t_c is shifted by Delta * M * G Msun / c^3 (M detector-frame total
mass). Peak times are refined by a parabola through the three grid points around the maximum.

    PYTHONPATH=src python scripts/tc_convention.py models/S/surrogate.npz ours.npz ours_tcsum.npz
"""
import sys
import time

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from romjax.surrogate import Surrogate

MSUN_S = 4.925490947641267e-06


def main(sur_path, inp, out, batch=256):
    sur = Surrogate.load(sur_path)
    t = jnp.asarray(sur.grid.t)

    def peak(y):
        k = jnp.clip(jnp.argmax(y), 1, y.shape[0] - 2)
        y0, y1, y2 = y[k - 1], y[k], y[k + 1]
        return t[k] + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2) * (t[k + 1] - t[k])

    def delay(th):
        md = sur.modes_td(th[0], th[1], th[2])
        tot = sum(jnp.abs(v) ** 2 for v in md.values())
        return peak(tot) - peak(jnp.abs(md[(2, 2)]))

    f = jax.jit(jax.vmap(delay))
    d = dict(np.load(inp, allow_pickle=True))
    names = [str(x) for x in d["names"]]
    X = d["samples"].astype(float)
    th = X[:, [names.index(p) for p in ("q", "chi1", "chi2")]]
    t0 = time.time()
    D = np.concatenate([np.asarray(f(jnp.asarray(th[i:i + batch]))) for i in range(0, len(th), batch)])
    shift = D * X[:, names.index("mtot")] * MSUN_S
    X[:, names.index("t_c")] += shift
    d["samples"] = X
    d["tc_delay_M"] = D
    np.savez(out, **d)
    print(f"{len(X)} samples in {time.time() - t0:.0f} s; delay {np.median(D):.3f} M "
          f"(5-95%: {np.percentile(D, 5):.3f}-{np.percentile(D, 95):.3f}); shift {1e3 * np.median(shift):.3f} ms "
          f"(5-95%: {1e3 * np.percentile(shift, 5):.3f}-{1e3 * np.percentile(shift, 95):.3f}) -> {out}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
