"""Train one MLP configuration on an exported coefficient set, on any device.

The build's MLP training is the slow part on a CPU (hours for per-target
networks); this runs it on a GPU from the ~50 MB coefficient export
(scripts/export_coefficients.py) with exactly the build's inputs: all
training systems, standardised by their own mean/std, and the same per-output
weights. The params go to `mlp_tuned_params.npz` next to the coefficients;
copied into models/<MODEL>/ on the Mac, `build_model.py MODEL
model_9_mlp_tuned` uses them instead of training, and the build's held-out
h+ mismatch is then the exact number for this network.

Usage: python scripts/train_mlp.py models/SEOBNRv5HM/coefficients_model_0_default.npz
       [--config models/SEOBNRv5HM/mlp_tuned.json] [--precision float32] [--out ...]
"""

from __future__ import annotations

import argparse
import json
import os
import time

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from romjax.coords import varma_coordinates_np
from romjax.regression import MLP, predict_fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("coefficients")
    ap.add_argument("--config", default=None, help="default: mlp_tuned.json next to the coefficients")
    ap.add_argument("--precision", default=None, help="override the config's training dtype")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    here = os.path.dirname(a.coefficients)
    with open(a.config or os.path.join(here, "mlp_tuned.json")) as f:
        cfg = json.load(f)
    if a.precision:
        cfg["precision"] = a.precision
    out = a.out or os.path.join(here, "mlp_tuned_params.npz")
    print(f"device: {jax.devices()[0].device_kind} | {cfg}")

    d = np.load(a.coefficients)
    offsets = [tuple(int(v) for v in o) for o in d["offsets"]]
    tr, te = ~d["is_test"], d["is_test"]
    X, Y = varma_coordinates_np(d["theta"]), d["Y"]
    # the build's standardisation and output weights (romjax.build.build)
    x_mean, x_std = X[tr].mean(0), X[tr].std(0)
    y_mean, y_std = Y[tr].mean(0), Y[tr].std(0) + 1e-14
    Xs, Ys = (X - x_mean) / x_std, (Y - y_mean) / y_std
    w = np.empty(Y.shape[1])
    for lo, hi in offsets:
        w[lo:hi] = y_std[lo:hi] ** 2 / np.sum(y_std[lo:hi] ** 2) / len(offsets)

    m = MLP(**cfg)
    t0 = time.time()
    p = m.fit(Xs[tr], Ys[tr], log=print, out_weight=w, offsets=offsets)
    fit_s = time.time() - t0
    f = jax.jit(jax.vmap(lambda x: predict_fn(m.name)(p, x)))
    err = ((np.asarray(f(jnp.asarray(Xs[te]))) - Ys[te]) ** 2 * w).sum(1)
    err_tr = ((np.asarray(f(jnp.asarray(Xs[tr]))) - Ys[tr]) ** 2 * w).sum(1)
    np.savez(out, **{k: np.asarray(v) for k, v in p.items()}, _name=m.name, _config=json.dumps(cfg),
             _x_mean=x_mean, _y_mean=y_mean)
    print(f"trained in {fit_s:.0f} s; training loss median {np.median(err_tr):.2e} mean {err_tr.mean():.2e} "
          f"(the Mac build logs the same two numbers); test loss median {np.median(err):.2e} "
          f"max {err.max():.2e}\nwrote {out}")


if __name__ == "__main__":
    main()
