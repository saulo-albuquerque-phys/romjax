"""Evaluation cost and accuracy of built models, side by side, on the current device.

Times the jitted, vmapped template (all inertial modes on the grid) at several
batch sizes, and reads the held-out mismatches from each model's report.json.
Run it on the GPU the template will be used on: the cost ranking on a CPU need
not hold there.

Usage: python scripts/benchmark_eval.py models/SEOBNRv5HM/model_0_default models/SEOBNRv5HM/model_4_pca ...
       [--batches 1 64 512] [--repeats 20] [--out bench.json]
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

from romjax.surrogate import Surrogate


def time_fn(f, args, repeats):
    jax.block_until_ready(f(*args))                       # compile
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter(); jax.block_until_ready(f(*args)); ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 64, 512])
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    dev = jax.devices()[0]
    print(f"device: {dev.device_kind} ({dev.platform})")
    rng = np.random.default_rng(0)
    rows = []
    for path in a.models:
        sur = Surrogate.load(os.path.join(path, "surrogate.npz"))
        rep = json.load(open(os.path.join(path, "report.json")))
        stack = lambda q, c1, c2: jnp.stack(list(sur.modes_td(q, c1, c2).values()))
        coeffs = jax.jit(jax.vmap(sur.coefficients))
        full = jax.jit(jax.vmap(stack))
        row = {"model": path, "n_coefficients": sur.n_coefficients,
               "n_centres": int(sur.params["centers"].shape[0]) if "centers" in sur.params else None,
               "regressor": sur.regressor, "us_per_waveform": {}, "us_per_coefficients": {}}
        for b in a.batches:
            th = [jnp.asarray(rng.uniform(lo, hi, b)) for lo, hi in ((1, 8), (-0.8, 0.8), (-0.8, 0.8))]
            row["us_per_waveform"][b] = 1e6 * time_fn(full, th, a.repeats) / b
            row["us_per_coefficients"][b] = 1e6 * time_fn(coeffs, th, a.repeats) / b
        row["held_out"] = rep["held_out"]
        rows.append(row)
        h = rep["held_out"]["h+ all modes"]
        print(f"{path:55s} K={row['n_coefficients']:5d}  "
              + "  ".join(f"b{b}: {row['us_per_waveform'][b]:8.1f} us" for b in a.batches)
              + f"  | h+ median {h['median']:.2e} p90 {h['p90']:.2e} max {h['max']:.2e}")
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"device": dev.device_kind, "rows": rows}, f, indent=1)


if __name__ == "__main__":
    main()
