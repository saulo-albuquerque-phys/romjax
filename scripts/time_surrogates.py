"""Evaluation cost of surrogates on the current JAX device.

For each surrogate file: microseconds per system for (i) the coefficients,
(ii) all modes on the grid, (iii) the gradient of a scalar of the modes with
respect to (q, chi1, chi2) -- each jitted and vmapped, at batch sizes 1 ..
4096 (powers of 2; the sweep stops at the first batch that does not fit in
device memory), after compilation, median of repeats. Writes a JSON next to --out.

    python scripts/time_surrogates.py --out timing.json NAME=path/to/surrogate.npz ...
"""

from __future__ import annotations

import argparse
import json
import time

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from romjax.surrogate import Surrogate


def bench(fn, args, repeats):
    jax.block_until_ready(fn(*args))                 # compile
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        jax.block_until_ready(fn(*args))
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("surrogates", nargs="+", help="NAME=path")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batches", type=int, nargs="+", default=[2 ** k for k in range(13)])   # 1 .. 4096
    ap.add_argument("--repeats", type=int, default=20)
    a = ap.parse_args()
    dev = jax.devices()[0]
    out = {"device": dev.device_kind, "platform": dev.platform, "x64": True, "results": {}}
    print(f"device: {dev.device_kind}", flush=True)
    rng = np.random.default_rng(0)

    for spec in a.surrogates:
        name, path = spec.split("=", 1)
        sur = Surrogate.load(path)
        centres = int(sur.params["centers"].shape[0]) if "centers" in sur.params else None

        def coeffs(q, c1, c2):
            return sur.coefficients(q, c1, c2)

        def modes(q, c1, c2):
            return jnp.stack([v for v in sur.modes_td(q, c1, c2).values()])

        def scalar(q, c1, c2):
            h = sur.modes_td(q, c1, c2)
            return sum(jnp.sum(jnp.abs(v) ** 2) for v in h.values())

        fns = {"coefficients": jax.jit(jax.vmap(coeffs)), "modes": jax.jit(jax.vmap(modes)),
               "grad": jax.jit(jax.vmap(jax.grad(scalar, argnums=(0, 1, 2))))}
        res = {"path": path, "regressor": sur.regressor, "centres": centres,
               "n_coefficients": sur.n_coefficients, "n_modes": len(sur.modes), "us_per_system": {}}
        for b in a.batches:
            q = jnp.asarray(rng.uniform(1.0, 8.0, b)); c1 = jnp.asarray(rng.uniform(-0.8, 0.8, b))
            c2 = jnp.asarray(rng.uniform(-0.8, 0.8, b))
            try:
                res["us_per_system"][str(b)] = {k: 1e6 * bench(f, (q, c1, c2), a.repeats) / b for k, f in fns.items()}
            except Exception as exc:             # device memory: larger batches will not fit either
                if "RESOURCE_EXHAUSTED" not in str(exc) and "out of memory" not in str(exc).lower():
                    raise
                print(f"  {name:28s} batch {b:4d}: out of device memory, stopping the sweep", flush=True)
                res["max_batch"] = b // 2
                break
            r = res["us_per_system"][str(b)]
            print(f"  {name:28s} batch {b:4d}: coefficients {r['coefficients']:9.2f} us  modes {r['modes']:9.2f} us  "
                  f"grad {r['grad']:9.2f} us", flush=True)
        out["results"][name] = res
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
