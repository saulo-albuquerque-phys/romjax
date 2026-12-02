"""Per-target MLP architecture search under a mismatch-weighted loss (MLGW-style).

tune_mlp.py searches ONE architecture for every target network, ranked by a
loss that weights the 14 targets equally. The (2,2) mismatch, however, is set
almost entirely by the drift of the P22 phase (scripts/mismatch_metric.py).
This script retunes chosen targets one at a time, each with its own random
search with successive halving, its own checkpoint, and a loss that is the
target's contribution to the (2,2) mismatch:

    P22: 1/2 dc^T G dc      (A^2-weighted phase-error variance, mismatch_metric.npz)
    A22: 1/2 |dc|^2 / <|A|^2>
    others: the plain L2 error of the target (Re/Im in an orthonormal basis: the
            error of that mode's time series, which is what enters h+)

Implementation: with Q the target's quadratic form in standardised
coefficients and Q = M M^T, the network is trained on Z = Y_s M with an
unweighted loss, so |dZ|^2 = dY_s^T Q dY_s; the last layer is mapped back by
M^{-1} afterwards, exactly (it is linear). Z is rescaled to unit RMS so the
optimiser sees O(1) numbers (a constant factor moves no minimum).

The retuned networks replace their targets in --base (the uniform tuned model,
mlp_tuned_params.npz); the result, mlp_targets_params.npz, is built on the Mac
with `build_model.py MODEL model_10_mlp_targets` for the exact h+ mismatch.
Activation is fixed to the base model's (one activation per surrogate).

Usage: python scripts/tune_mlp_targets.py models/SEOBNRv5HM/coefficients_model_0_default.npz
       [--targets A22 P22 | all] [--trials 32] [--rungs 4000 16000 64000] [--precision float32]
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
from romjax.regression import MLP, TPSRBF, predict_fn

SPACE = dict(width=[64, 128, 256, 512, 1024], depth=[2, 3, 4, 6, 8], lr=[3e-4, 1e-3, 3e-3],
             weight_decay=[0.0, 1e-5, 1e-4], batch=[256, 512, 1024])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("coefficients")
    ap.add_argument("--base", default=None, help="default: mlp_tuned_params.npz next to the coefficients")
    ap.add_argument("--metric", default=None, help="default: mismatch_metric.npz next to the coefficients")
    ap.add_argument("--targets", nargs="+", default=["A22", "P22"], help="target names, or 'all'")
    ap.add_argument("--trials", type=int, default=32)
    ap.add_argument("--rungs", type=int, nargs="+", default=[4000, 16000, 64000])
    ap.add_argument("--keep", type=float, default=1 / 3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--precision", default="float32", choices=["float32", "float64"])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    here = os.path.dirname(a.coefficients)
    out = a.out or os.path.join(here, "mlp_targets_params.npz")
    log_path = os.path.join(here, "mlp_targets_search.json")
    print(f"device: {jax.devices()[0].device_kind}")

    d = np.load(a.coefficients)
    names = [str(n) for n in d["names"]]
    if a.targets == ["all"]:
        a.targets = names
    offsets = [tuple(int(v) for v in o) for o in d["offsets"]]
    tr, te = ~d["is_test"], d["is_test"]
    X = varma_coordinates_np(d["theta"]); Y = d["Y"]
    # the build's standardisation (romjax.build.build)
    x_mean, x_std = X[tr].mean(0), X[tr].std(0)
    y_mean, y_std = Y[tr].mean(0), Y[tr].std(0) + 1e-14
    Xs, Ys = (X - x_mean) / x_std, (Y - y_mean) / y_std
    base = np.load(a.base or os.path.join(here, "mlp_tuned_params.npz"))
    act = str(base["_name"]).partition(":")[2] or "tanh"
    met = np.load(a.metric or os.path.join(here, "mismatch_metric.npz"))

    def quad_form(name, lo, hi):
        """Q in standardised coefficients: the target's (2,2)-mismatch quadratic form."""
        D = np.diag(y_std[lo:hi])
        if name == "P22":
            Q = 0.5 * D @ met["G"] @ D
        elif name == "A22":
            Q = 0.5 * D @ D / float(met["a22_norm2"])
        else:
            Q = D @ D
        return Q + 1e-14 * np.trace(Q) / len(Q) * np.eye(len(Q))

    tps = TPSRBF().fit(Xs[tr], Ys[tr], log=None)
    f_tps = jax.jit(jax.vmap(lambda x: TPSRBF.predict(tps, x)))
    P_tps = np.asarray(f_tps(jnp.asarray(Xs[te])))
    base_p = {k: jnp.asarray(base[k]) for k in base.files if not k.startswith("_")}
    P_base = np.asarray(jax.jit(jax.vmap(lambda x: predict_fn(str(base["_name"]))(base_p, x)))(jnp.asarray(Xs[te])))

    def score(P, lo, hi, Q):
        e = P[:, lo:hi] - Ys[te, lo:hi]
        v = np.einsum("ik,kl,il->i", e, Q, e)
        return dict(median=float(np.median(v)), p90=float(np.quantile(v, 0.9)), max=float(v.max()))

    params = dict(base_p)
    record = {"coefficients": a.coefficients, "space": SPACE, "rungs": a.rungs, "activation": act, "targets": {}}
    for tname in a.targets:
        g = names.index(tname)
        lo, hi = offsets[g]
        Q = quad_form(tname, lo, hi)
        M = np.linalg.cholesky(Q)
        c = 1.0 / np.sqrt(np.mean((Ys[tr, lo:hi] @ M) ** 2))       # unit-RMS targets for the optimiser
        Mc = c * M
        Z = Ys[:, lo:hi] @ Mc
        rec = {"tps": score(P_tps, lo, hi, Q), "uniform_mlp": score(P_base, lo, hi, Q), "trials": []}
        print(f"== {tname} ({hi - lo} coefficients): TPS median {rec['tps']['median']:.2e} max {rec['tps']['max']:.2e} | "
              f"uniform tuned MLP median {rec['uniform_mlp']['median']:.2e} max {rec['uniform_mlp']['max']:.2e}",
              flush=True)
        rng = np.random.default_rng(a.seed)
        alive = [{k: v[rng.integers(len(v))] for k, v in SPACE.items()} for _ in range(a.trials)]
        alive = [{k: (v.item() if hasattr(v, "item") else v) for k, v in cfg.items()} for cfg in alive]
        best = None
        for r, steps in enumerate(a.rungs):
            scored = []
            for k, cfg in enumerate(alive):
                t0 = time.time()
                m = MLP(activation=act, split=False, steps=steps, seed=a.seed, precision=a.precision, **cfg)
                p = m.fit(Xs[tr], Z[tr], log=None)
                t = {"rung": r, "steps": steps, **cfg, "val": float(m._last_val), "time_s": time.time() - t0}
                rec["trials"].append(t); scored.append((t["val"], k, cfg, p))
                print(f"  rung {r} ({steps}) {k + 1}/{len(alive)}: val {t['val']:.2e} {cfg} {t['time_s']:.0f} s",
                      flush=True)
            scored.sort(key=lambda s: s[0])
            if r < len(a.rungs) - 1:
                alive = [s[2] for s in scored[:max(1, int(np.ceil(len(scored) * a.keep)))]]
            else:
                best = scored[0]
        _, _, cfg, p = best
        # map the last layer back from Z to standardised coefficients: y_s = z Mc^{-1}
        L = sum(1 for kk in p if kk.startswith("n0_W"))
        Minv = jnp.asarray(np.linalg.inv(Mc), p[f"n0_W{L - 1}"].dtype)
        p = dict(p)
        p[f"n0_W{L - 1}"] = p[f"n0_W{L - 1}"] @ Minv
        p[f"n0_b{L - 1}"] = p[f"n0_b{L - 1}"] @ Minv
        for kk in [kk for kk in params if kk.startswith(f"n{g}_")]:
            del params[kk]
        params.update({f"n{g}_" + kk.split("_", 1)[1]: v for kk, v in p.items()})
        f_new = jax.jit(jax.vmap(lambda x: predict_fn(str(base["_name"]))(params, x)))
        rec["best"] = {**cfg, "steps": a.rungs[-1]}
        rec["retuned_mlp"] = score(np.asarray(f_new(jnp.asarray(Xs[te]))), lo, hi, Q)
        record["targets"][tname] = rec
        print(f"  {tname} best {rec['best']}: test median {rec['retuned_mlp']['median']:.2e} "
              f"max {rec['retuned_mlp']['max']:.2e} (TPS {rec['tps']['median']:.2e} / {rec['tps']['max']:.2e})",
              flush=True)
        with open(log_path, "w") as f:
            json.dump(record, f, indent=1)

    np.savez(out, **{k: np.asarray(v) for k, v in params.items()}, _name=str(base["_name"]),
             _config=json.dumps({t: record["targets"][t]["best"] for t in a.targets}),
             _x_mean=x_mean, _y_mean=y_mean)
    print(f"wrote {out} and {log_path}")


if __name__ == "__main__":
    main()
