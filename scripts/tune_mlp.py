"""Architecture search for the MLP regressor on an exported coefficient set.

Random search with successive halving: `--trials` random configurations are
trained for `--rungs[0]` steps, the best third continue (retrained from
scratch, so each has a full learning-rate schedule) at the next budget, and so
on. Ranking uses the MLP's own validation split, carved out of the TRAINING
systems: the test systems are never used to choose. The survivors are then
scored on the test systems in coefficient space, next to the TPS interpolant
fitted to the same training systems, so the comparison is like for like.

The score is the weighted coefficient loss the MLP trains on: per target, the
squared L2 error of the reconstructed target relative to its variance,
averaged over targets (orthonormal bases make coefficient error = function
error). The exact waveform mismatch of the winner comes from rebuilding it
with scripts/build_model.py MODEL model_9_mlp_tuned.

Usage: python scripts/tune_mlp.py models/SEOBNRv5HM/coefficients_model_0_default.npz
       [--trials 48] [--rungs 4000 16000 64000] [--out models/SEOBNRv5HM/mlp_search]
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

SPACE = dict(width=[128, 256, 512, 1024], depth=[2, 3, 4, 6], activation=["tanh", "gelu", "silu"],
             split=[False, True], lr=[3e-4, 1e-3, 3e-3], weight_decay=[0.0, 1e-5, 1e-4],
             batch=[256, 512, 1024])


def sample(rng):
    return {k: v[rng.integers(len(v))] for k, v in SPACE.items()}


def to_builtin(c):
    return {k: (v.item() if hasattr(v, "item") else v) for k, v in c.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("coefficients")
    ap.add_argument("--trials", type=int, default=48)
    ap.add_argument("--rungs", type=int, nargs="+", default=[4000, 16000, 64000])
    ap.add_argument("--keep", type=float, default=1 / 3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-tps", action="store_true", help="skip the TPS baseline")
    ap.add_argument("--precision", default="float64", choices=["float32", "float64"],
                    help="MLP training dtype (float32 on Colab T4/L4; float64 on A100 or CPU)")
    a = ap.parse_args()
    out = a.out or os.path.join(os.path.dirname(a.coefficients), "mlp_search")
    os.makedirs(out, exist_ok=True)
    print(f"device: {jax.devices()[0].device_kind}")

    d = np.load(a.coefficients)
    tr, te = ~d["is_test"], d["is_test"]
    offsets = [tuple(int(v) for v in o) for o in d["offsets"]]
    X = varma_coordinates_np(d["theta"]); Y = d["Y"]
    x_mean, x_std = X[tr].mean(0), X[tr].std(0)
    y_mean, y_std = Y[tr].mean(0), Y[tr].std(0) + 1e-14
    Xs, Ys = (X - x_mean) / x_std, (Y - y_mean) / y_std
    w = np.empty(Y.shape[1])
    for lo, hi in offsets:
        w[lo:hi] = y_std[lo:hi] ** 2 / np.sum(y_std[lo:hi] ** 2) / len(offsets)

    def test_scores(name, params):
        f = jax.jit(jax.vmap(lambda x: predict_fn(name)(params, x)))
        pred = np.asarray(f(jnp.asarray(Xs[te])))
        err = (pred - Ys[te]) ** 2 * w                          # (n_test, K)
        per_sys = err.sum(1)
        per_target = {str(n): float(np.median(err[:, lo:hi].sum(1) * len(offsets)))
                      for n, (lo, hi) in zip(d["names"], offsets)}
        return dict(test_loss_mean=float(per_sys.mean()), test_loss_median=float(np.median(per_sys)),
                    test_loss_max=float(per_sys.max()), per_target_median=per_target)

    results = {"coefficients": a.coefficients, "space": SPACE, "rungs": a.rungs, "trials": []}
    # resume: the configurations are drawn from the seed, so an interrupted
    # search replays identically; reuse every trial already in trials.json
    # (same rung, same configuration) instead of training it again
    prev, tj = [], os.path.join(out, "trials.json")
    if os.path.exists(tj):
        with open(tj) as f:
            old = json.load(f)
        if old.get("rungs") == a.rungs and old.get("space") == SPACE:
            prev = old["trials"]
            if "tps" in old:
                results["tps"] = old["tps"]
            print(f"resuming: {len(prev)} trials already done")
    if not a.no_tps and "tps" not in results:
        t0 = time.time()
        p = TPSRBF().fit(Xs[tr], Ys[tr], log=None)
        results["tps"] = {**test_scores("tps", p), "fit_s": time.time() - t0}
        print(f"TPS baseline: test loss median {results['tps']['test_loss_median']:.2e}, "
              f"max {results['tps']['test_loss_max']:.2e}", flush=True)

    rng = np.random.default_rng(a.seed)
    alive = [sample(rng) for _ in range(a.trials)]
    for r, steps in enumerate(a.rungs):
        scored = []
        for k, c in enumerate(alive):
            hit = [t for t in prev if t["rung"] == r and {kk: t[kk] for kk in SPACE} == to_builtin(c)]
            if hit:
                results["trials"].append(hit[0]); scored.append((hit[0]["val"], c))
                continue
            t0 = time.time()
            m = MLP(steps=steps, seed=a.seed, precision=a.precision, **c)
            p = m.fit(Xs[tr], Ys[tr], log=None, out_weight=w, offsets=offsets)
            rec = {"rung": r, "steps": steps, **to_builtin(c), "val": float(m._last_val),
                   "time_s": time.time() - t0}
            if r == len(a.rungs) - 1:
                rec.update(test_scores(m.name, p))
                np.savez(os.path.join(out, f"final_{k}.npz"), **{kk: np.asarray(v) for kk, v in p.items()})
            results["trials"].append(rec); scored.append((rec["val"], c))
            print(f"rung {r} ({steps} steps) {k + 1}/{len(alive)}: val {rec['val']:.2e}  {to_builtin(c)}  "
                  f"{rec['time_s']:.0f} s", flush=True)
            with open(os.path.join(out, "trials.json"), "w") as f:
                json.dump(results, f, indent=1)
        scored.sort(key=lambda s: s[0])
        if r < len(a.rungs) - 1:
            alive = [c for _, c in scored[:max(1, int(np.ceil(len(scored) * a.keep)))]]

    final = [t for t in results["trials"] if t["rung"] == len(a.rungs) - 1]
    best = min(final, key=lambda t: t["val"])
    cfg = {k: best[k] for k in SPACE} | {"steps": best["steps"], "precision": a.precision}
    results["best"] = cfg
    with open(os.path.join(out, "trials.json"), "w") as f:
        json.dump(results, f, indent=1)
    with open(os.path.join(os.path.dirname(a.coefficients), "mlp_tuned.json"), "w") as f:
        json.dump(cfg, f, indent=1)
    print(f"best (by validation): {cfg}\n  test loss median {best['test_loss_median']:.2e} "
          f"max {best['test_loss_max']:.2e}"
          + (f"  | TPS median {results['tps']['test_loss_median']:.2e} max {results['tps']['test_loss_max']:.2e}"
             if "tps" in results else ""))


if __name__ == "__main__":
    main()
