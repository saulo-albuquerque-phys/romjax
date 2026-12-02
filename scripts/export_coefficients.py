"""Export one model's training set in coefficient space, for regressor studies.

Projects every kept system of the dataset onto the bases of a built model
(model_0_default by default), with the same filter, branch handling and
train/test split as `build`. The result (~50 MB instead of 6-16 GB of modes)
is all a regressor needs, so architecture searches can run anywhere -- a Colab
GPU in particular (scripts/tune_mlp.py).

Usage: python scripts/export_coefficients.py MODEL [--variant model_0_default]
Writes models/<MODEL>/coefficients_<variant>.npz:
    theta (N, 3), Y (N, K) coefficients, is_test (N,) bool,
    names, offsets, n_test, dataset, variant
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

from romjax.build import BuildConfig, prepare, split
from romjax.dataset import Dataset
from romjax.surrogate import Surrogate

sys.path.insert(0, os.path.dirname(__file__))
from build_model import MODEL_SETTINGS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--variant", default="model_0_default")
    ap.add_argument("--datasets", default="models/datasets.json")
    ap.add_argument("--out-root", default="models")
    a = ap.parse_args()
    d = os.path.join(a.out_root, a.model, a.variant)
    sur = Surrogate.load(os.path.join(d, "surrogate.npz"))
    if sur.representation.name != "coorbital" or sur.representation.pn_phase_order or sur.representation.amp_pn:
        raise SystemExit("export is written for the default representation")
    recorded = json.load(open(os.path.join(d, "config.json")))
    path = recorded.get("dataset") or json.load(open(a.datasets))[a.model]   # the build's own dataset
    ds = Dataset(path)
    built = recorded["build"]
    n_test = int(built.get("n_test", 300))
    cfg = BuildConfig(n_basis=int(built.get("n_basis", 1500)), n_test=n_test,
                      n_train=built.get("n_train"), test_from_row=built.get("test_from_row"),
                      **MODEL_SETTINGS.get(a.model, {}))
    keep, _, targets, _, _ = prepare(ds, cfg, log=print)
    tr, te = split(keep, cfg)          # the build's own training and test rows
    rows = np.concatenate([tr, te])
    bases = {n: np.asarray(sur.bases[n]) for n in sur.names}
    Y = np.empty((len(rows), sur.n_coefficients))
    for r, i in enumerate(rows):
        T = targets(i)
        Y[r] = np.concatenate([bases[n] @ T[n] for n in sur.names])
        if (r + 1) % 1000 == 0:
            print(f"  {r + 1}/{len(rows)} projected", flush=True)
    is_test = np.zeros(len(rows), bool); is_test[len(tr):] = True
    out = os.path.join(a.out_root, a.model, f"coefficients_{a.variant}.npz")
    np.savez(out, theta=ds.theta[rows], Y=Y, is_test=is_test, names=np.array(sur.names),
             offsets=np.array(sur.offsets), n_test=int(is_test.sum()), rows=rows, dataset=path, variant=a.variant)
    print(f"wrote {out}: {len(rows)} systems x {Y.shape[1]} coefficients ({is_test.sum()} test)")


if __name__ == "__main__":
    main()
