"""Build one named variant of one waveform model into models/<MODEL>/<variant>/.

Each variant changes as few stages as possible from model_0_default, so every
difference in models/SUMMARY.md is attributable to the stage that changed.

Usage: python scripts/build_model.py MODEL VARIANT [--datasets models/datasets.json]
       python scripts/build_model.py --list
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from romjax.build import BuildConfig, build
from romjax.grid import Downsample
from romjax.reduction import PCA
from romjax.regression import GPR, MLP, predict_fn
from romjax.representation import CoorbitalAmpPhase

PN = CoorbitalAmpPhase(pn_phase_order=2.0, amp_pn=True)

VARIANTS = {
    "model_0_default": {},
    "model_1_downsampling": dict(sampling=Downsample()),
    "model_2_amp_pha_pn_res": dict(representation=PN),
    "model_3_downsampling_amp_pha_pn_res": dict(sampling=Downsample(), representation=PN),
    "model_4_pca": dict(reducer=PCA(tol=1e-12)),        # PCA at the greedy's tolerance
    "model_5_gpr": dict(regressor=GPR()),
    "model_6_mlp": dict(regressor=MLP()),
    # MLGW's recipe on our data: downsampled, PN residuals, PCA, a network
    "model_7_mlgw_like": dict(sampling=Downsample(), representation=PN, reducer=PCA(tol=1e-12),
                              regressor=MLP()),
    # PCA with exactly the greedy's per-target sizes (read from model_0_default):
    # equal evaluation cost, so only the accuracy differs
    "model_8_pca_matched": dict(reducer="pca_matched"),
    # the architecture chosen by scripts/tune_mlp.py (models/<MODEL>/mlp_tuned.json)
    "model_9_mlp_tuned": dict(regressor="mlp_tuned"),
    # the same, trained for twice the steps (always trained fresh): is the MLP step-limited?
    "model_9_mlp_tuned_2x": dict(regressor="mlp_tuned_2x"),
    # model_9 with the A22/P22 networks retuned per target under the mismatch-weighted
    # loss (scripts/tune_mlp_targets.py -> models/<MODEL>/mlp_targets_params.npz)
    "model_10_mlp_targets": dict(regressor="mlp_targets"),
}



@dataclass(frozen=True)
class Pretrained:
    """A regressor whose params were trained elsewhere (scripts/train_mlp.py on a GPU).

    `fit` loads them instead of training and logs their weighted loss on the
    build's training data, which is the check that both sides standardised
    the same way (it should match the training loss reported on the GPU).
    """
    path: str
    name: str = "mlp"

    def fit(self, X, Y, log=print, out_weight=None, offsets=None):
        d = np.load(self.path)
        params = {k: jnp.asarray(d[k]) for k in d.files if not k.startswith("_")}
        if d["_y_mean"].shape[0] != Y.shape[1]:
            raise ValueError(f"{self.path}: {d['_y_mean'].shape[0]} outputs, the build has {Y.shape[1]}")
        f = jax.jit(jax.vmap(lambda x: predict_fn(self.name)(params, x)))
        w = np.ones(Y.shape[1]) / Y.shape[1] if out_weight is None else out_weight
        err = ((np.asarray(f(jnp.asarray(X))) - Y) ** 2 * w).sum(1)
        if log:
            log(f"pretrained {self.name} from {self.path} ({d['_config']}): "
                f"training loss median {np.median(err):.2e}, mean {err.mean():.2e}")
        return params


# per-model settings that are part of the model, not of the variant
MODEL_SETTINGS = {"TEOBResumS": dict(quality_filter="attachment")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?"); ap.add_argument("variant", nargs="?")
    ap.add_argument("--datasets", default="models/datasets.json")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--n-basis", type=int, default=1500)
    ap.add_argument("--n-test", type=int, default=300)
    ap.add_argument("--n-train", type=int, default=None, help="train on what the filter keeps of the first N rows (dataset ladders)")
    ap.add_argument("--test-from-row", type=int, default=None, help="rows from here on are the test set")
    ap.add_argument("--dataset", default=None, help="dataset path (default: datasets.json[MODEL])")
    ap.add_argument("--tag", default=None, help="suffix of the output directory, e.g. ladder_6k")
    ap.add_argument("--out-root", default="models")
    a = ap.parse_args()
    if a.list:
        for k, v in VARIANTS.items():
            print(f"{k:40s} {v}")
        return

    if a.dataset:
        dataset = a.dataset
    else:
        with open(a.datasets) as f:
            dataset = json.load(f)[a.model]
    out = os.path.join(a.out_root, a.model, a.variant + (f"_{a.tag}" if a.tag else ""))
    os.makedirs(out, exist_ok=True)
    logf = open(os.path.join(out, "build.log"), "w")

    def log(msg):
        print(msg, flush=True); logf.write(msg + "\n"); logf.flush()

    opts = {**MODEL_SETTINGS.get(a.model, {}), **VARIANTS[a.variant]}
    if opts.get("reducer") == "pca_matched":
        with open(os.path.join(a.out_root, a.model, "model_0_default", "report.json")) as f:
            sizes = json.load(f)["basis_sizes_new" if "basis_sizes_new" in open(f.name).read() else "basis_sizes"]
        opts["reducer"] = PCA(n=sizes, tol=None)
    if opts.get("regressor") == "mlp_targets":
        trained = os.path.join(a.out_root, a.model, "mlp_targets_params.npz")
        opts["regressor"] = Pretrained(trained, str(np.load(trained)["_name"]))
    if opts.get("regressor") == "mlp_tuned":
        trained = os.path.join(a.out_root, a.model, "mlp_tuned_params.npz")
        if os.path.exists(trained):         # trained on a GPU by scripts/train_mlp.py
            opts["regressor"] = Pretrained(trained, str(np.load(trained)["_name"]))
        else:
            with open(os.path.join(a.out_root, a.model, "mlp_tuned.json")) as f:
                opts["regressor"] = MLP(**json.load(f))
    if opts.get("regressor") == "mlp_tuned_2x":
        with open(os.path.join(a.out_root, a.model, "mlp_tuned.json")) as f:
            kw = json.load(f)
        opts["regressor"] = MLP(**{**kw, "steps": 2 * kw["steps"]})
    cfg = BuildConfig(n_basis=a.n_basis, n_test=a.n_test, n_train=a.n_train, test_from_row=a.test_from_row, **opts)
    log(f"{a.model} / {a.variant}\n{json.dumps(cfg.record(), default=str)}")
    t0 = time.time()
    sur, report = build(dataset, cfg, log=log)
    report["timings"]["build_s"] = time.time() - t0
    sur.save(os.path.join(out, "surrogate.npz"))
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump({"model": a.model, "variant": a.variant, "dataset": dataset,
                   "build": sur.config, "provenance": sur.provenance}, f, indent=1, default=str)
    summary = {"n_coefficients": sur.n_coefficients,
               "basis_sizes": {n: int(sur.bases[n].shape[0]) for n in sur.names},
               "n_excluded": len(report["excluded"]), "timings": report["timings"],
               "held_out": {str(k): v for k, v in report.items() if isinstance(v, dict) and "median" in v},
               "n_train": int(report["n_train_kept"]), "n_train_rows": a.n_train,
               "test_rows": [int(i) for i in report["idx_test"]],
               "per_system": report["per_system"]}
    with open(os.path.join(out, "report.json"), "w") as f:
        json.dump(summary, f, indent=1)
    log(f"done in {report['timings']['build_s']:.0f} s: {sur.n_coefficients} coefficients, "
        f"h+ median {summary['held_out']['h+ all modes']['median']:.2e}")


if __name__ == "__main__":
    main()
