"""Reweight a surrogate posterior with the source model's own likelihood (the surrogate's bias, directly).

For n posterior samples of a surrogate PE run (scripts/run_pe.py output), the log-likelihood is computed
twice with the same one-FFT assembly (likelihood_onefft.log_likelihood_fixed_phase, validated against bilby
to 0.002 nats): with the surrogate, and with the source model itself (likelihood.SourceModes around
generate_dataset.modes_on_grid, the dataset's settings). The weights w = L_model / L_surrogate then give

  efficiency   ESS(w) / n: 1 means the surrogate posterior IS the model's posterior for these data
  ln <w>       ln Z_model - ln Z_surrogate (the evidence ratio)
  shifts       reweighted minus original median, per parameter, in units of the posterior sd

No bilby run is needed: the model is called only at the n samples.

    PYTHONPATH=src python scripts/reweight_true_model.py --pe out/pe_snr100.npz --data data/pe/targeted/snr100.npz \
        --surrogate models/SEOBNRv5HM/model_0_default_ladder_24k/surrogate.npz --n 2000 --out results/reweight_snr100.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import multiprocessing as mp
import os
import time

import numpy as np

_STATE = {}


def _init(data, model):
    import jax
    jax.config.update("jax_enable_x64", True)
    jax.config.update("jax_platforms", "cpu")
    from romjax import likelihood as L
    from romjax import sources as SRC
    from romjax.grid import DEFAULT_GRID
    spec = importlib.util.spec_from_file_location("gen", os.path.join(os.path.dirname(__file__), "generate_dataset.py"))
    gen = importlib.util.module_from_spec(spec); spec.loader.exec_module(gen)
    modes = [tuple(m) for m in SRC.DEFAULT_MODES[model]]
    settings = SRC.BEST_SETTINGS[model]
    _STATE["exact"] = L.SourceModes(modes, DEFAULT_GRID, lambda th: gen.modes_on_grid(model, th, modes, settings)[0])
    _STATE["net"], _, _ = L.load_injection(data)


def _lnl_model(args):
    from romjax.likelihood_onefft import log_likelihood_fixed_phase
    params, phi = args
    try:
        return float(log_likelihood_fixed_phase(_STATE["exact"], _STATE["net"], params, phi))
    except Exception as e:      # a model failure is reported, not hidden
        return float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pe", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--surrogate", required=True)
    ap.add_argument("--model", default="SEOBNRv5HM")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--procs", type=int, default=7)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import jax
    jax.config.update("jax_enable_x64", True)
    from romjax import likelihood as L
    from romjax.likelihood_onefft import log_likelihood_fixed_phase
    from romjax.surrogate import Surrogate

    pe = np.load(a.pe, allow_pickle=True)
    names = [str(x) for x in pe["names"]]
    X = pe["samples"]
    if "phi_c" not in names:
        raise SystemExit("the PE run must have phi_c sampled (its samples carry phi_c)")
    rng = np.random.default_rng(1)
    idx = rng.choice(len(X), min(a.n, len(X)), replace=False)
    pts = []
    for i in idx:
        p = {k: float(X[i, names.index(k)]) for k in names}
        if "dec" not in p:
            p["dec"] = float(np.arcsin(p["sin_dec"]))
        phi = p.pop("phi_c")
        pts.append((p, phi))

    sur = Surrogate.load(a.surrogate)
    net, truth, meta = L.load_injection(a.data)
    f_sur = jax.jit(lambda p, ph: log_likelihood_fixed_phase(sur, net, p, ph))
    t0 = time.time()
    l_sur = np.array([float(f_sur(p, ph)) for p, ph in pts])
    print(f"surrogate lnL at {len(pts)} samples: {time.time() - t0:.0f} s", flush=True)
    t0 = time.time()
    with mp.get_context("spawn").Pool(a.procs, initializer=_init, initargs=(a.data, a.model)) as pool:
        l_mod = np.array(pool.map(_lnl_model, pts, chunksize=8))
    print(f"model lnL at {len(pts)} samples: {time.time() - t0:.0f} s ({np.isnan(l_mod).sum()} failed)", flush=True)

    ok = np.isfinite(l_mod)
    dl = (l_mod - l_sur)[ok]
    lw = dl - dl.max()
    w = np.exp(lw); w /= w.sum()
    ess = 1.0 / np.sum(w**2)
    lnw = float(np.log(np.mean(np.exp(dl - dl.max()))) + dl.max())
    Xs = X[idx][ok]
    shifts = {}
    for j, k in enumerate(names):
        v = Xs[:, j]
        o = np.argsort(v); c = np.cumsum(w[o])
        med_w = float(np.interp(0.5, c / c[-1], v[o]))
        shifts[k] = (med_w - float(np.median(v))) / float(np.std(v))
    out = dict(pe=a.pe, data=a.data, n=int(ok.sum()), efficiency=float(ess / ok.sum()), ln_mean_w=lnw,
               dlnL=dict(mean=float(dl.mean()), sd=float(dl.std()), min=float(dl.min()), max=float(dl.max())),
               max_weight=float(w.max()), median_shift_in_sd=shifts, truth=truth, injected_snr=meta.get("injected_snr"))
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"lnL_model - lnL_surrogate: mean {dl.mean():+.3f}, sd {dl.std():.3f}, range [{dl.min():+.3f}, {dl.max():+.3f}]")
    print(f"reweighting efficiency {ess / ok.sum():.3f}, ln<w> = lnZ_model - lnZ_sur = {lnw:+.3f}, max weight {w.max():.4f}")
    print("median shift / sd: " + ", ".join(f"{k} {v:+.3f}" for k, v in shifts.items()))


if __name__ == "__main__":
    main()
