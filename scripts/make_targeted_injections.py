"""Two harder injections for the surrogate's bias check, made with SEOBNRv5HM itself (as make_pp_injections.py).

Both keep the paper injection's network, PSDs, sky position, orientation, time and phase
(data/pe/seobnrv5hm_injection.npz); the distance is set for the requested network SNR:

  snr100  the paper injection's source (M = 120, q = 2.5, chi = 0.4, -0.2) at SNR 100
  kink    a source ON SEOBNRv5HM's merger-ringdown attachment switch (q = 5, chi1 = 0.517, chi2 = -0.6,
          M = 120; the upper edge of the clamped branch, paper Sec. VI A), at SNR 25

Noise: Gaussian, from the network's PSD, seed 20000 + k. Output: <out-dir>/<label>.npz in the shared format
(likelihood.load_injection reads it; scripts/run_pe.py recovers it with the surrogate on a GPU).

    PYTHONPATH=src python scripts/make_targeted_injections.py --out-dir data/pe/targeted
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os

import jax
jax.config.update("jax_enable_x64", True)
import numpy as np

from romjax import likelihood as L
from romjax import sources as SRC
from romjax.grid import DEFAULT_GRID
from romjax.likelihood_onefft import detector_templates, optimal_snr_fixed_phase

_spec = importlib.util.spec_from_file_location("gen", os.path.join(os.path.dirname(__file__), "generate_dataset.py"))
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)

CASES = {
    "snr100": dict(intrinsic=dict(mtot=120.0, q=2.5, chi1=0.4, chi2=-0.2), snr=100.0),
    "kink": dict(intrinsic=dict(mtot=120.0, q=5.0, chi1=0.517, chi2=-0.6), snr=25.0),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--network", default="data/pe/seobnrv5hm_injection.npz")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--cases", nargs="+", default=list(CASES))
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    model = "SEOBNRv5HM"
    modes = [tuple(m) for m in SRC.DEFAULT_MODES[model]]
    settings = SRC.BEST_SETTINGS[model]
    exact = L.SourceModes(modes, DEFAULT_GRID, lambda th: gen.modes_on_grid(model, th, modes, settings)[0])
    tmpl = np.load(a.network, allow_pickle=False)
    net0, base, meta0 = L.load_injection(a.network)
    phi_c = float(json.loads(str(tmpl["meta"]))["phi_c"])
    for k, label in enumerate(a.cases):
        c = CASES[label]
        params = dict(base)
        params.pop("sin_dec", None)
        params.update(c["intrinsic"])
        snr1 = float(optimal_snr_fixed_phase(exact, net0, params, phi_c))
        params["d_l"] = float(params["d_l"] * snr1 / c["snr"])
        sig = np.asarray(detector_templates(exact, net0, params, phi_c))
        snr = float(optimal_snr_fixed_phase(exact, net0, params, phi_c))
        rng = np.random.default_rng(20_000 + k)
        data = sig + L.gaussian_noise_fd(net0, rng)
        truth = dict(params, sin_dec=float(np.sin(params["dec"])), phi_c=phi_c)
        path = os.path.join(a.out_dir, f"{label}.npz")
        np.savez_compressed(
            path, names=tmpl["names"], gps=tmpl["gps"], dt=tmpl["dt"], t_ref=tmpl["t_ref"],
            f_low=tmpl["f_low"], f_high=tmpl["f_high"], freqs=tmpl["freqs"], times=tmpl["times"], psd=tmpl["psd"],
            data_fd=data, truth=json.dumps(truth),
            meta=json.dumps(dict(label=label, phi_c=phi_c, injected_snr=snr, noise_seed=20_000 + k, model=model,
                                 settings=SRC.format_settings(settings), source=gen.source_version(model),
                                 network=os.path.basename(a.network))))
        print(f"{label}: SNR {snr:.1f}, d_L {params['d_l']:.0f} Mpc, {c['intrinsic']} -> {path}", flush=True)


if __name__ == "__main__":
    main()
