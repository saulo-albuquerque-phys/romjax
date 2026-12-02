"""The PP test's injections, made with the source model itself (no GPU needed; pySEOBNR must be installed).

For each index i, draws (theta, phi_c) from the PE prior with seed 10000 + i, makes the signal from
the model's own modes (likelihood.SourceModes: the same, bilby-validated assembly the surrogate uses),
adds Gaussian noise from the network's PSD with the same generator, and writes
<out-dir>/pp_inj_<i>.npz in the shared segment format (likelihood.load_injection reads it), with
the truth, phi_c and the optimal SNR. scripts/pp_test.py --injections <out-dir> then recovers them
with the surrogate on a GPU, so the GPU runtime needs no waveform-model code.

    PYTHONPATH=src python scripts/make_pp_injections.py --out-dir data/pp/injections --start 0 --stop 100
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os

import jax
jax.config.update("jax_enable_x64", True)
import numpy as np

from romjax.likelihood_onefft import detector_templates, optimal_snr_fixed_phase
from romjax import likelihood as L
from romjax import sampling as S
from romjax import sources as SRC
from romjax.grid import DEFAULT_GRID

_spec = importlib.util.spec_from_file_location("gen", os.path.join(os.path.dirname(__file__), "generate_dataset.py"))
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="SEOBNRv5HM")
    ap.add_argument("--network", default="data/pe/seobnrv5hm_injection.npz", help="detectors, PSDs, GMST, segment")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stop", type=int, default=100)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    modes = [tuple(m) for m in SRC.DEFAULT_MODES[a.model]]
    settings = SRC.BEST_SETTINGS[a.model]
    exact = L.SourceModes(modes, DEFAULT_GRID, lambda th: gen.modes_on_grid(a.model, th, modes, settings)[0])
    tmpl = np.load(a.network, allow_pickle=False)
    net0, _, _ = L.load_injection(a.network)
    prior = S.Prior.default(t_c=(net0.t_ref - 0.05, net0.t_ref + 0.05))
    print(f"injections with {a.model} {settings} on {net0.names} -> {a.out_dir}", flush=True)

    for i in range(a.start, a.stop):
        path = os.path.join(a.out_dir, f"pp_inj_{i:03d}.npz")
        if os.path.exists(path):
            continue
        rng = np.random.default_rng(10_000 + i)
        x = prior.sample(rng, 1)[0]
        params = {k: float(v) for k, v in S.to_physical(x, prior.names).items()}
        phi_c = params.pop("phi_c")
        # the exact real-strain spectrum (one FFT of h+ + i hx), as the likelihood uses
        sig = np.asarray(detector_templates(exact, net0, params, phi_c))
        snr = float(optimal_snr_fixed_phase(exact, net0, params, phi_c))
        data = sig + L.gaussian_noise_fd(net0, rng)
        truth = dict(params, sin_dec=float(x[prior.names.index("sin_dec")]), phi_c=phi_c)
        np.savez_compressed(
            path + ".part.npz", names=tmpl["names"], gps=tmpl["gps"], dt=tmpl["dt"], t_ref=tmpl["t_ref"],
            f_low=tmpl["f_low"], f_high=tmpl["f_high"], freqs=tmpl["freqs"], times=tmpl["times"], psd=tmpl["psd"],
            data_fd=data, truth=json.dumps(truth),
            meta=json.dumps(dict(index=i, phi_c=phi_c, injected_snr=snr, noise_seed=10_000 + i, model=a.model,
                                 settings=SRC.format_settings(settings), source=gen.source_version(a.model),
                                 network=os.path.basename(a.network))))
        os.replace(path + ".part.npz", path)
        print(f"  {i:3d}: SNR {snr:5.1f}  M {params['mtot']:6.1f}  q {params['q']:4.2f}  d_L {params['d_l']:6.0f}",
              flush=True)


if __name__ == "__main__":
    main()
