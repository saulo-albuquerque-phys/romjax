"""Cost of one likelihood with different JAX waveforms inside the SAME jim likelihood, same data, same device.

jim's TransientLikelihoodFD (jimgw 0.6.1) on the paper injection (H1, L1, V1, 20 Hz - 1 kHz), with
  romjax  : the SEOBNRv5HM surrogate through romjax.jim.RomjaxWaveform (7 modes)
  XHM     : ripple's IMRPhenomXHM (aligned spins, higher modes)
  XAS     : ripple's IMRPhenomXAS (aligned spins, (2,2) only)
plus romjax's own one-FFT likelihood (likelihood_onefft.log_likelihood_fixed_phase) for reference.
Each is jitted and vmapped over a batch of parameter points near the injection; microseconds per likelihood,
median of repeats, after compilation. Also the cost of the gradient of the log-likelihood (jax.grad, vmapped).

    PYTHONPATH=src python scripts/time_jim_waveforms.py --surrogate models/S/surrogate.npz \
        --data data/pe/seobnrv5hm_injection.npz --out out/time_jim_waveforms.json
"""
from __future__ import annotations

import argparse
import json
import time

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
from jimgw.core.single_event.data import Data, PowerSpectrum
from jimgw.core.single_event.detector import get_detector_preset
from jimgw.core.single_event.likelihood import TransientLikelihoodFD
from jimgw.core.single_event.waveform import RippleIMRPhenomXAS, RippleIMRPhenomXHM

from romjax import likelihood as RL
from romjax.jim import RomjaxWaveform
from romjax.likelihood_onefft import log_likelihood_fixed_phase
from romjax.surrogate import Surrogate


def bench(fn, x, repeats):
    jax.block_until_ready(fn(x))
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter(); jax.block_until_ready(fn(x)); ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--surrogate", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 64, 250, 512])
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--grad", action="store_true", help="also time gradients (compiling IMRPhenomXHM's took > 45 min on the A100's host)")
    a = ap.parse_args()

    sur = Surrogate.load(a.surrogate)
    net, truth, meta = RL.load_injection(a.data)
    d = np.load(a.data)
    gps, t_ref, dt = float(d["gps"]), float(d["t_ref"]), float(d["dt"])
    freqs, n = d["freqs"], len(d["times"])
    preset = get_detector_preset()
    dets = []
    for k, name in enumerate(d["names"]):
        det = preset[str(name)]
        det.set_data(Data.from_fd(jnp.asarray(d["data_fd"][k]), jnp.asarray(freqs), start_time=gps - t_ref,
                                  trigger_time=gps, name=str(name)))
        psd = np.where(np.isfinite(d["psd"][k]), d["psd"][k], 1e10)
        det.set_psd(PowerSpectrum(jnp.asarray(psd), jnp.asarray(freqs), name=str(name)))
        dets.append(det)
    f_lo, f_hi = float(d["f_low"]), float(d["f_high"])
    wfs = {"romjax": RomjaxWaveform(sur, duration=n * dt, sampling_frequency=1.0 / dt, t_peak=t_ref),
           "XHM": RippleIMRPhenomXHM(f_ref=20.0), "XAS": RippleIMRPhenomXAS(f_ref=20.0)}
    likes = {k: TransientLikelihoodFD(dets, w, f_min=f_lo, f_max=f_hi) for k, w in wfs.items()}

    names = ["M_c", "eta", "s1_z", "s2_z", "d_L", "phase_c", "iota", "ra", "dec", "psi", "t_c"]
    q, m = truth["q"], truth["mtot"]
    eta = q / (1 + q) ** 2
    x0 = np.array([m * eta ** 0.6, eta, truth["chi1"], truth["chi2"], truth["d_l"], 0.8,
                   np.arccos(truth["cos_iota"]), truth["ra"], truth["dec"], truth["psi"], truth["t_c"] - t_ref])
    scale = np.array([0.3, 0.003, 0.05, 0.05, 30.0, 0.2, 0.05, 0.01, 0.01, 0.05, 1e-4])
    rng = np.random.default_rng(0)
    rows = []
    print(f"device {jax.devices()[0].device_kind}", flush=True)
    for B in a.batches:
        X = jnp.asarray(x0 + scale * rng.standard_normal((B, len(names))))
        r = dict(batch=B)
        for k, like in likes.items():
            f = lambda x, like=like: like.evaluate(dict(zip(names, x)))
            try:
                r[k] = 1e6 * bench(jax.jit(jax.vmap(f)), X, a.repeats) / B
                if a.grad:
                    r[k + "_grad"] = 1e6 * bench(jax.jit(jax.vmap(jax.grad(f))), X, a.repeats) / B
            except Exception as e:
                r[k] = r[k + "_grad"] = None
                print(f"  {k} batch {B}: {type(e).__name__}: {str(e)[:160]}", flush=True)

        def ours(x):
            p = dict(mtot=(x[0] / x[1] ** 0.6), q=((1 - 2 * x[1] + jnp.sqrt(1 - 4 * x[1])) / (2 * x[1])),
                     chi1=x[2], chi2=x[3], d_l=x[4], cos_iota=jnp.cos(x[6]), ra=x[7], dec=x[8], psi=x[9],
                     t_c=x[10] + t_ref)
            return log_likelihood_fixed_phase(sur, net, p, x[5])
        r["romjax_onefft"] = 1e6 * bench(jax.jit(jax.vmap(ours)), X, a.repeats) / B
        rows.append(r)
        print(f"  batch {B:4d}: " + "  ".join(f"{k} {v:8.1f}" for k, v in r.items() if k != "batch" and v is not None)
              + "  us per likelihood (or gradient)", flush=True)
    json.dump(dict(device=jax.devices()[0].device_kind, rows=rows), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
