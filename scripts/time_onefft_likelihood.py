"""One FFT (modes summed in the time domain, phi_c fixed) vs one FFT per mode.

1. Agreement: ln L at fixed phi_c from likelihood_onefft against
   likelihood.log_likelihood(..., phi_c=...) at points scattered around the
   injection (different q, spins, sky, phase), and the templates themselves.
2. Cost per call, jitted and vmapped, at several batch sizes:
     marginalised   likelihood.log_likelihood (7 FFTs, phi_c on n_phi points): what PE uses now
     fixed, 7 FFTs  likelihood.log_likelihood(phi_c=...) (the per-mode route at one phase)
     fixed, 1 FFT   likelihood_onefft.log_likelihood_fixed_phase

Usage: PYTHONPATH=src python scripts/time_onefft_likelihood.py SURROGATE.npz INJECTION.npz --out t.json
           [--batches 1 64 512] [--repeats 10]
"""

from __future__ import annotations

import argparse
import json
import time

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from romjax import likelihood as L
from romjax.likelihood_onefft import detector_templates, log_likelihood_fixed_phase
from romjax.surrogate import Surrogate

KEYS = ("mtot", "q", "chi1", "chi2", "d_l", "cos_iota", "psi", "ra", "dec", "t_c")


def bench(f, args, repeats):
    jax.block_until_ready(f(*args))
    jax.block_until_ready(f(*args))
    r = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        jax.block_until_ready(f(*args))
        r.append(time.perf_counter() - t0)
    return float(np.median(r))


def scatter(truth, n, rng):
    """Points around the injection: small changes in every parameter, any phase."""
    p = {k: np.full(n, float(truth[k])) for k in KEYS}
    p["mtot"] *= 1 + 0.01 * rng.standard_normal(n)
    p["q"] = np.clip(p["q"] * (1 + 0.05 * rng.standard_normal(n)), 1.0, 7.9)
    for k in ("chi1", "chi2"):
        p[k] = np.clip(p[k] + 0.05 * rng.standard_normal(n), -0.95, 0.95)
    p["d_l"] *= 1 + 0.1 * rng.standard_normal(n)
    p["cos_iota"] = np.clip(p["cos_iota"] + 0.1 * rng.standard_normal(n), -1, 1)
    for k in ("psi", "ra", "dec"):
        p[k] = p[k] + 0.05 * rng.standard_normal(n)
    p["t_c"] = p["t_c"] + 1e-3 * rng.standard_normal(n)
    return {k: jnp.asarray(v) for k, v in p.items()}, jnp.asarray(rng.uniform(0, 2 * np.pi, n))


def check(sur, net, truth, f_pm, f_one, n_check, rng):
    """ln L and templates, one FFT vs per mode, at points scattered around the injection."""
    P, phi = scatter(truth, n_check, rng)
    args = (phi, *[P[k] for k in KEYS])
    l_pm, l_one = np.asarray(f_pm(*args)), np.asarray(f_one(*args))
    d = l_one - l_pm
    p0 = {k: P[k][0] for k in KEYS}
    h_one = detector_templates(sur, net, p0, phi[0])
    h_pm = L.signal_fd(sur, net, p0, phi[0])
    w = net.weight
    rel = float(jnp.sqrt(jnp.sum(jnp.abs(h_one - h_pm) ** 2 * w) / jnp.sum(jnp.abs(h_pm) ** 2 * w)))
    agree = {"n_points": n_check, "lnL_range": [float(l_pm.min()), float(l_pm.max())],
             "dlnL_max_abs": float(np.abs(d).max()), "dlnL_rms": float(np.sqrt(np.mean(d ** 2))),
             "template_rel_diff_weighted": rel}
    print(f"agreement over {n_check} points (ln L {l_pm.min():.1f} .. {l_pm.max():.1f}): "
          f"|d ln L| max {agree['dlnL_max_abs']:.2e}, rms {agree['dlnL_rms']:.2e}; "
          f"template relative difference {rel:.1e}", flush=True)
    return agree


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("surrogate")
    ap.add_argument("injection")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 64, 512])
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--n-check", type=int, default=64)
    ap.add_argument("--timing-only", action="store_true",
                    help="skip the agreement check (for a zeroed copy: scripts/make_timing_surrogate.py)")
    a = ap.parse_args()

    sur = Surrogate.load(a.surrogate)
    net, truth, _ = L.load_injection(a.injection)
    dev = jax.devices()[0]
    print(f"{dev.device_kind} | {len(sur.modes)} modes, {len(net.names)} detectors, "
          f"{net.times.shape[0]} samples, {net.freqs.shape[0]} frequencies", flush=True)
    rng = np.random.default_rng(0)

    f_pm = jax.jit(jax.vmap(lambda phic, *v: L.log_likelihood(sur, net, dict(zip(KEYS, v)), phi_c=phic)))
    f_one = jax.jit(jax.vmap(lambda phic, *v: log_likelihood_fixed_phase(sur, net, dict(zip(KEYS, v)), phic)))
    f_marg = jax.jit(jax.vmap(lambda *v: L.log_likelihood(sur, net, dict(zip(KEYS, v)))))

    # ---- 1. agreement ----
    if a.timing_only:
        agree = None
        print("timing only: agreement not checked", flush=True)
    else:
        agree = check(sur, net, truth, f_pm, f_one, a.n_check, rng)

    # ---- 2. cost ----
    result = {"device": dev.device_kind, "platform": dev.platform, "surrogate": a.surrogate,
              "agreement": agree, "us_per_call": {}}
    for B in a.batches:
        P, phi = scatter(truth, B, rng)
        args = (phi, *[P[k] for k in KEYS])
        t_marg = bench(f_marg, tuple(P[k] for k in KEYS), a.repeats) / B * 1e6
        t_pm = bench(f_pm, args, a.repeats) / B * 1e6
        t_one = bench(f_one, args, a.repeats) / B * 1e6
        result["us_per_call"][str(B)] = {"marginalised_7fft": t_marg, "fixed_phase_7fft": t_pm,
                                         "fixed_phase_1fft": t_one}
        print(f"batch {B:5d} | marginalised (7 FFTs) {t_marg:9.1f} | fixed phase, 7 FFTs {t_pm:9.1f} | "
              f"fixed phase, 1 FFT {t_one:9.1f} us/call  -> 1 FFT / marginalised {t_one / t_marg:.2f}",
              flush=True)
        json.dump(result, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
