"""Parameter estimation with a romjax surrogate: nested slice sampling on one analysis segment.

The segment is an npz (data, PSD, detectors, GPS, t_ref; read by
romjax.likelihood.load_injection), the format the bilby runs exported, so both pipelines analyse
the same bytes. Prior: mtot 85-200 Msun (detector frame; --mtot, GW150914 55-120), q 1-8, |chi| < 0.8,
d_L^2 on 100-3000 Mpc, isotropic sky and orientation, psi in [0, pi), t_c within
+-0.05 s of the segment's reference, phi_c uniform on [0, 2 pi): eleven parameters, with the
one-FFT likelihood of romjax.likelihood_onefft. --marginalise-phase restores the earlier setting
(ten parameters, phi_c marginalised on a grid over per-mode FFTs), to reproduce older runs.

Writes --out (npz): equally weighted samples in physical parameters, ln Z, wall time,
ESS, likelihood calls and the settings.

    PYTHONPATH=src python scripts/run_pe.py --data seg.npz \
        --surrogate models/SEOBNRv5HM/model_0_default_ladder_24k/surrogate.npz --out pe.npz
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
from romjax import sampling as S
from romjax.surrogate import Surrogate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--surrogate", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-live", type=int, default=1000)
    ap.add_argument("--num-delete", type=int, default=250)
    ap.add_argument("--num-inner", type=int, default=40)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--snr", type=float, default=None, help="sizes the phi_c grid; default: from the file's metadata, else 25")
    ap.add_argument("--n-resample", type=int, default=20000)
    ap.add_argument("--mtot", type=float, nargs=2, default=(85.0, 200.0), help="detector-frame total mass prior (GW150914: 55 120)")
    ap.add_argument("--d-l", type=float, nargs=2, default=(100.0, 3000.0))
    ap.add_argument("--max-iter", type=int, default=5000, help="a cap for smoke tests; a real run stops on dlogz")
    ap.add_argument("--marginalise-phase", action="store_true",
                    help="the earlier setting: phi_c marginalised on a grid (10 parameters, one FFT per mode)")
    ap.add_argument("--sample-phase", action="store_true", help="the default; kept so older commands still run")
    ap.add_argument("--phase-psi-combos", action="store_true",
                    help="sample phi_c +- psi instead of phi_c and psi (near face-on/off events)")
    ap.add_argument("--time-at", default=None, help="sample the arrival time at this detector (e.g. H1) instead of t_c")
    a = ap.parse_args()

    sur = Surrogate.load(a.surrogate)
    net, truth, meta = L.load_injection(a.data)
    snr = a.snr or float(meta.get("injected_snr", meta.get("network_snr", 25.0)))
    n_phi = L.n_phi_for(snr)
    prior = S.Prior.default(mtot=tuple(a.mtot), d_l=tuple(a.d_l), t_c=(net.t_ref - 0.05, net.t_ref + 0.05),
                            sample_phase=not a.marginalise_phase, phase_psi_combos=a.phase_psi_combos,
                            time_at=a.time_at)
    print(f"device {jax.devices()[0].device_kind} | {sur.describe()}\n"
          f"data {a.data}: {net.names}, SNR ~{snr:.1f}, "
          + (f"phi_c marginalised on {n_phi} points" if a.marginalise_phase else "phi_c sampled (one FFT per likelihood)"),
          flush=True)

    lp, ll = S.make_logprior_loglike(sur, net, prior, n_phi=n_phi)
    # cost of one likelihood at the batch the sampler uses (num_delete particles per inner step)
    u0 = S.sample_prior_unconstrained(prior, a.num_delete, np.random.default_rng(0))
    f = jax.jit(jax.vmap(ll))
    jax.block_until_ready(f(u0))
    t0 = time.perf_counter()
    for _ in range(10):
        jax.block_until_ready(f(u0))
    us_per_like = 1e6 * (time.perf_counter() - t0) / (10 * a.num_delete)
    print(f"likelihood: {us_per_like:.1f} us per evaluation at batch {a.num_delete}", flush=True)

    t0 = time.time()
    u, lw, info = S.run_nested(lp, ll, prior, a.n_live, jax.random.PRNGKey(a.seed), num_delete=a.num_delete,
                               num_inner_steps=a.num_inner, max_iter=a.max_iter, log=lambda s: print(s, flush=True))
    wall = time.time() - t0
    lo, hi = prior.bounds()
    x = np.asarray(jax.vmap(lambda v: S.constrain(v, lo, hi)[0])(jnp.asarray(u)))
    xs = S.resample(x, lw, a.n_resample, np.random.default_rng(0))
    xs, names = S.standard_samples(xs, prior.names, net)
    print(f"done: {info['n_iter']} iterations, {wall / 60:.1f} min, ESS {info['ess']:.0f}, "
          f"ln Z {info['log_z']:.3f}", flush=True)
    np.savez(a.out, samples=xs, names=np.array(names), log_z=info["log_z"], wall_s=wall, ess=info["ess"],
             n_dead=info["n_dead"], n_calls_min=info["n_calls_min"], us_per_like=us_per_like, n_phi=n_phi,
             settings=json.dumps(dict(vars(a), num_inner_steps=info["num_inner_steps"],
                                      prior_lo=prior.lo, prior_hi=prior.hi, surrogate=sur.describe(),
                                      device=jax.devices()[0].device_kind), default=float),
             truth=json.dumps(truth))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
