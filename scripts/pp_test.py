"""PP test: injections made with the SOURCE model, recovered with its surrogate.

Each injection draws (theta, phi_c) from the PE prior (run_pe.py's: mtot 85-200 Msun, q 1-8,
|chi| < 0.8, d_L^2 on 100-3000 Mpc, isotropic, psi in [0, pi), t_c within +-0.05 s), makes the
signal from the source model's own modes (pySEOBNR for SEOBNRv5HM, at the dataset's best
settings) through the same likelihood assembly, adds Gaussian noise from the network's PSD,
and samples it with nested slicing and the surrogate. So the test covers the whole chain,
surrogate error included. Network and PSD are taken from --network (default: the bilby
injection's H1 L1 V1 with O4 PSDs).

Per injection, writes <out-dir>/pp_<i>.json (truth, phi_c, optimal SNR, credible level of the
truth for each parameter, medians, ln Z, wall time, and the rank of ln L(truth) among ln L of
posterior draws) and pp_<i>.npz (2000 posterior samples).
Resumable: finished indices are skipped. Seeds are fixed by the index.

    PYTHONPATH=src python scripts/pp_test.py --surrogate .../surrogate.npz --out-dir pp/ --start 0 --stop 100
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import time

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from romjax.likelihood_onefft import detector_templates, optimal_snr_fixed_phase
from romjax import likelihood as L
from romjax import sampling as S
from romjax import sources as SRC   # the source model is only needed without --injections
from romjax.grid import DEFAULT_GRID
from romjax.surrogate import Surrogate

_spec = importlib.util.spec_from_file_location("gen", os.path.join(os.path.dirname(__file__), "generate_dataset.py"))
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--surrogate", required=True)
    ap.add_argument("--model", default="SEOBNRv5HM", help="the source model that makes the injections")
    ap.add_argument("--network", default="data/pe/seobnrv5hm_injection.npz", help="detectors, PSDs, GMST, segment")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stop", type=int, default=100)
    ap.add_argument("--n-live", type=int, default=1000)
    ap.add_argument("--num-delete", type=int, default=250)
    ap.add_argument("--num-inner", type=int, default=40)
    ap.add_argument("--max-iter", type=int, default=5000, help="a cap for smoke tests only")
    ap.add_argument("--indices", type=int, nargs="+", default=None, help="these injections instead of --start/--stop")
    ap.add_argument("--seed-offset", type=int, default=0,
                    help="added to the sampler seed (the index): a repeat of the same injection with another seed")
    ap.add_argument("--phase-psi-combos", action="store_true",
                    help="sample phi_c +- psi instead of phi_c and psi (same prior; see romjax.sampling)")
    ap.add_argument("--marginalise-phase", action="store_true",
                    help="phi_c marginalised on a grid (likelihood.log_likelihood) instead of sampled: ten "
                         "parameters are sampled and tested; needs --injections")
    ap.add_argument("--injections", default=None,
                    help="directory of pp_inj_<i>.npz from make_pp_injections.py: recover these instead of "
                         "making injections here (then no waveform-model code is needed)")
    a = ap.parse_args()
    if a.marginalise_phase and (a.phase_psi_combos or not a.injections):
        ap.error("--marginalise-phase needs --injections and excludes --phase-psi-combos")
    os.makedirs(a.out_dir, exist_ok=True)

    sur = Surrogate.load(a.surrogate)
    modes = [tuple(int(v) for v in m) for m in sur.modes]
    settings = SRC.BEST_SETTINGS[a.model]
    exact = None if a.injections else L.SourceModes(
        modes, DEFAULT_GRID, lambda th: gen.modes_on_grid(a.model, th, modes, settings)[0])
    net0, _, _ = L.load_injection(a.network)
    # injections are drawn, and levels reported, in the standard coordinates whatever the sampler's:
    # phi_c +- psi is the same prior (a constant-Jacobian cover), so the test stays one of calibration.
    # (The detector-time option is NOT offered here: on a fixed window it changes the t_c prior.)
    prior0 = S.Prior.default(t_c=(net0.t_ref - 0.05, net0.t_ref + 0.05), sample_phase=not a.marginalise_phase)
    prior = S.Prior.default(t_c=(net0.t_ref - 0.05, net0.t_ref + 0.05), sample_phase=not a.marginalise_phase,
                            phase_psi_combos=a.phase_psi_combos)
    lo, hi = prior.bounds()
    names = list(prior0.names)
    print(f"{sur.describe()}\ninjections with {a.model} ({settings}) on {net0.names}; "
          + ("phi_c marginalised, ten parameters" if a.marginalise_phase else "phi_c sampled"), flush=True)

    for i in (a.indices if a.indices is not None else range(a.start, a.stop)):
        path = os.path.join(a.out_dir, f"pp_{i:03d}.json")
        if os.path.exists(path):
            continue
        if a.injections:
            f_inj = os.path.join(a.injections, f"pp_inj_{i:03d}.npz")
            if not os.path.exists(f_inj):
                print(f"  {i:3d}: no {f_inj}, skipped", flush=True)
                continue
            net, truth, meta = L.load_injection(f_inj)
            truth.setdefault("phi_c", float(meta["phi_c"]))
            x = np.array([truth[n] for n in names])
            phi_c, snr = float(meta["phi_c"]), float(meta["injected_snr"])
        else:
            rng = np.random.default_rng(10_000 + i)
            x = prior0.sample(rng, 1)[0]
            params = {k: float(v) for k, v in S.to_physical(x, prior0.names).items()}
            phi_c = params.pop("phi_c")
            sig = np.asarray(detector_templates(exact, net0, params, phi_c))
            snr = float(optimal_snr_fixed_phase(exact, net0, params, phi_c))
            net = net0.with_data(sig + L.gaussian_noise_fd(net0, rng))
        n_phi = L.n_phi_for(max(snr, 10.0))
        lp, ll = S.make_logprior_loglike(sur, net, prior, n_phi=n_phi)
        print(f"  {i:3d}: SNR {snr:5.1f}, sampling ...", flush=True)
        t0 = time.time()
        # progress every 50 iterations (an injection takes ~100 of them), so a long run is visibly alive
        u, lw, info = S.run_nested(lp, ll, prior, a.n_live, jax.random.PRNGKey(i + a.seed_offset), num_delete=a.num_delete,
                                   num_inner_steps=a.num_inner, max_iter=a.max_iter,
                                   log=lambda m: print(f"  {i:3d}:{m}  [{(time.time() - t0) / 60:.1f} min]", flush=True))
        wall = time.time() - t0
        xs = np.asarray(jax.vmap(lambda v: S.constrain(v, lo, hi)[0])(jnp.asarray(u)))
        post = S.resample(xs, lw, 4000, np.random.default_rng(i + a.seed_offset))
        post, std = S.standard_samples(post, prior.names, net)
        assert std == names, (std, names)
        cl = {n: float(np.mean(post[:, j] < x[j])) for j, n in enumerate(names)}
        # ln L of the truth among ln L of posterior draws: uniform if the posterior is right, whatever its
        # shape; near 1 when the sampled posterior misses the high-likelihood region the truth sits in
        w = np.exp(lw - np.max(lw))
        k = np.random.default_rng(i + a.seed_offset + 1).choice(len(u), size=1000, p=w / w.sum())
        ll_post = np.asarray(jax.lax.map(ll, jnp.asarray(u)[k], batch_size=250))
        ll_truth = float(S.make_logprior_loglike(sur, net, prior0, n_phi=n_phi)[1](S.unconstrain(jnp.asarray(x), *prior0.bounds())))
        lnl_rank = float(np.mean(ll_post < ll_truth))
        rec = dict(index=i, truth={n: float(x[j]) for j, n in enumerate(names)}, phi_c=phi_c, snr=snr,
                   credible_level=cl, median={n: float(np.median(post[:, j])) for j, n in enumerate(names)},
                   log_z=info["log_z"], ess=info["ess"], wall_s=wall, n_phi=n_phi,
                   lnl_truth=ll_truth, lnl_rank=lnl_rank, lnl_post_median=float(np.median(ll_post)),
                   lnl_post_max=float(ll_post.max()),
                   settings=dict(n_live=a.n_live, num_delete=a.num_delete, num_inner=a.num_inner,
                                 seed=i + a.seed_offset, phase_psi_combos=a.phase_psi_combos,
                                 marginalise_phase=a.marginalise_phase,
                                 model=a.model, surrogate=sur.describe()))
        np.savez(os.path.join(a.out_dir, f"pp_{i:03d}.npz"), samples=post[:2000], names=np.array(names))
        with open(path + ".part", "w") as f:
            json.dump(rec, f, indent=1)
        os.replace(path + ".part", path)
        print(f"  {i:3d}: SNR {snr:5.1f}  ln Z {info['log_z']:8.2f}  {wall / 60:4.1f} min  "
              f"lnL rank {lnl_rank:.2f}  levels " + " ".join(f"{cl[n]:.2f}" for n in names), flush=True)


if __name__ == "__main__":
    main()
