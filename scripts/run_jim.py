"""Gradient-based PE with jim (flowMC: MALA local steps + normalizing-flow global steps) and a romjax surrogate.

The waveform is romjax.jim.RomjaxWaveform (the surrogate as a ripple-style frequency-domain waveform) inside
jim's TransientLikelihoodFD, the likelihood checked against romjax's to 1e-5 nats (check_likelihood_jim.py).
The prior is the one bilby and romjax's nested sampler used, NOT jim's usual chirp-mass prior:
uniform in M_tot (detector frame), q in [1, 8], chi1, chi2 in [-0.8, 0.8], cos(iota), psi in [0, pi),
ra, sin(dec), phi_c in [0, 2 pi), uniform in volume for d_L, uniform in t_c within +-0.05 s. A likelihood
transform maps (M_tot, q, cos_iota, sin_dec) to the waveform's (M_c, eta, iota, dec); bounded parameters are
sampled through logit (BoundToUnbound) transforms, phi_c / psi / ra as periodic.

MALA needs a step size per dimension: with --steps-from a reference posterior (e.g. the nested-sampling run
on the same data), each is `--step-scale` times that posterior's width in the sampled coordinate. That is
tuning only; nothing else from the reference enters the run.

Output: npz with the keys of scripts/run_pe.py that compare_pe.py reads (samples in the standard names,
log_z = NaN: MCMC gives no evidence).

    PYTHONPATH=src python scripts/run_jim.py --surrogate models/S/surrogate.npz \
        --data data/pe/seobnrv5hm_injection.npz --steps-from data/pe/<nss run>.npz --out out/jim_injection.npz
"""
from __future__ import annotations

import argparse
import json
import time

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
from jimgw.core.jim import Jim
from jimgw.core.prior import CombinePrior, PowerLawPrior, UniformPrior
from jimgw.core.single_event.data import Data, PowerSpectrum
from jimgw.core.single_event.detector import get_detector_preset
from jimgw.core.single_event.likelihood import TransientLikelihoodFD
from jimgw.core.transforms import BoundToUnbound, NtoMTransform
from jimgw.samplers.config import BlackJAXNSSConfig, FlowMCConfig, FlowMCMALAConfig

from romjax import likelihood as RL
from romjax.jim import RomjaxWaveform
from romjax.surrogate import Surrogate

TWO_PI = 2 * np.pi


class ToWaveformParams(NtoMTransform):
    """(M_tot, q, cos_iota, sin_dec) -> (M_c, eta, iota, dec); everything else passes through."""

    def __init__(self):
        super().__init__(name_mapping=(["M_tot", "q", "cos_iota", "sin_dec"], ["M_c", "eta", "iota", "dec"]))

        def f(x):
            eta = x["q"] / (1.0 + x["q"]) ** 2
            return dict(M_c=x["M_tot"] * eta ** 0.6, eta=eta, iota=jnp.arccos(x["cos_iota"]),
                        dec=jnp.arcsin(x["sin_dec"]))
        self.transform_func = f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--surrogate", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mtot", type=float, nargs=2, default=(85.0, 200.0))
    ap.add_argument("--d-l", type=float, nargs=2, default=(100.0, 3000.0))
    ap.add_argument("--steps-from", default=None, help="reference posterior npz (standard names) to size MALA steps")
    ap.add_argument("--step-scale", type=float, default=0.2)
    ap.add_argument("--n-chains", type=int, default=500)
    ap.add_argument("--n-local", type=int, default=100)
    ap.add_argument("--n-global", type=int, default=100)
    ap.add_argument("--n-training", type=int, default=20)
    ap.add_argument("--n-production", type=int, default=10)
    ap.add_argument("--n-epochs", type=int, default=20)
    ap.add_argument("--global-thinning", type=int, default=10)
    ap.add_argument("--chain-batch-size", type=int, default=40,
                    help="chains evaluated together (memory: all 500 at once asked for 250 GiB on an A100)")
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--sampler", choices=["flowmc", "nss"], default="flowmc",
                    help="flowmc: MALA + flow (gradient-based); nss: jim's BlackJAX nested slice sampler")
    ap.add_argument("--n-live", type=int, default=1000)
    ap.add_argument("--delete-frac", type=float, default=0.25)
    ap.add_argument("--inner-per-dim", type=int, default=4)
    ap.add_argument("--n-resample", type=int, default=20000)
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
    wf = RomjaxWaveform(sur, duration=n * dt, sampling_frequency=1.0 / dt, t_peak=t_ref)
    like = TransientLikelihoodFD(dets, wf, f_min=float(d["f_low"]), f_max=float(d["f_high"]))

    # sampled parameters, their bounds and priors (bilby's / romjax's, see the docstring)
    bounds = {"M_tot": a.mtot, "q": (1.0, 8.0), "s1_z": (-0.8, 0.8), "s2_z": (-0.8, 0.8), "d_L": a.d_l,
              "cos_iota": (-1.0, 1.0), "sin_dec": (-1.0, 1.0), "t_c": (-0.05, 0.05)}
    periodic = {"phase_c": (0.0, TWO_PI), "psi": (0.0, np.pi), "ra": (0.0, TWO_PI)}
    priors = [PowerLawPrior(*a.d_l, 2.0, ["d_L"]) if k == "d_L" else UniformPrior(*b, [k]) for k, b in bounds.items()]
    priors += [UniformPrior(*b, [k]) for k, b in periodic.items()]
    prior = CombinePrior(priors)
    sample_tf = [BoundToUnbound(name_mapping=([k], [k + "_u"]), original_lower_bound=b[0], original_upper_bound=b[1])
                 for k, b in bounds.items()]

    # MALA step sizes, in the order Jim sees the sampled parameters
    names_sampled = [k + "_u" for k in bounds] + list(periodic)
    step = np.full(len(names_sampled), 1e-3)
    if a.steps_from:
        ref = np.load(a.steps_from, allow_pickle=True)
        rn = [str(x) for x in ref["names"]]
        X = ref["samples"]
        col = {"M_tot": "mtot", "q": "q", "s1_z": "chi1", "s2_z": "chi2", "d_L": "d_l", "cos_iota": "cos_iota",
               "sin_dec": "sin_dec", "t_c": "t_c", "psi": "psi", "ra": "ra"}
        for i, k in enumerate(list(bounds) + list(periodic)):
            if col.get(k) in rn:
                v = X[:, rn.index(col[k])].astype(float)
                if k == "t_c":
                    v = v - t_ref
                if k in bounds:
                    lo, hi = bounds[k]
                    u = np.clip((v - lo) / (hi - lo), 1e-9, 1 - 1e-9)
                    v = np.log(u / (1 - u))
                step[i] = a.step_scale * np.std(v)
            elif k == "phase_c":
                step[i] = a.step_scale * 0.3
    print("MALA step sizes:", dict(zip(names_sampled, np.round(step, 5))), flush=True)

    if a.sampler == "flowmc":
        cfg = FlowMCConfig(n_chains=a.n_chains, n_local_steps=a.n_local, n_global_steps=a.n_global,
                           n_training_loops=a.n_training, n_production_loops=a.n_production, n_epochs=a.n_epochs,
                           global_thinning=a.global_thinning,
                           chain_batch_size=a.chain_batch_size,
                           local_kernel=FlowMCMALAConfig(step_size=step))
        tf = sample_tf
    else:   # nested sampling samples the prior itself: no unbounding transforms
        cfg = BlackJAXNSSConfig(n_live=a.n_live, n_delete_frac=a.delete_frac,
                                num_inner_steps_per_dim=a.inner_per_dim)
        tf = []
    jim = Jim(like, prior, cfg, sample_transforms=tf, likelihood_transforms=[ToWaveformParams()],
              periodic=periodic, seed=a.seed, verbose=True)
    t0 = time.time()
    jim.sample()
    wall = time.time() - t0
    s = jim.get_samples()
    diag = {}
    try:
        diag = {k: (float(v) if np.ndim(v) == 0 else None) for k, v in jim.get_diagnostics().items()}
    except Exception as e:
        print("no diagnostics:", e)
    print(f"jim ({a.sampler}) done in {wall:.0f} s; diagnostics {diag}; sample keys {sorted(s)}", flush=True)
    rng = np.random.default_rng(0)
    m = len(next(iter(s.values())))
    idx = rng.choice(m, min(a.n_resample, m), replace=m < a.n_resample)
    std = dict(mtot=s["M_tot"], q=s["q"], chi1=s["s1_z"], chi2=s["s2_z"], d_l=s["d_L"], cos_iota=s["cos_iota"],
               psi=s["psi"], ra=s["ra"], sin_dec=s["sin_dec"], t_c=np.asarray(s["t_c"]) + t_ref, phi_c=s["phase_c"])
    names = list(std)
    samples = np.stack([np.asarray(std[k])[idx] for k in names], 1)
    np.savez(a.out, samples=samples, names=np.array(names), log_z=diag.get("log_Z", np.nan),
             log_z_err=diag.get("log_Z_error", np.nan), wall_s=wall, ess=np.nan,
             settings=json.dumps(dict(vars(a), sampler=f"jim {a.sampler}", jimgw="0.6.1",
                                      device=jax.devices()[0].device_kind, mala_step=step.tolist())),
             truth=json.dumps(truth))
    print(f"wrote {a.out}: {samples.shape}; medians " +
          ", ".join(f"{k} {np.median(std[k]):.3g}" for k in ("mtot", "q", "chi1", "chi2", "d_l", "cos_iota")), flush=True)


if __name__ == "__main__":
    main()
