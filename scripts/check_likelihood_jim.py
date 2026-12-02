"""jim's likelihood with a romjax surrogate as its waveform, against romjax's own likelihood.

Builds jim's TransientLikelihoodFD (jimgw 0.6.1) for H1, L1, V1 on the bilby SEOBNRv5HM injection
(data and PSD from data/pe/seobnrv5hm_injection.npz), with romjax.jim.RomjaxWaveform wrapping the
TPS-24k surrogate, and compares it with romjax.likelihood_onefft.log_likelihood_fixed_phase on the
injection, bilby posterior samples and points far from the peak. Both are the log-likelihood ratio,
ln L = <d|h> - <h|h>/2, so they must agree up to the detector-geometry and GMST conventions.

Run in an environment with jimgw (kept separate: jim needs blackjax >= 1.7):
    PYTHONPATH=src ~/.venvs/romjax-jim/bin/python scripts/check_likelihood_jim.py
"""

import json
import time

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from jimgw.core.single_event.data import Data, PowerSpectrum
from jimgw.core.single_event.detector import get_detector_preset
from jimgw.core.single_event.likelihood import TransientLikelihoodFD

from romjax import likelihood as RL
from romjax.jim import RomjaxWaveform
from romjax.likelihood_onefft import log_likelihood_fixed_phase
from romjax.surrogate import Surrogate

INJ = "data/pe/seobnrv5hm_injection.npz"
POST = "data/pe/seobnrv5hm_posterior.npz"
SUR = "models/SEOBNRv5HM/model_0_default_ladder_24k/surrogate.npz"


def points(truth, n_post=20, n_far=10, seed=2):
    p = np.load(POST, allow_pickle=True)
    names = [str(x) for x in p["names"]]
    rng = np.random.default_rng(seed)
    out = [dict(truth)]
    for row in p["samples"][rng.choice(len(p["samples"]), n_post, replace=False)]:
        d = dict(zip(names, map(float, row)))
        d["dec"] = float(np.arcsin(d.pop("sin_dec")))
        out.append(d)
    lo = dict(mtot=60, q=1.05, chi1=-0.75, chi2=-0.75, d_l=300, cos_iota=-0.95, psi=0.05, ra=0.1, dec=-1.2, t_c=5.95)
    hi = dict(mtot=200, q=7.5, chi1=0.75, chi2=0.75, d_l=3000, cos_iota=0.95, psi=3.1, ra=6.2, dec=1.2, t_c=6.05)
    out += [{k: float(rng.uniform(lo[k], hi[k])) for k in lo} for _ in range(n_far)]
    return out


def main():
    sur = Surrogate.load(SUR)
    net, truth, meta = RL.load_injection(INJ)
    d = np.load(INJ)
    gps, t_ref, dt = float(d["gps"]), float(d["t_ref"]), float(d["dt"])
    start = gps - t_ref
    freqs, n = d["freqs"], len(d["times"])
    preset = get_detector_preset()
    dets = []
    for k, name in enumerate(d["names"]):
        det = preset[str(name)]
        det.set_data(Data.from_fd(jnp.asarray(d["data_fd"][k]), jnp.asarray(freqs), start_time=start,
                                  trigger_time=gps, name=str(name)))
        psd = np.where(np.isfinite(d["psd"][k]), d["psd"][k], 1e10)
        det.set_psd(PowerSpectrum(jnp.asarray(psd), jnp.asarray(freqs), name=str(name)))
        dets.append(det)
    wf = RomjaxWaveform(sur, duration=n * dt, sampling_frequency=1.0 / dt, t_peak=t_ref)
    like = TransientLikelihoodFD(dets, wf, f_min=float(d["f_low"]), f_max=float(d["f_high"]))

    def jim_params(p, phase):
        q, m = p["q"], p["mtot"]
        eta = q / (1 + q) ** 2
        return dict(M_c=m * eta ** 0.6, eta=eta, s1_z=p["chi1"], s2_z=p["chi2"], d_L=p["d_l"],
                    phase_c=phase, iota=float(np.arccos(p["cos_iota"])), ra=p["ra"], dec=p["dec"],
                    psi=p["psi"], t_c=p["t_c"] - t_ref)

    jim_ll = jax.jit(like.evaluate)
    ours = jax.jit(lambda p, ph: log_likelihood_fixed_phase(sur, net, p, ph))
    rows = []
    for p in points(truth):
        for ph in (0.0, 1.3, 3.27):
            rows.append((float(ours(p, ph)), float(jim_ll(jim_params(p, ph)))))
    rows = np.array(rows)
    diff = rows[:, 1] - rows[:, 0]
    q = jim_params(truth, 3.27)
    t0 = time.perf_counter()
    for _ in range(20):
        jax.block_until_ready(jim_ll(q))
    per_call = (time.perf_counter() - t0) / 20
    print(f"{len(rows)} evaluations, ln L in [{rows[:, 0].min():.1f}, {rows[:, 0].max():.1f}]")
    print(f"jim - romjax: mean {diff.mean():+.2e}  rms {diff.std():.2e}  max |.| {np.abs(diff).max():.2e} nats")
    print(f"jim likelihood, one call on this CPU: {1e3 * per_call:.1f} ms")
    json.dump(dict(n=len(rows), mean=float(diff.mean()), rms=float(diff.std()), max=float(np.abs(diff).max()),
                   lnL_range=[float(rows[:, 0].min()), float(rows[:, 0].max())], jimgw="0.6.1"),
              open("data/pe/check_likelihood_jim.json", "w"), indent=1)


if __name__ == "__main__":
    main()
