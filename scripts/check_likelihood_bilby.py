"""The romjax likelihood (one FFT, phi_c given) against bilby's GravitationalWaveTransient.

Hands bilby a frequency-domain source model whose polarisations are the champion surrogate's modes
summed in the time domain with LAL's spin-weighted harmonics and transformed once
(likelihood_onefft.polarisations_td with LAL's weights, polarisations_fd), and lets bilby do the
projection, PSD weighting, inner products and time shift. Both sides see the same waveform, so a
disagreement is an assembly error: the antenna patterns, the time reference, the harmonics.

Data: the bilby SEOBNRv5HM injection (data/pe/). Points: the injection,
bilby posterior samples, and points far from the peak; three phases each.

    PYTHONPATH=src python scripts/check_likelihood_bilby.py [surrogate.npz]
"""

import sys

import jax
jax.config.update("jax_enable_x64", True)
import bilby
import lal
import numpy as np

from romjax import likelihood as RL
from romjax.likelihood_onefft import log_likelihood_fixed_phase, polarisations_fd, polarisations_td
from romjax.surrogate import Surrogate

INJ = "data/pe/seobnrv5hm_injection.npz"
POST = "data/pe/seobnrv5hm_posterior.npz"
SUR = sys.argv[1] if len(sys.argv) > 1 else "models/SEOBNRv5HM/model_0_default_ladder_24k/surrogate.npz"
PHI_C = 0.8          # the injection's phase (meta)


def points(n_post=25, n_far=10, seed=1):
    p = np.load(POST, allow_pickle=True)
    names = [str(x) for x in p["names"]]
    rng = np.random.default_rng(seed)
    out = [dict(zip(names, row)) for row in p["samples"][rng.choice(len(p["samples"]), n_post, replace=False)]]
    for d in out:
        d["dec"] = float(np.arcsin(d.pop("sin_dec")))
    lo = dict(mtot=60, q=1.05, chi1=-0.75, chi2=-0.75, d_l=300, cos_iota=-0.95, psi=0.05, ra=0.1, dec=-1.2, t_c=5.95)
    hi = dict(mtot=200, q=7.5, chi1=0.75, chi2=0.75, d_l=3000, cos_iota=0.95, psi=3.1, ra=6.2, dec=1.2, t_c=6.05)
    out += [{k: float(rng.uniform(lo[k], hi[k])) for k in lo} for _ in range(n_far)]
    return [{k: float(v) for k, v in d.items()} for d in out]


def main():
    bilby.core.utils.logger.setLevel("WARNING")
    sur = Surrogate.load(SUR)
    net, truth, meta = RL.load_injection(INJ)
    gps = float(np.load(INJ)["gps"])
    start = gps - net.t_ref
    srate, duration = 1.0 / net.dt, net.times.shape[0] * net.dt
    freqs = np.asarray(net.freqs)
    modes = [tuple(int(v) for v in m) for m in sur.modes]

    def lal_PC(iota):
        P, C = [], []
        for l, m in modes:
            yp = complex(lal.SpinWeightedSphericalHarmonic(iota, 0.0, -2, l, m)).real
            ym = complex(lal.SpinWeightedSphericalHarmonic(iota, 0.0, -2, l, -m)).real
            P.append(yp + (-1) ** l * ym); C.append(yp - (-1) ** l * ym)
        return np.array(P), np.array(C)

    import jax.numpy as jnp
    pol = jax.jit(lambda m, q, c1, c2, ph, P, C: polarisations_fd(
        *polarisations_td(sur, net, m, q, c1, c2, 0.0, ph, weights=(P, C)), net))

    def source_model(frequency_array, mtot, q, chi1, chi2, luminosity_distance, theta_jn, phase, **kw):
        P, C = lal_PC(float(theta_jn))
        Hp, Hx = pol(mtot, q, chi1, chi2, phase, jnp.asarray(P), jnp.asarray(C))
        shift = np.exp(2j * np.pi * freqs * net.t_ref) / luminosity_distance
        return {"plus": np.asarray(Hp) * shift, "cross": np.asarray(Hx) * shift}

    wfg = bilby.gw.WaveformGenerator(duration=duration, sampling_frequency=srate, start_time=start,
                                     frequency_domain_source_model=source_model)
    ifos = bilby.gw.detector.InterferometerList(list(net.names))
    for k, ifo in enumerate(ifos):
        ifo.set_strain_data_from_frequency_domain_strain(np.asarray(net.data_fd[k]), sampling_frequency=srate,
                                                         duration=duration, start_time=start)
        ifo.power_spectral_density = bilby.gw.detector.PowerSpectralDensity(frequency_array=freqs,
                                                                            psd_array=np.asarray(net.psd[k]))
        ifo.minimum_frequency, ifo.maximum_frequency = 20.0, 1000.0
    like = bilby.gw.likelihood.GravitationalWaveTransient(interferometers=ifos, waveform_generator=wfg)

    def bilby_ll(p, phase):
        like.parameters.update(dict(mtot=p["mtot"], q=p["q"], chi1=p["chi1"], chi2=p["chi2"],
                                    luminosity_distance=p["d_l"], theta_jn=float(np.arccos(p["cos_iota"])),
                                    phase=phase, psi=p["psi"], ra=p["ra"], dec=p["dec"],
                                    geocent_time=start + p["t_c"]))
        return float(like.log_likelihood_ratio())

    ours = jax.jit(lambda p, ph: log_likelihood_fixed_phase(sur, net, p, ph))
    for ci in (-0.9, 0.0, 0.6, 0.95):
        Pm, Cm = [np.asarray(v) for v in RL.polarisation_weights(modes, ci)]
        Pl, Cl = lal_PC(float(np.arccos(ci)))
        print(f"harmonics, cos iota {ci:+.2f}: max |ours - LAL| = {max(np.abs(Pm - Pl).max(), np.abs(Cm - Cl).max()):.1e}")
    rows = []
    for i, p in enumerate([truth] + points()):
        for ph in (PHI_C, 0.0, 2.1):
            rows.append((float(ours(p, ph)), bilby_ll(p, ph)))
    rows = np.array(rows)
    d = rows[:, 0] - rows[:, 1]
    print(f"{SUR}\n{len(rows)} evaluations, bilby ln L in [{rows[:, 1].min():.1f}, {rows[:, 1].max():.1f}]")
    print(f"romjax - bilby: mean {d.mean():+.5f}  std {d.std():.5f}  max |.| {np.abs(d).max():.5f} nats")
    print(f"at the injection (phi_c {PHI_C}): romjax {rows[0, 0]:.4f}  bilby {rows[0, 1]:.4f}  diff {d[0]:+.5f}")


if __name__ == "__main__":
    main()
