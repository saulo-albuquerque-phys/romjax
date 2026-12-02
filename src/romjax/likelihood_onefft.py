"""ln L at a FIXED coalescence phase with one FFT: the modes summed in the time domain.

`likelihood.py` keeps one FFT per mode so that phi_c can be marginalised
afterwards on a grid (every mode carries its own e^{-i m phi_c}). With phi_c
given instead, the modes can be summed first:

    h_+(t) = sum_{l,m>0} P_lm(iota) Re[e^{i m phi_c} h_lm(t)]
    h_x(t) = sum_{l,m>0} -C_lm(iota) Im[e^{i m phi_c} h_lm(t)]

(the same weights and conventions as likelihood.py), and ONE complex FFT of
h_+ + i h_x gives both polarisations exactly through conjugate symmetry:

    H_+(f) = [X(f) + conj X(-f)] / 2,   H_x(f) = [X(f) - conj X(-f)] / (2i).

Each detector's template is (F+ H_+ + Fx H_x) / d_L with its time-delay ramp,
and ln L = sum_k Re<s_k|h_k> - <h_k|h_k>/2 with the same noise weights.

One difference from likelihood.py, by construction: that module keeps only the
FT of conj(h_lm) at f > 0 (each mode's negative-frequency half is dropped);
here the strain is real and its spectrum is exact. The two agree up to that
dropped half, which is expected to be tiny.
"""

from __future__ import annotations

import jax.numpy as jnp

from romjax import detectors as det
from romjax.likelihood import NetworkData, interp_uniform, polarisation_weights
from romjax.sources import MPC_METER, MSUN_METER, MSUN_SEC


def polarisations_td(sur, net: NetworkData, mtot, q, chi1, chi2, cos_iota, phi_c, weights=None):
    """(h_+, h_x) on the data's time grid at 1 Mpc, real, peak at net.t_ref.

    `net` needs only `times` and `t_ref`. `weights`: (P_lm, C_lm) to use instead of
    likelihood.polarisation_weights(cos_iota), e.g. LAL's harmonics in the bilby check."""
    tau = (net.times - net.t_ref) / (mtot * MSUN_SEC)
    amp22, phi22, c = sur.slow_parts(q, chi1, chi2)
    t = sur.t
    a = interp_uniform(tau, t, amp22, fill=0.0)
    p = interp_uniform(tau, t, phi22)
    P, C = polarisation_weights(sur.modes, cos_iota) if weights is None else weights
    hp = jnp.zeros_like(a)
    hx = jnp.zeros_like(a)
    for k, lm in enumerate(sur.modes):
        m = lm[1]
        if tuple(lm) == (2, 2):
            h = a * jnp.exp(1j * p)                   # h_22 = A e^{i Phi}: conj of likelihood.py's conj(h_22)
        else:
            cr = interp_uniform(tau, t, c[lm].real, fill=0.0)
            ci = interp_uniform(tau, t, c[lm].imag, fill=0.0)
            h = (cr + 1j * ci) * jnp.exp(1j * m * p / 2.0)
        z = jnp.exp(1j * m * phi_c) * h
        hp = hp + P[k] * jnp.real(z)
        hx = hx - C[k] * jnp.imag(z)
    scale = mtot * MSUN_METER / MPC_METER
    return hp * scale, hx * scale


def polarisations_fd(hp, hx, net: NetworkData):
    """One complex FFT of h_+ + i h_x -> (H_+, H_x) on the rfft grid, exactly."""
    n = hp.shape[-1]
    X = jnp.fft.fft(hp + 1j * hx) * net.dt
    k = jnp.arange(n // 2 + 1)
    Xp, Xm = X[k], jnp.conj(X[(n - k) % n])
    return 0.5 * (Xp + Xm), -0.5j * (Xp - Xm)


def detector_templates(sur, net, params, phi_c):
    """(K, Nf) detector templates at fixed phi_c, one FFT in total."""
    hp, hx = polarisations_td(sur, net, params["mtot"], params["q"], params["chi1"], params["chi2"],
                              params["cos_iota"], phi_c)
    Hp, Hx = polarisations_fd(hp, hx, net)
    fp, fx = det.antenna_pattern(net.det_tensor, params["ra"], params["dec"], net.gmst, params["psi"])
    delay = det.time_delay_from_geocenter(net.vertex, params["ra"], params["dec"], net.gmst)
    ramp = jnp.exp(-2j * jnp.pi * net.freqs[None, :] * (params["t_c"] + delay - net.t_ref)[:, None])
    return (fp[:, None] * Hp[None, :] + fx[:, None] * Hx[None, :]) * ramp / params["d_l"]


def optimal_snr_fixed_phase(sur, net, params, phi_c):
    """Network optimal SNR sqrt(<h|h>) of the signal at the given phi_c (e.g. for injections)."""
    h = detector_templates(sur, net, params, phi_c)
    return jnp.sqrt(jnp.sum(jnp.abs(h) ** 2 * net.weight))


def log_likelihood_fixed_phase(sur, net, params, phi_c):
    """ln L up to -<s|s>/2 at the given phi_c (same normalisation as likelihood.log_likelihood)."""
    h = detector_templates(sur, net, params, phi_c)
    dh = jnp.sum(jnp.real(jnp.conj(net.data_fd) * h) * net.weight)
    hh = jnp.sum(jnp.abs(h) ** 2 * net.weight)
    return dh - 0.5 * hh
