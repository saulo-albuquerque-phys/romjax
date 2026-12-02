"""Network likelihood of a romjax surrogate, factorised, in JAX.

Validated against bilby's GravitationalWaveTransient on the same waveform
(scripts/check_likelihood_bilby.py). The surrogate enters only through
`Surrogate.slow_parts`.

For aligned spin the reflection symmetry h_{l,-m} = (-1)^l h*_{lm} lets each
(l, |m|) pair be written with two real inclination functions,

    h_+ = sum_{l,m>0} P_lm(iota) Re[e^{i m phi_c} h_lm],
    h_x = sum_{l,m>0} -C_lm(iota) Im[e^{i m phi_c} h_lm],

    P_lm = y_lm + (-1)^l y_{l,-m},   C_lm = y_lm - (-1)^l y_{l,-m},
    y_{l,+-m}(iota) = _{-2}Y_{l,+-m}(iota, 0)            (real)

Projecting onto detector k and keeping the f>0 part gives

    h~_k(f) = sum_{l,m>0} Lambda_{k,lm} e^{-2 pi i f (t_c + tau_k - t_ref)} H_lm(f)

    Lambda_{k,lm} = e^{-i m phi_c} / (2 d_L) [ P_lm F+_k - i C_lm Fx_k ]
    H_lm(f)       = FT[ conj(h_lm)(t) ]  at 1 Mpc, peak at t_ref

one complex scalar per detector per mode and one intrinsic template per mode.
With z_{k,lm} = <s_k | ramp H_lm> and the Gram matrix G_{k,ab} = <H_a | H_b>,

    ln L(phi_c) = Re sum_m e^{-i m phi_c} Z_m  -  1/2 sum_{m,m'} e^{i(m-m')phi_c} S_{mm'}

and phi_c is marginalised by trapezoid quadrature on a periodic grid. The
integrand exp(ln L) is a spike of width ~1/(2 rho), so the grid must resolve
it: `n_phi_for(snr)`; too few points biases ln L by whole nats.

The templates are built by resampling the SLOW pieces (A_22, Phi_22, c_lm)
onto the data's time grid and rebuilding the oscillation there: linear
interpolation of the oscillating h_lm attenuates it coherently, which mismatch
cannot see and ln L can (2.35 nats, measured).

Cost per likelihood: one FFT per mode and small matrix arithmetic. Everything
is jit / vmap / grad-able.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from math import factorial

import jax
import jax.numpy as jnp
import numpy as np

from romjax import detectors as det
from romjax.sources import MPC_METER, MSUN_METER, MSUN_SEC


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------

@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class NetworkData:
    """Frequency-domain strain, PSD and geometry of a detector network.

    Arrays are (K, Nf) over detectors and rfft frequencies of one common
    segment. `weight` = 4 df / S_n on the analysis band, 0 elsewhere, so
    (a|b)_k = sum_f conj(a) b weight_k.
    """
    names: tuple
    det_tensor: jnp.ndarray   # (K,3,3)
    vertex: jnp.ndarray       # (K,3)
    gmst: float
    freqs: jnp.ndarray        # (Nf,)
    times: jnp.ndarray        # (N,) seconds from segment start
    dt: float
    t_ref: float              # where the FFT'd template puts its peak (s from segment start)
    psd: jnp.ndarray          # (K,Nf)
    weight: jnp.ndarray       # (K,Nf)
    data_fd: jnp.ndarray      # (K,Nf) complex, FFT(strain) * dt

    def tree_flatten(self):
        arrays = (self.det_tensor, self.vertex, self.freqs, self.times, self.psd, self.weight, self.data_fd)
        return arrays, (self.names, self.gmst, self.dt, self.t_ref)

    @classmethod
    def tree_unflatten(cls, aux, arrays):
        names, gmst, dt, t_ref = aux
        det_tensor, vertex, freqs, times, psd, weight, data_fd = arrays
        return cls(names, det_tensor, vertex, gmst, freqs, times, dt, t_ref, psd, weight, data_fd)

    def with_data(self, data_fd):
        return NetworkData(self.names, self.det_tensor, self.vertex, self.gmst, self.freqs,
                           self.times, self.dt, self.t_ref, self.psd, self.weight, jnp.asarray(data_fd))


def load_injection(path):
    """An analysis segment npz (strain, PSDs, detectors, GPS, t_ref; data/pe/*.npz)
    -> (NetworkData, truth dict, meta dict). The PSD travels with the data."""
    d = np.load(path, allow_pickle=False)
    names = tuple(str(n) for n in d["names"])
    freqs, psd = d["freqs"], d["psd"]
    df = float(freqs[1] - freqs[0])
    mask = (freqs >= float(d["f_low"])) & (freqs <= float(d["f_high"]))
    weight = np.where(mask[None, :], 4.0 * df / psd, 0.0)
    D, V = det.network_arrays(names)
    net = NetworkData(names=names, det_tensor=D, vertex=V, gmst=det.gmst_from_gps(float(d["gps"])),
                      freqs=jnp.asarray(freqs), times=jnp.asarray(d["times"]), dt=float(d["dt"]),
                      t_ref=float(d["t_ref"]), psd=jnp.asarray(psd), weight=jnp.asarray(weight),
                      data_fd=jnp.asarray(d["data_fd"]))
    return net, json.loads(str(d["truth"])), json.loads(str(d["meta"]))


def gaussian_noise_fd(net: NetworkData, rng):
    """Coloured Gaussian noise on the rfft grid (numpy): s~ = sqrt(S / (4 df)) (n1 + i n2),
    so that E|s~|^2 = S / (2 df), the one-sided convention of `weight` = 4 df / S."""
    df = float(net.freqs[1] - net.freqs[0])
    psd = np.asarray(net.psd)
    amp = np.sqrt(np.where(np.isfinite(psd), psd, 0.0) / (4.0 * df))
    return amp * (rng.standard_normal(psd.shape) + 1j * rng.standard_normal(psd.shape))


class SourceModes:
    """The source model's own modes behind the surrogate's interface (`modes`, `t`, `slow_parts`),
    so an injection made with the TRUE waveform goes through the same, bilby-validated assembly.

    `modes_fn(theta) -> (n_modes, Nt)` gives the aligned modes on `grid.t` (generate_dataset.modes_on_grid).
    The decomposition is exact: h_22 = A e^{i Phi}, c_lm = h_lm e^{-i m Phi / 2}; the grid's taper is
    applied as the surrogate's targets carry it. numpy, not traceable: for injections only.
    """

    def __init__(self, modes, grid, modes_fn):
        self.modes, self.grid, self.modes_fn = tuple(tuple(m) for m in modes), grid, modes_fn

    @property
    def t(self):
        return jnp.asarray(self.grid.t)

    def slow_parts(self, q, chi1, chi2):
        h = np.asarray(self.modes_fn(np.array([float(q), float(chi1), float(chi2)])), complex)
        W = self.grid.taper
        h22 = h[self.modes.index((2, 2))]
        phi22 = np.unwrap(np.angle(h22))
        c = {lm: jnp.asarray(h[i] * np.exp(-1j * lm[1] * phi22 / 2.0) * W)
             for i, lm in enumerate(self.modes) if lm != (2, 2)}
        return jnp.asarray(np.abs(h22) * W), jnp.asarray(phi22), c


def interp_uniform(x, grid, y, fill=None):
    """Linear interpolation of y(grid) at x for a UNIFORM `grid`.

    Not `jnp.interp`: its searchsorted lowers under vmap to a compare-all that
    costs O(len(x) len(grid)) memory (3.4 GB per intermediate here). A uniform
    grid needs no search. `fill` replaces values outside the grid.
    """
    n = y.shape[0]
    s = (x - grid[0]) / (grid[1] - grid[0])
    i0 = jnp.clip(jnp.floor(s), 0, n - 2).astype(jnp.int32)
    frac = s - i0
    out = y[i0] + frac * (y[i0 + 1] - y[i0])
    if fill is None:
        return out
    return jnp.where((s >= 0.0) & (s <= n - 1.0), out, fill)


# --------------------------------------------------------------------------
# spin-weighted spherical harmonics at phi = 0 (real), via Wigner small-d
# --------------------------------------------------------------------------

def _wigner_d_terms(l, mp, m):
    """Coefficients of d^l_{mp,m}(beta) = sum_k c_k cos(beta/2)^a_k sin(beta/2)^b_k."""
    terms = []
    for k in range(0, 2 * l + 1):
        a, b, c, d = l + m - k, k, mp - m + k, l - mp - k
        if min(a, b, c, d) < 0:
            continue
        coef = ((-1) ** (mp - m + k)
                * np.sqrt(factorial(l + mp) * factorial(l - mp) * factorial(l + m) * factorial(l - m))
                / (factorial(a) * factorial(b) * factorial(c) * factorial(d)))
        terms.append((coef, 2 * l + m - mp - 2 * k, mp - m + 2 * k))
    return terms


def sYlm_real(l, m, iota, s=-2):
    """_sY_lm(iota, 0), real: (-1)^s sqrt((2l+1)/4pi) d^l_{m,-s}(iota)."""
    c, sn = jnp.cos(iota / 2.0), jnp.sin(iota / 2.0)
    d = sum(coef * c ** a * sn ** b for coef, a, b in _wigner_d_terms(l, m, -s))
    return (-1) ** s * np.sqrt((2 * l + 1) / (4 * np.pi)) * d


def polarisation_weights(modes, cos_iota):
    """(P_lm, C_lm) over `modes` (m > 0) for the two polarisations."""
    iota = jnp.arccos(cos_iota)
    P, C = [], []
    for l, m in modes:
        yp, ym = sYlm_real(l, m, iota), sYlm_real(l, -m, iota)
        P.append(yp + (-1) ** l * ym)
        C.append(yp - (-1) ** l * ym)
    return jnp.stack(P), jnp.stack(C)


# --------------------------------------------------------------------------
# templates and the likelihood
# --------------------------------------------------------------------------

def templates_fd(sur, net: NetworkData, mtot, q, chi1, chi2):
    """H_lm(f) for every mode of `sur`: (n_modes, Nf) complex, at 1 Mpc, peak at net.t_ref.

    conj(h_22) = A_22 e^{-i Phi_22},  conj(h_lm) = conj(c_lm) e^{-i m Phi_22 / 2},
    with A_22, Phi_22, c_lm interpolated onto the data's time grid.
    """
    tau = (net.times - net.t_ref) / (mtot * MSUN_SEC)
    amp22, phi22, c = sur.slow_parts(q, chi1, chi2)
    t = sur.t
    scale = mtot * MSUN_METER / MPC_METER
    a = interp_uniform(tau, t, amp22, fill=0.0)
    p = interp_uniform(tau, t, phi22)               # smooth, no fill: a is 0 outside
    n = net.times.shape[0]
    out = []
    for lm in sur.modes:
        if tuple(lm) == (2, 2):
            hc = a * jnp.exp(-1j * p)
        else:
            cr = interp_uniform(tau, t, c[lm].real, fill=0.0)
            ci = interp_uniform(tau, t, c[lm].imag, fill=0.0)
            hc = (cr - 1j * ci) * jnp.exp(-1j * lm[1] * p / 2.0)
        out.append(jnp.fft.fft(hc * scale)[: n // 2 + 1] * net.dt)
    return jnp.stack(out)


def mode_coefficients(net: NetworkData, modes, d_l, cos_iota, psi, ra, dec):
    """Lambda'_{k,lm} (phi_c stripped): (K, n_modes) complex, and the delays (K,)."""
    fp, fx = det.antenna_pattern(net.det_tensor, ra, dec, net.gmst, psi)
    delay = det.time_delay_from_geocenter(net.vertex, ra, dec, net.gmst)
    P, C = polarisation_weights(modes, cos_iota)
    return 0.5 * (fp[:, None] * P[None, :] - 1j * fx[:, None] * C[None, :]) / d_l, delay


def sufficient_stats(sur, net, mtot, q, chi1, chi2, d_l, cos_iota, psi, ra, dec, t_c):
    """(lam z per detector and mode, S_{ab} over modes, m per mode): the phi_c-free pieces."""
    H = templates_fd(sur, net, mtot, q, chi1, chi2)                                # (M, Nf)
    lam, delay = mode_coefficients(net, sur.modes, d_l, cos_iota, psi, ra, dec)    # (K, M)
    ramp = jnp.exp(-2j * jnp.pi * net.freqs[None, :] * (t_c + delay - net.t_ref)[:, None])
    z = jnp.einsum("kf,mf,kf,kf->km", jnp.conj(net.data_fd), H, ramp, net.weight)
    G = jnp.einsum("af,bf,kf->kab", jnp.conj(H), H, net.weight)                    # ramp cancels
    S = jnp.einsum("ka,kab,kb->ab", jnp.conj(lam), G, lam)
    return lam * z, S, jnp.asarray([m for _, m in sur.modes])


def n_phi_for(snr, safety=4.0, minimum=256):
    """Quadrature points that resolve the phi_c peak (half-width ~1/(2 rho)) at network SNR `snr`.
    A power of two, since it is static under jit; at SNR 25 the marginal converges by 256."""
    n = max(minimum, int(np.ceil(safety * 4.0 * np.pi * float(snr))))
    return 1 << int(np.ceil(np.log2(n)))


DEFAULT_N_PHI = 1024        # right for SNR <~ 40


def log_likelihood(sur, net, params, phi_c=None, n_phi=DEFAULT_N_PHI):
    """ln L up to -<s|s>/2; phi_c marginalised by quadrature unless given.

    params: mtot (detector frame, Msun), q >= 1, chi1, chi2, d_l (Mpc), cos_iota,
    psi, ra, dec, t_c (s from segment start, geocentre).
    """
    lz, S, ms = sufficient_stats(sur, net, params["mtot"], params["q"], params["chi1"], params["chi2"],
                                 params["d_l"], params["cos_iota"], params["psi"], params["ra"],
                                 params["dec"], params["t_c"])

    def lnL_at(phic):
        ph = jnp.exp(-1j * ms * phic)
        return jnp.real(jnp.sum(lz * ph[None, :])) - 0.5 * jnp.real(jnp.einsum("a,ab,b->", jnp.conj(ph), S, ph))

    if phi_c is not None:
        return lnL_at(phi_c)
    grid = jnp.arange(n_phi) * (2.0 * jnp.pi / n_phi)
    return jax.scipy.special.logsumexp(jax.vmap(lnL_at)(grid)) - jnp.log(n_phi)


def optimal_snr(sur, net, params, phi_c=0.0):
    """sqrt(<h|h>) of the multi-mode signal at the given phi_c."""
    _, S, ms = sufficient_stats(sur, net, params["mtot"], params["q"], params["chi1"], params["chi2"],
                                params["d_l"], params["cos_iota"], params["psi"], params["ra"],
                                params["dec"], params["t_c"])
    ph = jnp.exp(-1j * ms * phi_c)
    return jnp.sqrt(jnp.real(jnp.einsum("a,ab,b->", jnp.conj(ph), S, ph)))


def signal_fd(sur, net, params, phi_c):
    """Per-detector h_k(f), (K, Nf), e.g. for injections."""
    H = templates_fd(sur, net, params["mtot"], params["q"], params["chi1"], params["chi2"])
    lam, delay = mode_coefficients(net, sur.modes, params["d_l"], params["cos_iota"],
                                   params["psi"], params["ra"], params["dec"])
    ms = jnp.asarray([m for _, m in sur.modes])
    lam = lam * jnp.exp(-1j * ms * phi_c)[None, :]
    ramp = jnp.exp(-2j * jnp.pi * net.freqs[None, :] * (params["t_c"] + delay - net.t_ref)[:, None])
    return jnp.einsum("km,mf->kf", lam, H) * ramp
