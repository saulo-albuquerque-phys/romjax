"""Representation: raw modes h_lm(t) -> smooth target functions, and back.

Default `CoorbitalAmpPhase` (aligned spins, any set of modes containing the (2,2)).
Every mode shares the orbital phase, so h_lm ~ (slow) x e^{i m Phi_22 / 2}.
The (2,2) is represented by its amplitude and phase; every other mode in the
CO-ORBITAL frame,

    c_lm(t) = h_lm(t) e^{-i m Phi_22(t) / 2}                (slowly varying)

as real and imaginary parts. This removes the fast oscillation (tens of basis
elements per mode instead of hundreds) and keeps odd-m modes, which vanish at
q = 1, chi1 = chi2 and have no phase there, smooth through zero. It is what
NRSur does.

Targets, per system, all multiplied by the taper W:
    (2,2) : A_22 * W,   Phi_22 - Phi_0PN
    (l,m) : Re c_lm * W,  Im c_lm * W          for every other mode

Phase convention: Phi_22 = unwrapped arg h22, zero at the peak, DECREASING in
time (h_22 ~ e^{-2 i phi_orb}, the LAL / gwsurrogate convention).

Options (PN residuals, as MLGW does): `pn_phase_order` subtracts a TaylorT3
phase through that PN order instead of the 0PN trend; `amp_pn` divides the
(2,2) amplitude target by the leading-order PN amplitude. Both are exact,
invertible trends: they change how compressible the targets are, nothing else.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

from romjax.coords import phi_0pn, pn_amplitude, pn_phase_trend
from romjax.grid import TimeGrid

BRANCH_HALF_WIDTH_M = 200.0     # window used to measure the odd-m phase


def coorbital(h_lm, m, phi22):
    """h_lm -> c_lm = h_lm e^{-i m phi22 / 2}. Works for numpy and jnp."""
    return h_lm * np.exp(-1j * m * phi22 / 2.0) if isinstance(h_lm, np.ndarray) \
        else h_lm * jnp.exp(-1j * m * phi22 / 2.0)


def target_name(lm, part):
    return f"{part}_{lm[0]}{lm[1]}"


# --------------------------------------------------------------------------
# the odd-m 2 pi branch
# --------------------------------------------------------------------------
#
# The co-orbital rotation divides the (2,2) phase by 2, so the alignment phase
# phi0 is needed mod 4 pi, but the (2,2) defines it only mod 2 pi. On the wrong
# branch every odd-m target flips sign, e^{-i m pi} = -1, at random theta, which
# no interpolant can follow. Datasets aligned at generation (cache_version >= 3)
# are on one branch; `branch_concentration` MEASURES that rather than trusting
# the version, and `peak_phase` repairs a two-branch dataset with an odd mode.

def odd_m_reference_mode(modes):
    """The odd-m mode used to fix the orbital-phase branch: (3,3) if present, else (2,1)."""
    for lm in ((3, 3), (2, 1), (4, 3), (5, 5)):
        if lm in modes:
            return lm
    return None


def odd_m_coorbital(h, modes, grid: TimeGrid, lm=None, half_width_M=BRANCH_HALF_WIDTH_M):
    """Coherent average of an odd mode's co-orbital value around the (2,2) peak.

    Reading the phase from the single sample at the peak is noisy exactly where
    the odd modes are weak (q -> 1, chi1 -> chi2); summing the slowly varying
    c_lm over a window is coherent. Returns a complex number whose ARGUMENT is
    the quantity of interest and whose MODULUS says how much to trust it.
    """
    lm = lm or odd_m_reference_mode(modes)
    if lm is None:
        return None
    i22, j, m = modes.index((2, 2)), modes.index(lm), lm[1]
    k0 = grid.peak_index
    phi22 = np.unwrap(np.angle(h[i22].astype(complex)))
    phi22 = phi22 - phi22[k0]
    half = max(1, int(half_width_M / grid.dt))
    sl = slice(max(0, k0 - half), min(h.shape[-1], k0 + half + 1))
    return complex(np.sum(h[j][sl].astype(complex) * np.exp(-1j * m * phi22[sl] / 2.0)))


def branch_concentration(h_iter, modes, grid: TimeGrid):
    """(R1, R2, ref_angle): amplitude-weighted circular concentrations of the odd
    reference mode's co-orbital phase at the peak.

        R2 ~ 1   the phase is a tight function of theta MOD PI;
        R1 ~ R2  one branch: odd-m signs agree, targets are smooth;
        R1 << R2 two branches pi apart: odd-m targets flip sign with theta.
    """
    z = [odd_m_coorbital(np.asarray(h), modes, grid) for h in h_iter]
    z = np.array([v for v in z if v is not None and np.isfinite(v)])
    if len(z) == 0:
        return 1.0, 1.0, None
    w, a = np.abs(z), np.angle(z)
    R1 = float(np.abs(np.sum(w * np.exp(1j * a)) / np.sum(w)))
    m2 = np.sum(w * np.exp(2j * a)) / np.sum(w)
    return R1, float(np.abs(m2)), float(np.angle(m2) / 2.0)


def peak_phase(h, modes, grid: TimeGrid, ref_angle=None):
    """The (2,2) phase at the peak, phi0, with its 2 pi branch fixed by an odd mode:
    the branch that puts the odd mode's co-orbital phase within pi/2 of `ref_angle`."""
    i22 = modes.index((2, 2))
    phi0 = np.unwrap(np.angle(h[i22].astype(complex)))[grid.peak_index]
    lm = odd_m_reference_mode(modes)
    if ref_angle is not None and lm is not None:
        a = np.angle(odd_m_coorbital(h, modes, grid, lm)) - lm[1] * phi0 / 2.0
        if np.cos(a - ref_angle) < 0:
            phi0 += 2.0 * np.pi             # the other branch: flips every odd m
    return phi0


def align_truth(h, modes, phi0):
    """Rotate raw modes so the orbital phase is zero at the (2,2) peak:
    h_lm -> h_lm e^{-i m phi0 / 2}."""
    return np.stack([h[i].astype(complex) * np.exp(-1j * lm[1] * phi0 / 2.0)
                     for i, lm in enumerate(modes)])


# --------------------------------------------------------------------------
# the representation
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class CoorbitalAmpPhase:
    pn_phase_order: float = 0.0     # 0: the 0PN trend of the paper's models
    amp_pn: bool = False            # A22 target = A22 W / A_PN instead of A22 W
    name: str = "coorbital"

    def phase_trend(self, eta, t, xp=jnp):
        if self.pn_phase_order == 0.0:
            return phi_0pn(eta, t, xp=xp)
        return pn_phase_trend(eta, t, self.pn_phase_order, xp=xp)

    def amp_scale(self, eta, t, xp=jnp):
        return pn_amplitude(eta, t, xp=xp) if self.amp_pn else 1.0

    def target_names(self, modes):
        names = ["A22", "P22"]
        for lm in modes:
            if lm != (2, 2):
                names += [target_name(lm, "Re"), target_name(lm, "Im")]
        return tuple(names)

    def targets(self, h, modes, grid: TimeGrid, eta, aligned=True, ref_angle=None):
        """One system's raw modes (n_modes, Nt) -> {name: (Nt,)}.

        `aligned`: the dataset was rotated at generation so the orbital phase is
        zero at the peak on one branch; otherwise phi0 is re-fixed per system
        against `ref_angle`.
        """
        i22 = modes.index((2, 2))
        h22 = h[i22].astype(complex)
        phi0 = 0.0 if aligned else peak_phase(h, modes, grid, ref_angle)
        phi22_raw = np.unwrap(np.angle(h22))
        phi22_raw = phi22_raw - phi22_raw[grid.peak_index] + phi0
        phi22 = phi22_raw - phi0
        if phi22[0] < 0:
            # a flipped convention negates C_lm in the likelihood (iota -> pi - iota);
            # refuse rather than silently conjugate
            raise ValueError("arg h22 increases in time; expected the e^{-i m phi} convention")
        W = grid.taper
        out = {"A22": np.abs(h22) * W / self.amp_scale(eta, grid.t, xp=np),
               "P22": phi22 - self.phase_trend(eta, grid.t, xp=np)}
        for i, lm in enumerate(modes):
            if lm == (2, 2):
                continue
            # co-orbital frame with the RAW phase: phi0 cancels against the
            # alignment rotation. Using the referenced phase alone would leave
            # e^{i m phi0/2} in c_lm, which winds with theta -- invisible to a
            # per-mode mismatch, visible in the combined one.
            c = coorbital(h[i].astype(complex), lm[1], phi22_raw)
            out[target_name(lm, "Re")] = c.real * W
            out[target_name(lm, "Im")] = c.imag * W
        return out

    def slow_parts(self, T, modes, eta, t):
        """Reconstructed targets {name: (Nt,)} -> (A_22, Phi_22, {lm: c_lm}), jnp.

        Anything that RESAMPLES the waveform should interpolate these slow pieces
        and rebuild the oscillation on the target grid, never interpolate h_lm:
        linear interpolation of an oscillation attenuates it coherently, which
        mismatch cannot see and ln L can (2.35 nats, measured).
        """
        phi22 = self.phase_trend(eta, t) + T["P22"]
        c = {lm: T[target_name(lm, "Re")] + 1j * T[target_name(lm, "Im")]
             for lm in modes if lm != (2, 2)}
        return T["A22"] * self.amp_scale(eta, t), phi22, c

    @staticmethod
    def modes_from_slow(amp22, phi22, c):
        """Inertial-frame modes {(l,m): (Nt,) complex}; the (2,2) is A e^{+i phi}."""
        out = {(2, 2): amp22 * jnp.exp(1j * phi22)}
        for lm, clm in c.items():
            out[lm] = clm * jnp.exp(1j * lm[1] * phi22 / 2.0)
        return out


REPRESENTATIONS = {"coorbital": CoorbitalAmpPhase}


def representation_from_record(rec):
    """{"name": ..., **fields} (as saved in a surrogate) -> the instance."""
    rec = dict(rec)
    return REPRESENTATIONS[rec.pop("name")](**rec)
