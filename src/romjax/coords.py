"""Input coordinates of the regression, and the phase trend removed before it.

Aligned spins: theta = (q, chi1, chi2) is mapped to the NRHybSur3dq8 fit
coordinates (log q, chi_hat, chi_a) (Varma et al. 2019, Eqs. 4-5), in which
the coefficients are smoother than in theta itself. Written once with an
array-module argument so numpy (build time) and jnp (evaluation, with
gradients back to theta) share one formula.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np


def varma_coordinates(q, chi1, chi2, xp=jnp):
    """(log q, chi_hat, chi_a)."""
    eta = q / (1.0 + q) ** 2
    chi_wt = (q * chi1 + chi2) / (1.0 + q)
    chi_hat = (chi_wt - 38.0 * eta / 113.0 * (chi1 + chi2)) / (1.0 - 76.0 * eta / 113.0)
    chi_a = 0.5 * (chi1 - chi2)
    return xp.stack([xp.log(q), chi_hat, chi_a])


def varma_coordinates_np(theta):
    """(N, 3) theta -> (N, 3) fit coordinates, numpy."""
    theta = np.asarray(theta, dtype=float)
    return varma_coordinates(theta[:, 0], theta[:, 1], theta[:, 2], xp=np).T


def symmetric_mass_ratio(q):
    return q / (1.0 + q) ** 2


def phi_0pn(eta, t, xp=jnp):
    """Leading-order GW phase referenced to the peak, 2 phi_orb, TaylorT3 at 0PN.

    Only a trend to subtract before interpolating; its accuracy is irrelevant.
    """
    tau = xp.clip(-t, 1.0, None)
    return 2.0 / eta * (eta * tau / 5.0) ** (5.0 / 8.0)


# --------------------------------------------------------------------------
# post-Newtonian trends (optional residual representations)
# --------------------------------------------------------------------------
#
# TaylorT3, non-spinning, as functions of Theta = eta tau / 5 (tau = time to the
# peak in M, clipped at 1 M like phi_0pn). Blanchet, Living Rev. Rel. 17, 2
# (2014), Eqs. (316)-(317). These are TRENDS subtracted before the reduction and
# added back after it: any smooth function of (eta, t) is exactly invertible, so
# a wrong coefficient or the series' breakdown near merger costs compressibility,
# never correctness.

PN_ORDERS = (0.0, 1.0, 1.5, 2.0)


def _theta_pn(eta, t, xp):
    tau = xp.clip(-t, 1.0, None)
    return eta * tau / 5.0


def pn_phase_trend(eta, t, order=0.0, xp=jnp):
    """GW (2,2) phase trend 2 phi_orb(Theta) through `order` PN; order 0 is `phi_0pn`."""
    if order not in PN_ORDERS:
        raise ValueError(f"PN phase order {order} not in {PN_ORDERS}")
    th = _theta_pn(eta, t, xp)
    s = 1.0
    if order >= 1.0:
        s = s + (3715.0 / 8064.0 + 55.0 / 96.0 * eta) * th ** -0.25
    if order >= 1.5:
        s = s - 0.75 * np.pi * th ** -0.375
    if order >= 2.0:
        s = s + (9275495.0 / 14450688.0 + 284875.0 / 258048.0 * eta
                 + 1855.0 / 2048.0 * eta ** 2) * th ** -0.5
    return 2.0 / eta * th ** 0.625 * s


def pn_amplitude(eta, t, xp=jnp):
    """Leading-order |r h_22 / M| = 8 sqrt(pi/5) eta x, with x = Theta^{-1/4} / 4."""
    return 8.0 * np.sqrt(np.pi / 5.0) * eta * 0.25 * _theta_pn(eta, t, xp) ** -0.25
