"""bilby's detector-response functions in JAX.

Line-for-line translations of `bilby_cython.geometry`:
  get_polarization_tensor  -> `polarization_tensors`
  three_by_three_matrix_contraction with the detector tensor -> `antenna_pattern`
  time_delay_from_geocenter -> `time_delay_from_geocenter`

Detector tensors and vertices are bilby's own numbers (bilby 2.8.2,
`get_empty_interferometer(name).detector_tensor / .vertex`), so the only
difference from bilby is that everything is traceable: jit, grad and vmap over
(ra, dec, psi) all work.

GMST is an input (radians). It changes by 7e-5 rad per second, so over a t_c
prior window of +-0.1 s it is a constant: compute it once per event with
`gmst_from_gps`.

Sign conventions, identical to bilby / LAL:
  Delta t_k = t_det - t_geo = -(vertex . n_hat) / c,
  h_k(f)    = (F+ h+ + Fx hx) exp(-2 pi i f Delta t_k).
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

C_LIGHT = 299792458.0

DETECTOR_TENSOR = {
    "H1": np.array([[-0.3926141, -0.07761341, -0.24738904],
                    [-0.07761341, 0.31952407, 0.22799783],
                    [-0.24738904, 0.22799783, 0.07309003]]),
    "L1": np.array([[0.41128086, 0.14021027, 0.24729459],
                    [0.14021027, -0.10900569, -0.18161563],
                    [0.24729459, -0.18161563, -0.30227517]]),
    "V1": np.array([[0.24387404, -0.09908378, -0.23257622],
                    [-0.09908378, -0.44782584, 0.1878331],
                    [-0.23257622, 0.1878331, 0.2039518]]),
}
VERTEX = {
    "H1": np.array([-2161414.92636, -3834695.17888835, 4600350.22663899]),
    "L1": np.array([-74276.04472379, -5496283.71970837, 3224257.01743562]),
    "V1": np.array([4546374.0990026, 842989.69762633, 4378576.96240928]),
}


def gmst_from_gps(gps_time: float) -> float:
    """Greenwich mean sidereal time mod 2 pi, via bilby_cython (numpy, setup only)."""
    from bilby_cython.time import greenwich_mean_sidereal_time
    return float(np.fmod(greenwich_mean_sidereal_time(gps_time), 2 * np.pi))


def wave_frame(ra, dec, gmst, psi):
    """(m, n, omega) of bilby's `_vectors_for_polarization_tensor`."""
    phi = ra - gmst
    theta = jnp.pi / 2 - dec
    cphi, sphi = jnp.cos(phi), jnp.sin(phi)
    cth, sth = jnp.cos(theta), jnp.sin(theta)
    cpsi, spsi = jnp.cos(psi), jnp.sin(psi)
    m = jnp.stack([-cth * cphi * spsi + sphi * cpsi,
                   -cth * sphi * spsi - cphi * cpsi,
                   sth * spsi])
    n = jnp.stack([-cth * cphi * cpsi - sphi * spsi,
                   -cth * sphi * cpsi + cphi * spsi,
                   sth * cpsi])
    return m, n, jnp.cross(m, n)


def polarization_tensors(ra, dec, gmst, psi):
    """e_plus = m m - n n,  e_cross = m n + n m  (bilby `_plus`, `_cross`)."""
    m, n, _ = wave_frame(ra, dec, gmst, psi)
    return jnp.outer(m, m) - jnp.outer(n, n), jnp.outer(m, n) + jnp.outer(n, m)


def antenna_pattern(det_tensor, ra, dec, gmst, psi):
    """(F+, Fx) = D : e_plus, D : e_cross. `det_tensor` is (3,3) or (K,3,3)."""
    e_plus, e_cross = polarization_tensors(ra, dec, gmst, psi)
    return jnp.sum(det_tensor * e_plus, axis=(-2, -1)), jnp.sum(det_tensor * e_cross, axis=(-2, -1))


def time_delay_from_geocenter(vertex, ra, dec, gmst):
    """bilby `time_delay_geocentric(vertex, geocenter, ...)`: (0 - vertex) . n_hat / c."""
    phi = ra - gmst
    theta = jnp.pi / 2 - dec
    n_hat = jnp.stack([jnp.sin(theta) * jnp.cos(phi), jnp.sin(theta) * jnp.sin(phi), jnp.cos(theta)])
    return -(vertex @ n_hat) / C_LIGHT


def network_arrays(names):
    """Stacked (K,3,3) tensors and (K,3) vertices for a list of detector names."""
    return (jnp.asarray(np.stack([DETECTOR_TENSOR[n] for n in names])),
            jnp.asarray(np.stack([VERTEX[n] for n in names])))
