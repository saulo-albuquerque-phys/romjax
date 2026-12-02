"""Held-out accuracy of a surrogate against the dataset it was built from.

Two kinds of number, in the flat-PSD f > 0 product over the grid's band:
per MODE, against the truth rotated into the surrogate's frame; and COMBINED,
the mismatch of h_+ at a fixed inclination with every mode summed, maximised
over one overall phase. Only the combined number sees the RELATIVE phases
between modes: a per-mode table can be perfect while the waveform is wrong.
"""

from __future__ import annotations

from math import factorial

import numpy as np

from romjax.grid import TimeGrid
from romjax.representation import align_truth, peak_phase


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


def sYlm_real(l, m, iota, s=-2, xp=np):
    """_sY_lm(iota, 0), real: (-1)^s sqrt((2l+1)/4pi) d^l_{m,-s}(iota)."""
    c, sn = xp.cos(iota / 2.0), xp.sin(iota / 2.0)
    d = sum(coef * c ** a * sn ** b for coef, a, b in _wigner_d_terms(l, m, -s))
    return (-1) ** s * np.sqrt((2 * l + 1) / (4 * np.pi)) * d


def plus_polarisation(modes_dict, modes, inclination):
    """h_+(t) at (iota, phi = 0) from m > 0 modes and the aligned-spin reflection symmetry."""
    hp = 0.0
    for l, m in modes:
        yp, ym = sYlm_real(l, m, inclination), sYlm_real(l, -m, inclination)
        hp = hp + (yp + (-1) ** l * ym) * np.asarray(modes_dict[(l, m)]).real
    return hp


def mismatch(a, b):
    ip = lambda u, v: np.sum(np.conj(u) * v)
    return 1.0 - abs(ip(a, b)) / np.sqrt(ip(a, a).real * ip(b, b).real)


def _summary(a):
    a = np.asarray(a)
    return dict(median=float(np.median(a)), p90=float(np.quantile(a, 0.9)), max=float(a.max()))


def held_out_mismatch(sur, h_rows, theta, modes, grid: TimeGrid, log=print, inclination=np.pi / 3):
    """`h_rows`: iterable of raw mode arrays (n_modes, Nt) for the systems in `theta`."""
    band = (grid.x >= grid.x_band[0]) & (grid.x <= grid.x_band[1])
    W = grid.taper
    mm = {lm: [] for lm in modes}; comb, comb_22 = [], []
    for h, (q, c1, c2) in zip(h_rows, theta):
        pred = {lm: np.asarray(v) for lm, v in sur.modes_td(float(q), float(c1), float(c2)).items()}
        h = np.asarray(h).astype(complex)
        phi0 = 0.0 if not np.isfinite(sur.ref_angle) else peak_phase(h, modes, grid, sur.ref_angle)
        ht = align_truth(h, modes, phi0) * W[None, :]
        true = {lm: ht[j] for j, lm in enumerate(modes)}
        for lm in modes:
            H1, H2 = grid.ft_pos(np.conj(true[lm]))[band], grid.ft_pos(np.conj(pred[lm]))[band]
            if np.sum(np.abs(H1) ** 2) > 0:
                mm[lm].append(mismatch(H1, H2))
        comb.append(mismatch(grid.ft_pos(plus_polarisation(true, modes, inclination))[band],
                             grid.ft_pos(plus_polarisation(pred, modes, inclination))[band]))
        comb_22.append(mismatch(grid.ft_pos(plus_polarisation(true, [(2, 2)], inclination))[band],
                                grid.ft_pos(plus_polarisation(pred, [(2, 2)], inclination))[band]))
    report = {lm: _summary(mm[lm]) for lm in modes}
    report["h+ all modes"] = _summary(comb)
    report["h+ (2,2) only"] = _summary(comb_22)
    # per system, in test order: lets a configuration be chosen on one part of
    # the test set and reported on the other
    report["per_system"] = {"h+ all modes": [float(v) for v in comb], "h+ (2,2) only": [float(v) for v in comb_22]}
    if log:
        log(f"  {'':14s} {'median':>10s} {'90%':>10s} {'max':>10s}")
        for k, r in report.items():
            if "median" not in r:
                continue
            log(f"  {str(k):14s} {r['median']:10.1e} {r['p90']:10.1e} {r['max']:10.1e}")
    return report
