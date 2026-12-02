"""Quality filters: training systems where the waveform MODEL itself misbehaves.

An interpolating regressor has no defence against a single corrupted training
centre: it puts a bump of that size on every healthy neighbour, and the
held-out error of the affected mode gets WORSE as the pocket is sampled more
densely. Filters drop such systems from basis, training and test, and every
number quoted for a filtered surrogate must say so.
"""

from __future__ import annotations

import numpy as np

from romjax.grid import TimeGrid

LATE_M = 60.0          # a mode must have rung down by here (healthy: < 4.4% of its peak)

# Peak-amplitude ratio of each subdominant mode to the (2,2) at the 99.5th
# percentile of HEALTHY systems: a 2000-system TEOBResumS scan (2026-09-17)
# with the failed attachments removed. Failures sit at 2-500x these values.
HEALTHY_PEAK_RATIO = {(2, 1): 0.405, (3, 3): 0.340, (3, 2): 0.230, (4, 4): 0.148,
                      (4, 3): 0.122, (5, 5): 0.247}
RATIO_MARGIN = 1.5     # exclude above 1.5x the healthy 99.5%
DECAY_MAX = 0.06       # |h|(t >= 60 M) / peak: clean modes reach 0.044 at most


def attachment_failure(h, modes, grid: TimeGrid, ratio_margin=RATIO_MARGIN, decay_max=DECAY_MAX):
    """Has the model's merger-ringdown attachment failed for any subdominant mode?

    Returns (bad, reason). Per mode: (i) its peak exceeds `ratio_margin` times its
    own healthy 99.5% ratio to the (2,2) -- an attached ringdown of the wrong size
    (TEOBResumS (4,3) near q = 1, chi1 = chi2; (3,2) at high q, chi1 ~ -0.75);
    (ii) at t >= 60 M it still exceeds `decay_max` of its own peak -- it has not
    rung down (TEOBResumS (5,5) for chi1 >~ +0.45, chi2 <~ -0.2).
    Excludes ~3% of a TEOBResumS training set and none of IMRPhenomTHM's.
    """
    late = grid.t >= LATE_M
    a22 = np.abs(h[modes.index((2, 2))]).max()
    for j, lm in enumerate(modes):
        if lm == (2, 2):
            continue
        a = np.abs(h[j]); pk = a.max()
        limit = ratio_margin * HEALTHY_PEAK_RATIO.get(lm, 0.4)
        if pk > limit * a22:
            return True, f"{lm} peak {pk/a22:.2f} x (2,2), limit {limit:.2f}"
        # only for modes that matter: where an odd mode vanishes its late/peak is
        # noise over noise (27 false positives on NRHybSur3dq8's map)
        if pk > 1e-3 * a22 and a[late].max() > decay_max * pk:
            return True, f"{lm} at t>={LATE_M:.0f}M is {a[late].max()/pk:.3f} x its peak"
    return False, ""


FILTERS = {"attachment": attachment_failure}
