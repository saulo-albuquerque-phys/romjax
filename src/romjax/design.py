"""Training designs: where in (q, chi1, chi2) the training systems go.

The draw is deterministic: the same seed and settings give the same systems
in the same order.

`q_density`:
  "uniform" -- uniform in q.
  "edge"    -- density proportional to 1 + (w - 1) max(0, (q_knee - q) / (q_knee - 1)):
               `q_weight` times uniform at q = 1, falling linearly to uniform at
               `q_knee`. The fit has support on one side only at q = 1, where
               the body-exchange symmetry makes the targets stationary along
               chi1 = chi2; density is what fixes the resulting error rise (the
               defaults halve the worst cell for SEOBNRv5HM).
`chi1_density`:
  "uniform" or "high" -- density ramping from 1 at `chi1_knee` to
               `chi1_weight` at +chi_max: the waveform varies fastest at high
               aligned spin (orbital hang-up), by a factor ~3.4 across the box.

All of q is drawn first, then chi1, then chi2, so a draw of n systems is NOT
a prefix of a draw of 2n. Nested training sets are prefixes of ONE draw.
"""

from __future__ import annotations

import numpy as np


def _inverse_transform(rng, n, lo, hi, dens_fn):
    grid = np.linspace(lo, hi, 4001)
    dens = dens_fn(grid)
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (dens[1:] + dens[:-1]) * np.diff(grid))])
    return np.interp(rng.uniform(0.0, cdf[-1], n), cdf, grid)


def draw_theta(rng, n, q_max=8.0, chi_max=0.8, q_density="uniform", q_knee=2.0, q_weight=4.0,
               chi1_density="uniform", chi1_knee=0.3, chi1_weight=3.0):
    """(n, 3) array of (q, chi1z, chi2z)."""
    if q_density == "uniform":
        q = rng.uniform(1.0, q_max, n)
    elif q_density == "edge":
        w = float(q_weight)
        q = _inverse_transform(rng, n, 1.0, q_max,
                               lambda g: 1.0 + (w - 1.0) * np.clip((q_knee - g) / (q_knee - 1.0), 0.0, None))
    else:
        raise ValueError(f"q_density must be 'uniform' or 'edge', got {q_density!r}")
    if chi1_density == "uniform":
        c1 = rng.uniform(-chi_max, chi_max, n)
    elif chi1_density == "high":
        w = float(chi1_weight)
        c1 = _inverse_transform(rng, n, -chi_max, chi_max,
                                lambda g: 1.0 + (w - 1.0) * np.clip((g - chi1_knee) / (chi_max - chi1_knee),
                                                                    0.0, None))
    else:
        raise ValueError(f"chi1_density must be 'uniform' or 'high', got {chi1_density!r}")
    return np.column_stack([q, c1, rng.uniform(-chi_max, chi_max, n)])
