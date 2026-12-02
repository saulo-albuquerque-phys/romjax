"""The time grid every surrogate lives on, and the Fourier conventions tied to it.

Everything downstream (targets, bases, the likelihood) is defined relative to
ONE grid, so it is an object, not module constants: a surrogate stores the
grid it was built on, and a dataset records the grid it was generated on.

Default (the paper's models): uniform, dt = 0.2 M on [-5000, 130) M, peak of
|h22| at t = 0, Planck taper over the first 500 M. That is 25650 samples, and
no downsampling: the uniform grid is what makes resampling onto the data grid
index arithmetic in the likelihood (see `romjax.likelihood`, to come).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def planck_taper(t, t0, t1):
    """0 at t<=t0, 1 at t>=t1, C-infinity in between."""
    w = np.ones_like(t)
    w[t <= t0] = 0.0
    mid = (t > t0) & (t < t1)
    z = (t1 - t0) / (t[mid] - t0) + (t1 - t0) / (t[mid] - t1)
    with np.errstate(over="ignore"):
        w[mid] = 1.0 / (1.0 + np.exp(z))
    return w


@dataclass(frozen=True)
class TimeGrid:
    """Uniform grid t/M in [t_start, t_end) with spacing dt, tapered at the start."""
    dt: float = 0.2
    t_start: float = -5000.0
    t_end: float = 130.0
    taper_len: float = 500.0
    nfft: int = 1 << 15
    x_band: tuple = (0.0081, 0.2)        # M f band of the flat-PSD validation product
    t: np.ndarray = field(init=False, repr=False, compare=False)
    taper: np.ndarray = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        t = np.arange(self.t_start, self.t_end, self.dt)
        object.__setattr__(self, "t", t)
        object.__setattr__(self, "taper", planck_taper(t, self.t_start, self.t_start + self.taper_len))

    @property
    def n(self):
        return len(self.t)

    @property
    def peak_index(self):
        return int(np.argmin(np.abs(self.t)))

    @property
    def x(self):
        """x = M f >= 0 of `ft_pos`."""
        return np.arange(self.nfft // 2) / (self.nfft * self.dt)

    def ft_pos(self, a):
        """FT with the e^{-2 pi i f t} convention, f >= 0 half, complex input allowed."""
        return np.fft.fft(a, n=self.nfft)[: self.nfft // 2] * self.dt

    def as_dict(self):
        return dict(dt=self.dt, t_start=self.t_start, t_end=self.t_end,
                    taper_len=self.taper_len, nfft=self.nfft)


DEFAULT_GRID = TimeGrid()


# --------------------------------------------------------------------------
# sampling for the reduction: all of the grid (default) or a subset of it
# --------------------------------------------------------------------------
#
# The bases are built and the targets projected on NODES; at the end of the
# build every basis function is spline-interpolated back onto the full grid,
# so the surrogate evaluates exactly as the default does. Downsampling buys
# build time and costs the spline error, nothing at evaluation.

@dataclass(frozen=True)
class FullGrid:
    """Every sample, unit weights: the paper's models."""
    name: str = "full"

    def nodes(self, grid: TimeGrid):
        return np.arange(grid.n), np.ones(grid.n)


@dataclass(frozen=True)
class Downsample:
    """Nodes spaced by max(dt_merger, rel * |t|) before the peak and dt_merger after
    it: geometric in time to merger, as MLGW samples its residuals. Weights are
    trapezoid quadrature, so inner products on the nodes approximate those on
    the full grid instead of over-weighting the dense merger.

    `breaks`: times where the targets have a kink at fixed t, always nodes, and
    the spline is split there. The PN trends are clipped at 1 M before the peak
    (t = -1): a spline across that kink rings to 0.04 rad in P22, against
    1e-7 rad everywhere else."""
    rel: float = 0.005
    dt_merger: float = 0.2            # 0.6 leaves 8e-4 rad in P22 at merger; 0.2: 9e-8
    breaks: tuple = (-1.0,)
    name: str = "downsample"

    def nodes(self, grid: TimeGrid):
        t, idx, k = grid.t, [0], 0
        while k < grid.n - 1:
            step = max(self.dt_merger, self.rel * abs(t[k])) if t[k] < 0 else self.dt_merger
            k = min(grid.n - 1, k + max(1, int(round(step / grid.dt))))
            idx.append(k)
        idx += [int(np.argmin(np.abs(t - b))) for b in self.breaks]
        idx = np.array(sorted(set(idx)))
        tn = t[idx]
        w = np.zeros(len(tn))
        w[:-1] += 0.5 * np.diff(tn) / grid.dt
        w[1:] += 0.5 * np.diff(tn) / grid.dt
        return idx, w


def expand_to_grid(E, t_nodes, t, breaks=()):
    """Basis functions on the nodes (n, n_nodes) -> on the full grid (n, Nt):
    cubic splines, one per interval between `breaks` (each break a node)."""
    from scipy.interpolate import CubicSpline
    E = np.asarray(E)
    edges = [t[0] - 1.0] + sorted(t_nodes[np.argmin(np.abs(t_nodes - b))] for b in breaks) + [t[-1] + 1.0]
    out = np.empty((E.shape[0], len(t)))
    for lo, hi in zip(edges[:-1], edges[1:]):
        sn = (t_nodes >= lo) & (t_nodes <= hi)
        sg = (t >= lo) & (t <= hi)
        out[:, sg] = CubicSpline(t_nodes[sn], E[:, sn].T, axis=0)(t[sg]).T
    return out
