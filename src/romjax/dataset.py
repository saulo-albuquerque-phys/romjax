"""Training datasets: HDF5 files of raw modes on a common grid.

Schema (the one scripts/generate_dataset.py writes; every dataset, the
production ones included, has it):

    theta   (N, 3)              q, chi1, chi2
    modes   (n_modes, 2)        (l, m), m > 0, containing (2,2)
    h       (N, n_modes, Nt)    complex r h_lm / M, peak of |h22| at t = 0
    done    (N,) bool           generated rows
    attrs   model, cache_version, phase_reference, dt_M, t_start_M, t_end_M,
            q_density (+ q_weight, q_knee), model settings

Rows are read lazily: a 6000-system, 7-mode dataset is 8 GB.
"""

from __future__ import annotations

import h5py
import numpy as np

from romjax.grid import TimeGrid


class Dataset:
    def __init__(self, path):
        self.path = path
        self.f = h5py.File(path, "r")
        f = self.f
        self.theta = f["theta"][...]
        self.modes = [tuple(int(v) for v in m) for m in f["modes"][...]]
        done = f["done"][...]
        assert done.all(), f"{int((~done).sum())} rows of {path} are not generated"
        self.model = str(f.attrs.get("model", ""))
        self.cache_version = int(f.attrs.get("cache_version", 1))
        # The phase must be read where the model pins it (its first sample). Read at
        # the peak, NRHybSur3dq8's odd modes get random signs. Refuse rather than
        # repair: a per-system sign fix is a coin flip where the odd modes are small.
        ref = str(f.attrs.get("phase_reference", "peak" if self.model == "NRHybSur3dq8" else "start"))
        if ref != "start":
            raise ValueError(f"{path} was generated with phase_reference='{ref}'; regenerate it")
        self.grid = TimeGrid(dt=float(f.attrs.get("dt_M", 0.2)),
                             t_start=float(f.attrs.get("t_start_M", -5000.0)),
                             t_end=float(f.attrs.get("t_end_M", 130.0)))
        assert f["h"].shape[-1] == self.grid.n, "dataset length does not match its grid"

    @property
    def n(self):
        return len(self.theta)

    def h(self, i):
        """Raw modes of system i, (n_modes, Nt)."""
        return self.f["h"][i]

    def describe(self):
        a = self.f.attrs
        out = f"model {self.model}, q_density={a.get('q_density', 'uniform')}"
        if str(a.get("q_density", "uniform")) != "uniform" and "q_weight" in a:
            out += f" (w={a['q_weight']:g}, knee={a['q_knee']:g})"
        settings = str(a.get("model_settings", a.get("pyseobnr", "")))
        if settings:
            out += f", model settings [{settings}]"
        if "source_version" in a:
            out += f", {a['source_version']}"
        return out
