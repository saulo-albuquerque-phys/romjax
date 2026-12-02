"""Build a surrogate from a dataset: the pipeline with every stage swappable.

    dataset -> (quality filter) -> representation targets
            -> reduction (one basis per target, from the first n_basis systems)
            -> projection of every training + test system
            -> regression (fit coordinates -> all coefficients)
            -> Surrogate, and its held-out accuracy

`BuildConfig()` is the configuration of the paper's models. Swapping a stage
is one field: `BuildConfig(reducer=PCA(n=...))`, `BuildConfig(regressor=...)`.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field, asdict

import jax.numpy as jnp
import numpy as np

from romjax.coords import symmetric_mass_ratio, varma_coordinates_np
from romjax.dataset import Dataset
from romjax.grid import FullGrid, expand_to_grid
from romjax.quality import FILTERS
from romjax.reduction import GreedyGS
from romjax.regression import TPSRBF
from romjax.representation import CoorbitalAmpPhase, branch_concentration, odd_m_reference_mode, \
    BRANCH_HALF_WIDTH_M
from romjax.surrogate import Surrogate
from romjax.validate import held_out_mismatch


@dataclass(frozen=True)
class BuildConfig:
    n_basis: int = 1500          # systems the bases are built from
    n_test: int = 300            # the LAST n_test kept systems are held out
    # dataset ladders (one draw, nested training sets, one test set): the rows from
    # test_from_row on are the test set, whatever the quality filter keeps of them,
    # and the training set is what the filter keeps of the first n_train rows (None: all
    # rows before the test set), so every model's ladder uses the same draw rows
    n_train: int | None = None
    test_from_row: int | None = None
    representation: object = field(default_factory=CoorbitalAmpPhase)
    reducer: object = field(default_factory=GreedyGS)
    regressor: object = field(default_factory=TPSRBF)
    quality_filter: str | None = None      # key in quality.FILTERS, e.g. "attachment"
    sampling: object = field(default_factory=FullGrid)   # FullGrid() | Downsample(...)

    def record(self):
        def one(v):
            return {"name": v.name, **{k: x for k, x in asdict(v).items() if k != "name"}} \
                if hasattr(v, "name") else v
        return {k: one(getattr(self, k)) for k in self.__dataclass_fields__}


def split(keep, config):
    """(training rows, test rows) of the kept rows, in order."""
    keep = np.asarray(keep)
    if config.test_from_row is None:
        tr, te = keep[:len(keep) - config.n_test], keep[len(keep) - config.n_test:]
    else:
        tr, te = keep[keep < config.test_from_row], keep[keep >= config.test_from_row]
    if config.n_train is not None:
        if config.test_from_row is not None and config.n_train > config.test_from_row:
            raise ValueError(f"n_train={config.n_train} rows reach into the test set (row {config.test_from_row})")
        tr = tr[tr < config.n_train]
    return tr, te


def prepare(ds, config, log=print):
    """Filter, check the odd-m branch, and return the per-system target function.

    Returns (keep, excluded, targets, aligned, ref_angle): `keep` the row
    indices used, in order; `targets(i)` system i's {name: (Nt,)} targets.
    Shared by `build` and by anything that needs the same training data
    (e.g. scripts/export_coefficients.py).
    """
    grid, modes, theta, N = ds.grid, ds.modes, ds.theta, ds.n
    # ---- quality filter ----
    excluded = []
    if config.quality_filter:
        t0 = time.time()
        check = FILTERS[config.quality_filter]
        for i in range(N):
            bad, why = check(ds.h(i), modes, grid)
            if bad:
                excluded.append((i, theta[i].tolist(), why))
        log(f"{config.quality_filter} filter on {N} systems in {time.time()-t0:.0f} s: "
            f"{len(excluded)} excluded ({100*len(excluded)/N:.1f}%)")
    keep = np.array(sorted(set(range(N)) - {i for i, _, _ in excluded}), dtype=int)
    tr, te = split(keep, config)
    assert config.n_basis <= len(tr) and len(te) > 0, "not enough rows"

    # ---- is the odd-m branch consistent across theta? MEASURED, not inferred ----
    step = max(1, N // 400)
    R1, R2, ref = branch_concentration((ds.h(i) for i in range(0, N, step)), modes, grid)
    log(f"cache_version {ds.cache_version} | odd-m branch: R(mod 2pi) = {R1:.3f}, R(mod pi) = {R2:.3f}")
    if R2 < 0.5:
        raise ValueError(f"the odd-m co-orbital phase at the peak is not a function of theta "
                         f"(R mod pi = {R2:.3f}): the modes are not consistently aligned. Regenerate.")
    if R1 >= 0.8 and ds.cache_version >= 3:
        aligned, ref_angle = True, None
    else:
        aligned, ref_angle = False, ref
        log(f"  -> two branches pi apart: re-fixing per system against {ref_angle:+.3f} rad "
            f"({odd_m_reference_mode(modes)}, coherent over +-{BRANCH_HALF_WIDTH_M:.0f} M)")
    etas = symmetric_mass_ratio(theta[:, 0])
    rep = config.representation

    def targets(i):
        return rep.targets(ds.h(i), modes, grid, etas[i], aligned=aligned, ref_angle=ref_angle)

    return keep, excluded, targets, aligned, ref_angle


def build(dataset, config: BuildConfig = BuildConfig(), log=print):
    """Returns (surrogate, report). `dataset`: a path or a `Dataset`.

    report: per-mode and combined held-out mismatch, plus "keep" (row indices
    used), "excluded" (row, theta, reason) and the build timings.
    """
    ds = dataset if isinstance(dataset, Dataset) else Dataset(dataset)
    grid, modes, theta, N = ds.grid, ds.modes, ds.theta, ds.n
    rep, timings = config.representation, {}
    keep, excluded, targets, aligned, ref_angle = prepare(ds, config, log)
    names = rep.target_names(modes)

    # ---- reduction on the nodes: one basis per target function ----
    nodes, w = config.sampling.nodes(grid)
    full = len(nodes) == grid.n
    if not full:
        log(f"{config.sampling.name}: {len(nodes)} of {grid.n} samples")
    t0 = time.time()
    rows = {n: np.empty((config.n_basis, len(nodes)), np.float32) for n in names}
    idx_tr, idx_te = split(keep, config)
    for r, i in enumerate(idx_tr[:config.n_basis]):
        T = targets(i)
        for n in names:
            rows[n][r] = T[n] if full else T[n][nodes]
    bases = {n: config.reducer.fit(rows[n], w, log=log, tag=n) for n in names}
    del rows
    timings["reduction_s"] = time.time() - t0
    offsets, k = [], 0
    for n in names:
        offsets.append((k, k + len(bases[n]))); k += len(bases[n])
    log(f"{k} coefficients in total ({config.reducer.name}, {timings['reduction_s']:.0f} s)")

    # ---- projection: the basis systems are good training points too ----
    def coeffs(i):
        T = targets(i)
        if full:
            return np.concatenate([bases[n] @ T[n] for n in names])
        return np.concatenate([bases[n] @ (w * T[n][nodes]) for n in names])
    t0 = time.time()
    Y_tr = np.stack([coeffs(i) for i in idx_tr])
    timings["projection_s"] = time.time() - t0

    # ---- regression ----
    t0 = time.time()
    X = varma_coordinates_np(theta[idx_tr])
    x_mean, x_std = X.mean(0), X.std(0)
    y_mean, y_std = Y_tr.mean(0), Y_tr.std(0) + 1e-14
    # share of each target's L2 norm per standardised output (orthonormal bases)
    out_weight = np.empty(k)
    for a, b in offsets:
        out_weight[a:b] = y_std[a:b] ** 2 / np.sum(y_std[a:b] ** 2) / len(offsets)
    params = config.regressor.fit((X - x_mean) / x_std, (Y_tr - y_mean) / y_std, log=log,
                                  out_weight=out_weight, offsets=offsets)
    timings["regression_s"] = time.time() - t0

    if not full:
        brk = getattr(config.sampling, "breaks", ())
        bases = {n: expand_to_grid(bases[n], grid.t[nodes], grid.t, brk) for n in names}
    sur = Surrogate(grid=grid, modes=tuple(modes), names=names,
                    bases={n: jnp.asarray(bases[n]) for n in names}, offsets=tuple(offsets),
                    x_mean=jnp.asarray(x_mean), x_std=jnp.asarray(x_std),
                    y_mean=jnp.asarray(y_mean), y_std=jnp.asarray(y_std),
                    regressor=config.regressor.name, params=params, representation=rep,
                    ref_angle=float(ref_angle if ref_angle is not None else np.nan),
                    provenance=f"{os.path.basename(str(ds.path))}: {len(idx_tr)} training of {N}, "
                               f"{ds.describe()}",
                    config=config.record())

    report = held_out_mismatch(sur, (ds.h(i) for i in idx_te), theta[idx_te], modes, grid, log=log)
    report.update(keep=keep, excluded=excluded, idx_test=idx_te, n_train_kept=len(idx_tr), timings=timings)
    return sur, report
