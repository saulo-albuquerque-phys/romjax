"""Mismatch map of a surrogate against its source model on a fixed grid.

The grid is the previous paper's: 48 x 48 in (q, chi1) times chi2 in
{-0.6, 0, +0.6} (6912 systems), q in [1.02, 7.98], chi1 in [-0.78, 0.78], so
maps of different models and builds are directly comparable. Each system is
generated at the model's best settings (sources.BEST_SETTINGS), streamed
through validate.held_out_mismatch (nothing is held in memory but the current
waveform), and flagged by the TEOBResumS attachment filter where the build
used it. Resumable: chunks are appended to the output file.

    python scripts/mismatch_map.py SEOBNRv5HM models/SEOBNRv5HM/model_0_default_ladder_24k/surrogate.npz \
        --out data/maps/SEOBNRv5HM_champion.npz --workers 4
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import time

import jax
jax.config.update("jax_enable_x64", True)     # as in the build: a 24k-centre TPS in float32 floors at ~1e-6
import numpy as np

from romjax import sources as S
from romjax.grid import DEFAULT_GRID
from romjax.quality import FILTERS
from romjax.surrogate import Surrogate
from romjax.validate import held_out_mismatch

NQ, NCHI, CHI2 = 48, 48, (-0.6, 0.0, 0.6)

_spec = importlib.util.spec_from_file_location("gen", os.path.join(os.path.dirname(__file__), "generate_dataset.py"))
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)


def grid_theta():
    q = np.linspace(1.02, 7.98, NQ)
    c1 = np.linspace(-0.78, 0.78, NCHI)
    return np.array([(qi, ci, c2) for c2 in CHI2 for ci in c1 for qi in q])


def _one(args):
    model, th, modes = args
    h, _, _ = gen.modes_on_grid(model, th, modes, S.BEST_SETTINGS[model])
    return h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("surrogate")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--filter", default=None, help="quality filter to flag with (TEOBResumS: attachment)")
    a = ap.parse_args()

    sur = Surrogate.load(a.surrogate)
    modes = [tuple(int(v) for v in m) for m in sur.modes]
    theta = grid_theta()
    n = len(theta)
    if os.path.exists(a.out):
        d = dict(np.load(a.out))
        assert np.array_equal(d["theta"], theta) and str(d["surrogate"]) == a.surrogate, "different map in --out"
    else:
        d = dict(theta=theta, surrogate=a.surrogate, model=a.model, mm=np.full(n, np.nan), mm22=np.full(n, np.nan),
                 flagged=np.zeros(n, bool), done=np.zeros(n, bool))
    todo = np.flatnonzero(~d["done"])
    print(f"{a.model}: {sur.describe()}\n{n - len(todo)}/{n} done, {len(todo)} to go", flush=True)
    check = FILTERS[a.filter] if a.filter else None

    import multiprocessing as mp
    pool = mp.get_context("fork" if sys.platform == "linux" else "spawn").Pool(a.workers)
    t0 = time.time()
    for s in range(0, len(todo), a.chunk):
        idx = todo[s:s + a.chunk]
        hs = pool.map(_one, [(a.model, theta[i], modes) for i in idx], chunksize=4)
        rep = held_out_mismatch(sur, hs, theta[idx], modes, DEFAULT_GRID, log=None)
        d["mm"][idx] = rep["per_system"]["h+ all modes"]
        d["mm22"][idx] = rep["per_system"]["h+ (2,2) only"]
        if check:
            d["flagged"][idx] = [check(h, modes, DEFAULT_GRID)[0] for h in hs]
        d["done"][idx] = True
        np.savez(a.out + ".part.npz", **d)
        os.replace(a.out + ".part.npz", a.out)
        k = s + len(idx)
        el = time.time() - t0
        print(f"  {n - len(todo) + k}/{n}  median so far {np.nanmedian(d['mm']):.2e}  "
              f"~{(len(todo) - k) * el / k / 60:.0f} min left", flush=True)
    pool.close()
    ok = d["done"] & ~d["flagged"]
    print(f"done: h+ median {np.median(d['mm'][ok]):.2e}, 90% {np.quantile(d['mm'][ok], 0.9):.2e}, "
          f"max {d['mm'][ok].max():.2e}; {int(d['flagged'].sum())} flagged")


if __name__ == "__main__":
    main()
