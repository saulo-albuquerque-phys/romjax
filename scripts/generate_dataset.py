"""Generate a training set of aligned, gridded modes into one HDF5 file, resumably.

The file layout (Layout, below) is the one romjax.dataset reads. Every
system is generated once with all its modes, peak-aligned to the (2,2)
peak, rotated so the orbital phase is
zero there, and interpolated onto the uniform grid of romjax.grid.TimeGrid.
Whether a mode is later represented as amplitude/phase or real/imaginary is a
build-time decision, so nothing here has to be regenerated for it.

Model settings default to romjax.sources.BEST_SETTINGS (the most accurate
settings of each model's own code); --settings "" gives the model's defaults.

    python scripts/generate_dataset.py --model SEOBNRv5HM --n 25000 --seed 2026 --q-density edge \
        --workers 8 --out /content/drive/MyDrive/romjax_data/SEOBNRv5HM_25k.h5

Rerunning the same command resumes from the rows already written (`done`);
a file made with different settings is refused rather than topped up.

--rows A:B writes only rows A..B-1 of the n-system draw (a shard; attrs
row_start, row_stop, n_total), so a long run can be split into pieces that
are each complete or absent -- what a Colab runtime that may disconnect
needs. scripts/merge_shards.py joins them into one file identical in layout
to a single run.

Layout: theta (N, 3); modes (n_modes, 2); t_grid (Nt,); h (N, n_modes, Nt)
complex64 r h_lm / M; phi0, phi_start (N,); done (N,) bool; attrs: model,
backend, model_settings, dt_M, t_start_M, t_end_M, cache_version,
phase_reference, seed, q_density (+ knee, weight), chi1_density, generator.
Size: 7 modes x 25650 x 8 B = 1.4 MB per system before compression.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from romjax import sources as S
from romjax.design import draw_theta
from romjax.grid import DEFAULT_GRID

CACHE_VERSION = 3     # 3: phase read at the model's own reference point (see modes_on_grid)
PACKAGE = {"pyseobnr": "pyseobnr", "teobresums": "teobresums", "lalsim": "lalsuite", "gwsurrogate": "gwsurrogate"}


def source_version(model):
    """'package version' of the model's code: shards from different runtimes must not mix versions."""
    from importlib.metadata import PackageNotFoundError, version
    pkg = PACKAGE[S.default_backend(model)]
    try:
        return f"{pkg} {version(pkg)}"
    except PackageNotFoundError:
        return f"{pkg} unknown"


def modes_on_grid(model, theta, modes, settings, grid=DEFAULT_GRID):
    """All modes of one system on `grid.t`, (2,2)-peak at t = 0, orbital phase 0 at the peak.

    Returns (h (n_modes, Nt) complex64, phi0, phi_start). The (2,2) phase at the
    peak is needed mod 4 pi (the co-orbital rotation halves it), so it is read
    as a principal value where the MODEL pins it -- its first sample, a
    near-constant of theta for all four models -- and unwrapped from there to
    the peak, which is unambiguous. `phi_start` is recorded so its spread
    across theta can be checked (~0, else the branch is not fixed).
    """
    q, c1, c2 = (float(v) for v in theta)
    # 20 M of pad at the start absorbs the peak shift; NRHybSur3dq8's domain
    # ends at ~134.9 M, hence only 4 M at the end
    t, h = S.generate(model, q, c1, c2, modes, grid.dt, grid.t_start - 20.0, grid.t_end + 4.0, settings)
    t = np.asarray(t, float)
    a22 = np.abs(h[(2, 2)])
    k = min(max(int(np.argmax(a22)), 1), len(t) - 2)
    y0, y1, y2 = a22[k - 1], a22[k], a22[k + 1]
    denom = y0 - 2 * y1 + y2
    t_peak = t[k] + (0.5 * (y0 - y2) / denom * grid.dt if denom != 0 else 0.0)

    phi22 = np.unwrap(np.angle(h[(2, 2)]))
    phi_start = float(np.angle(h[(2, 2)][0]))
    phi0 = float(CubicSpline(t, phi22)(t_peak) - phi22[0] + phi_start)
    for lm in list(h):
        h[lm] = h[lm] * np.exp(-1j * lm[1] * phi0 / 2.0)
    t = t - t_peak
    # CubicSpline extrapolates silently: refuse a waveform that does not cover the grid
    if t[0] > grid.t[0] or t[-1] < grid.t[-1]:
        raise RuntimeError(f"{model} q={q:.2f} chi=({c1:+.2f},{c2:+.2f}): waveform covers "
                           f"[{t[0]:.0f}, {t[-1]:.0f}] M, grid needs [{grid.t[0]:.0f}, {grid.t[-1]:.0f}] M")
    out = np.empty((len(modes), grid.n), np.complex64)
    for i, lm in enumerate(modes):
        hlm = h[tuple(lm)]
        amp = np.abs(hlm)
        if amp.min() > 1e-3 * amp.max():      # phase well defined: interpolate amplitude and phase
            out[i] = CubicSpline(t, amp)(grid.t) * np.exp(1j * CubicSpline(t, np.unwrap(np.angle(hlm)))(grid.t))
        else:                                 # odd-m near q = 1: real and imaginary parts
            out[i] = CubicSpline(t, hlm.real)(grid.t) + 1j * CubicSpline(t, hlm.imag)(grid.t)
    return out, phi0, phi_start


def _worker(args):
    return modes_on_grid(*args)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(S.DEFAULT_MODES))
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--settings", default="best",
                    help="model settings 'k=v,...'; 'best' = sources.BEST_SETTINGS, '' = model defaults")
    ap.add_argument("--modes", default=None, help='e.g. "22,21,33"; default sources.DEFAULT_MODES')
    ap.add_argument("--q-density", default="edge", choices=["uniform", "edge"])
    ap.add_argument("--q-knee", type=float, default=2.0)
    ap.add_argument("--q-weight", type=float, default=4.0)
    ap.add_argument("--chi1-density", default="uniform", choices=["uniform", "high"])
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--chunk", type=int, default=50, help="systems per flush to disk")
    ap.add_argument("--rows", default=None, help="A:B -- only rows A..B-1 of the draw (a shard)")
    a = ap.parse_args()

    import h5py

    settings = dict(S.BEST_SETTINGS[a.model]) if a.settings == "best" else S.parse_settings(a.settings)
    settings_str = S.format_settings(settings)
    modes = S.DEFAULT_MODES[a.model] if a.modes is None else [(int(s[0]), int(s[1])) for s in a.modes.split(",")]
    dom = S.MODEL_DOMAIN[a.model]
    theta = draw_theta(np.random.default_rng(a.seed), a.n, q_max=dom["q_max"], chi_max=dom["chi_max"],
                       q_density=a.q_density, q_knee=a.q_knee, q_weight=a.q_weight,
                       chi1_density=a.chi1_density)
    lo, hi = (0, a.n) if a.rows is None else (int(v) for v in a.rows.split(":"))
    if not 0 <= lo < hi <= a.n:
        raise SystemExit(f"--rows {a.rows} is not inside 0:{a.n}")
    theta = theta[lo:hi]
    n_rows = hi - lo
    grid = DEFAULT_GRID
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    if out.exists():
        f = h5py.File(out, "a")
        same = (int(f.attrs.get("cache_version", 0)) == CACHE_VERSION and f.attrs["model"] == a.model
                and str(f.attrs.get("model_settings", "")) == settings_str
                and str(f.attrs.get("source_version", "")) == source_version(a.model)
                and f["theta"].shape == theta.shape and np.array_equal(f["theta"][...], theta)
                and [tuple(m) for m in f["modes"][...]] == modes)
        if not same:
            f.close()
            raise SystemExit(f"{out} exists but was made with different settings, seed, n or modes: "
                             f"topping it up would mix two datasets. Use a different --out.")
    else:
        f = h5py.File(out, "w")
        f.attrs.update(model=a.model, backend=S.default_backend(a.model), model_settings=settings_str,
                       source_version=source_version(a.model),
                       dt_M=grid.dt, t_start_M=grid.t_start, t_end_M=grid.t_end,
                       cache_version=CACHE_VERSION, phase_reference=S.PHASE_REFERENCE[a.model],
                       seed=a.seed, q_density=a.q_density, q_knee=a.q_knee, q_weight=a.q_weight,
                       chi1_density=a.chi1_density, generator="romjax scripts/generate_dataset.py",
                       n_total=a.n, row_start=lo, row_stop=hi)
        if a.model == "SEOBNRv5HM":
            f.attrs["pyseobnr"] = settings_str          # pySEOBNR settings, also under this name
        f.create_dataset("theta", data=theta)
        f.create_dataset("modes", data=np.array(modes, np.int32))
        f.create_dataset("t_grid", data=grid.t)
        f.create_dataset("h", shape=(n_rows, len(modes), grid.n), dtype=np.complex64,
                         chunks=(1, len(modes), grid.n), compression="lzf")
        f.create_dataset("phi0", data=np.zeros(n_rows))
        f.create_dataset("phi_start", data=np.zeros(n_rows))
        f.create_dataset("done", data=np.zeros(n_rows, bool))
    done = f["done"][...]
    todo = np.flatnonzero(~done)
    print(f"{out}: rows {lo}:{hi} of {a.n}, {done.sum()}/{n_rows} done, {len(todo)} to go | {a.model} [{settings_str or 'defaults'}], "
          f"modes {modes}, {a.workers} worker(s)", flush=True)

    jobs = [(a.model, theta[i], modes, settings) for i in todo]
    if a.workers > 1:
        import multiprocessing as mp
        # macOS: forking after pySEOBNR / LAL are imported aborts the child
        # (objc_initializeAfterForkError); spawn re-imports once per worker
        pool = mp.get_context("fork" if sys.platform == "linux" else "spawn").Pool(a.workers)
        it = pool.imap(_worker, jobs, chunksize=4)
    else:
        it = map(_worker, jobs)

    t0, n_new, buf = time.time(), 0, {}

    def flush():
        for j, (hj, p0, ps) in buf.items():
            f["h"][j] = hj; f["phi0"][j] = p0; f["phi_start"][j] = ps; f["done"][j] = True
        f.flush()

    for i, res in zip(todo, it):
        buf[int(i)] = res
        if len(buf) >= a.chunk:
            flush(); n_new += len(buf); buf = {}
            el = time.time() - t0
            print(f"  {done.sum() + n_new:6d}/{n_rows}  {el / n_new:.3f} s/system  "
                  f"~{(len(todo) - n_new) * el / n_new / 60:.0f} min left", flush=True)
    flush(); n_new += len(buf)
    if a.workers > 1:
        pool.close(); pool.join()
    f.close()
    print(f"done: {n_new} systems in {(time.time() - t0) / 60:.1f} min -> {out} "
          f"({out.stat().st_size / 1e9:.2f} GB)")


if __name__ == "__main__":
    main()
