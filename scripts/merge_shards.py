"""Join dataset shards (generate_dataset.py --rows A:B) into one file.

Refuses shards that do not belong together (model, settings, seed, design,
modes, n_total) and any gap, overlap or unfinished row, so the result has the
layout of a single run over rows 0..n_total-1 (or over 0..B for the shards
present, with --prefix: a training set can start before the draw is finished).

Usage: python scripts/merge_shards.py --out SEOBNRv5HM_25k.h5 shards/SEOBNRv5HM_*.h5 [--prefix]
"""

from __future__ import annotations

import argparse

import h5py
import numpy as np

SAME = ("model", "backend", "model_settings", "source_version", "seed", "q_density", "q_knee", "q_weight", "chi1_density",
        "dt_M", "t_start_M", "t_end_M", "cache_version", "phase_reference", "n_total")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("shards", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--prefix", action="store_true", help="accept rows 0..B with B < n_total")
    a = ap.parse_args()

    shards = sorted((h5py.File(p, "r") for p in a.shards), key=lambda f: int(f.attrs["row_start"]))
    first = shards[0]
    modes = first["modes"][...]
    stop = 0
    for f in shards:
        for k in SAME:
            if str(f.attrs.get(k)) != str(first.attrs.get(k)):
                raise SystemExit(f"{f.filename}: {k}={f.attrs.get(k)} but {first.filename} has {first.attrs.get(k)}")
        if not np.array_equal(f["modes"][...], modes):
            raise SystemExit(f"{f.filename}: different modes")
        lo, hi = int(f.attrs["row_start"]), int(f.attrs["row_stop"])
        if lo != stop:
            raise SystemExit(f"{f.filename} starts at row {lo}, expected {stop} (gap or overlap)")
        if not f["done"][...].all():
            raise SystemExit(f"{f.filename}: {int((~f['done'][...]).sum())} rows not generated")
        stop = hi
    n_total = int(first.attrs["n_total"])
    if stop != n_total and not a.prefix:
        raise SystemExit(f"shards cover rows 0..{stop} of {n_total}; pass --prefix to merge them anyway")

    nt = first["h"].shape[-1]
    with h5py.File(a.out, "w") as g:
        g.attrs.update({k: v for k, v in first.attrs.items() if k not in ("row_start", "row_stop")})
        g.attrs.update(row_start=0, row_stop=stop)
        g.create_dataset("theta", data=np.concatenate([f["theta"][...] for f in shards]))
        g.create_dataset("modes", data=modes)
        g.create_dataset("t_grid", data=first["t_grid"][...])
        h = g.create_dataset("h", shape=(stop, len(modes), nt), dtype=np.complex64,
                             chunks=(1, len(modes), nt), compression="lzf")
        for name in ("phi0", "phi_start"):
            g.create_dataset(name, data=np.concatenate([f[name][...] for f in shards]))
        g.create_dataset("done", data=np.ones(stop, bool))
        for f in shards:
            lo = int(f.attrs["row_start"])
            for i in range(f["h"].shape[0]):
                h[lo + i] = f["h"][i]
            print(f"  {f.filename}: rows {lo}..{int(f.attrs['row_stop'])}", flush=True)
    print(f"wrote {a.out}: {stop} systems ({'all' if stop == n_total else 'prefix'} of {n_total})")


if __name__ == "__main__":
    main()
