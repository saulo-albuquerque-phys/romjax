"""Cost of the source models themselves: seconds per waveform on one CPU core.

The reference the surrogates' throughput is compared with. Each model is called
exactly as the datasets were generated (generate_dataset.modes_on_grid: all of
the model's modes, its best settings, the surrogate's time window), on random
systems from the training box, one process, one thread. Writes
models/timing/source_rate.json: per model, median / p10 / p90 seconds per
waveform and the implied waveforms per second.

    OMP_NUM_THREADS=1 python scripts/time_sources.py [--n 20]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import time

import numpy as np

from romjax import sources as S

_spec = importlib.util.spec_from_file_location("gen", os.path.join(os.path.dirname(__file__), "generate_dataset.py"))
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)

MODELS = ["SEOBNRv5HM", "IMRPhenomTHM", "TEOBResumS", "NRHybSur3dq8"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--out", default="models/timing/source_rate.json")
    a = ap.parse_args()
    rng = np.random.default_rng(1)
    theta = np.column_stack([rng.uniform(1.0, 8.0, a.n), rng.uniform(-0.8, 0.8, a.n), rng.uniform(-0.8, 0.8, a.n)])
    out = {"threads": os.environ.get("OMP_NUM_THREADS", "unset"), "n": a.n, "models": {}}
    for m in MODELS:
        modes, settings = S.DEFAULT_MODES[m], S.BEST_SETTINGS[m]
        gen.modes_on_grid(m, theta[0], modes, settings)              # warm-up: imports, data files, caches
        ts = []
        for th in theta:
            t0 = time.perf_counter()
            gen.modes_on_grid(m, th, modes, settings)
            ts.append(time.perf_counter() - t0)
        ts = np.array(ts)
        out["models"][m] = dict(median_s=float(np.median(ts)), p10_s=float(np.quantile(ts, 0.1)),
                                p90_s=float(np.quantile(ts, 0.9)), waveforms_per_s=float(1 / np.median(ts)),
                                settings=S.format_settings(settings), version=gen.source_version(m))
        print(f"{m:14s} median {np.median(ts) * 1e3:8.1f} ms  (p10 {np.quantile(ts, .1) * 1e3:.1f}, "
              f"p90 {np.quantile(ts, .9) * 1e3:.1f})  -> {1 / np.median(ts):7.1f} waveforms/s  [{gen.source_version(m)}]",
              flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
