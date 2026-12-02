"""A timing-only copy of a surrogate: every array kept, the bases and the regression
weights set to zero, saved compressed (KB instead of ~250 MB, so it can live in git).

The evaluation cost does not depend on the values (dense products, FFTs, interpolation,
exponentials), so it times exactly like the original; its waveforms are zero, so
never use it for anything but timing.

Usage: python scripts/make_timing_surrogate.py SURROGATE.npz OUT.npz
"""
import sys

import numpy as np

src, out = sys.argv[1], sys.argv[2]
d = np.load(src, allow_pickle=False)
arrays = {k: (np.zeros_like(d[k]) if k.startswith("basis_") or k == "reg_weights" else d[k]) for k in d.files}
arrays["provenance"] = np.array("TIMING ONLY (bases and weights zeroed) | " + str(d["provenance"]))
np.savez_compressed(out, **arrays)
