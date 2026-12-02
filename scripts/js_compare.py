"""Jensen-Shannon divergence (bits) between 1-D marginals of posterior npz files (keys samples, names).

    python scripts/js_compare.py REF=ref.npz NAME=other.npz ...   (first is the reference; floor = its two halves)
"""
import sys
import numpy as np


def load(p):
    d = np.load(p, allow_pickle=True)
    return [str(x) for x in d["names"]], d["samples"]


def js(a, b, bins=60):
    lo, hi = np.percentile(np.r_[a, b], [0.1, 99.9]); e = np.linspace(lo, hi, bins + 1)
    p, _ = np.histogram(a, e); q, _ = np.histogram(b, e)
    p = p / p.sum() + 1e-12; q = q / q.sum() + 1e-12; m = 0.5 * (p + q)
    return 0.5 * np.sum(p * np.log2(p / m)) + 0.5 * np.sum(q * np.log2(q / m))


runs = {k: load(v) for k, v in (a.split("=", 1) for a in sys.argv[1:])}
keys = ["mtot", "q", "chi1", "chi2", "d_l", "cos_iota", "psi", "ra", "sin_dec", "t_c"]
ref = list(runs)[0]
rng = np.random.default_rng(0)
print(f"{'param':9s}" + "".join(f"{k:>18s}" for k in runs) + "".join(f"  JS({ref},{k})" for k in list(runs)[1:]) + "   floor")
for k in keys:
    cols = {}
    for r, (n, X) in runs.items():
        name = k if k in n else ("dec" if k == "sin_dec" and "dec" in n else None)
        v = None if name is None else X[:, n.index(name)].astype(float)
        if v is not None and k == "sin_dec" and name == "dec":
            v = np.sin(v)
        cols[r] = v
    line = f"{k:9s}" + "".join(f"{np.median(v):10.4g} ±{np.std(v):6.2g}" if v is not None else f"{'-':>18s}" for v in cols.values())
    a = cols[ref]
    line += "".join(f"{js(a, cols[r]):14.4f}" if cols[r] is not None else f"{'-':>14s}" for r in list(runs)[1:])
    h = rng.permutation(a)
    print(line + f"{js(h[:len(h) // 2], h[len(h) // 2:]):9.4f}")
