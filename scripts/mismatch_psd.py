"""Held-out mismatch against a detector noise curve, as a function of total mass and inclination.

The paper's mismatch (validate.held_out_mismatch) uses a flat noise spectrum over M f in [0.0081, 0.2], which
makes it independent of the total mass. Here the same systems, aligned the same way, are compared with the
inner product weighted by 1/S_n(f) of a detector, at physical frequencies f = (M f) / (M T_sun), between
f_low and f_high. Per system and per (M, inclination) it records:

  mismatch                 h_+ with all modes, maximised over one overall phase (as the paper's number)
  rho_star                 sqrt(D / (2 mismatch)), D = 1: the SNR above which the surrogate's error could
                           in principle be distinguished from the source model (Lindblom et al. 2008;
                           D = 1 is the conservative choice)
  covered                  whether the waveform (after its start taper) reaches down to f_low for the (2,2)
                           mode at this mass; if not, the band [f_low, f_start] is missing from BOTH truth and
                           surrogate, and the mismatch is over a truncated signal

and, once per system, x22_start: M f of the (2,2) at the end of the start taper, from the truth's phase.
The lowest total mass whose (2,2) starts below f_low is x22_start / (f_low T_sun); the (l, m) mode starts at
m/2 times that frequency.

    PYTHONPATH=src python scripts/mismatch_psd.py \
        --dataset data/datasets/SEOBNRv5HM_25k.h5 \
        --surrogate models/SEOBNRv5HM/model_0_default_ladder_24k/surrogate.npz \
        --psd data/pe/seobnrv5hm_injection.npz --detector H1 --rows 24500 25000 \
        --out data/maps/mismatch_psd_SEOBNRv5HM.json
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from romjax.dataset import Dataset
from romjax.representation import align_truth, peak_phase
from romjax.surrogate import Surrogate
from romjax.validate import plus_polarisation

T_SUN = 4.925490947641267e-06   # G M_sun / c^3 in s


def weighted_mismatch(a, b, w):
    ab = np.sum(np.conj(a) * b * w)
    return 1.0 - abs(ab) / np.sqrt(np.sum(np.abs(a) ** 2 * w) * np.sum(np.abs(b) ** 2 * w))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--surrogate", required=True)
    ap.add_argument("--psd", required=True, help="an event file of data/pe/ (keys names, freqs, psd)")
    ap.add_argument("--detector", default="H1")
    ap.add_argument("--rows", type=int, nargs=2, default=(24500, 25000), help="half B of the test set")
    ap.add_argument("--masses", type=float, nargs="+", default=[20, 40, 60, 80, 100, 150, 200, 300])
    ap.add_argument("--inclinations", type=float, nargs="+", default=[0.0, np.pi / 3, np.pi / 2])
    ap.add_argument("--f-low", type=float, default=20.0)
    ap.add_argument("--f-high", type=float, default=1000.0)
    ap.add_argument("--x-max", type=float, default=0.2, help="upper M f, as the flat-noise product")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    ds = Dataset(a.dataset)
    sur = Surrogate.load(a.surrogate)
    grid, modes = ds.grid, ds.modes
    ev = np.load(a.psd, allow_pickle=True)
    k = [str(n) for n in ev["names"]].index(a.detector)
    fpsd, spsd = np.asarray(ev["freqs"], float), np.asarray(ev["psd"][k], float)
    ok = np.isfinite(spsd) & (spsd > 0)
    fpsd, spsd = fpsd[ok], spsd[ok]
    x = grid.x
    weights = {}
    for M in a.masses:
        f = x / (M * T_SUN)
        band = (f >= a.f_low) & (f <= a.f_high) & (x <= a.x_max)
        w = np.zeros_like(x)
        w[band] = 1.0 / np.exp(np.interp(np.log(f[band]), np.log(fpsd), np.log(spsd)))
        weights[M] = w
    W = grid.taper
    t_end_taper = grid.t_start + grid.taper_len
    i_start = int(np.searchsorted(grid.t, t_end_taper))
    rows = range(*a.rows)
    out = dict(settings=dict(vars(a), surrogate_describe=sur.describe(), dataset=ds.describe(), T_sun=T_SUN),
               systems=[])
    t0 = time.time()
    for n, i in enumerate(rows):
        q, c1, c2 = (float(v) for v in ds.theta[i])
        h = np.asarray(ds.h(i)).astype(complex)
        pred = {lm: np.asarray(v) for lm, v in sur.modes_td(q, c1, c2).items()}
        phi0 = 0.0 if not np.isfinite(sur.ref_angle) else peak_phase(h, modes, grid, sur.ref_angle)
        ht = align_truth(h, modes, phi0) * W[None, :]
        true = {lm: ht[j] for j, lm in enumerate(modes)}
        ph = np.unwrap(np.angle(h[modes.index((2, 2))]))
        j0, j1 = i_start, i_start + 50
        x22 = abs(ph[j1] - ph[j0]) / (grid.t[j1] - grid.t[j0]) / (2 * np.pi)
        rec = dict(row=i, q=q, chi1=c1, chi2=c2, x22_start=float(x22), mm={})
        for iota in a.inclinations:
            A = grid.ft_pos(plus_polarisation(true, modes, iota))
            B = grid.ft_pos(plus_polarisation(pred, modes, iota))
            for M in a.masses:
                mm = float(weighted_mismatch(A, B, weights[M]))
                rec["mm"][f"{M:g}|{iota:.4f}"] = dict(
                    mismatch=mm, rho_star=float(np.sqrt(1.0 / (2 * mm))) if mm > 0 else float("inf"),
                    covered=bool(x22 <= a.f_low * M * T_SUN))
        out["systems"].append(rec)
        if n % 50 == 0:
            print(f"{n}/{len(rows)} rows, {time.time() - t0:.0f} s", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"))

    # summary
    xs = np.array([s["x22_start"] for s in out["systems"]])
    print(f"\n(2,2) start, M f after the taper: median {np.median(xs):.4f}, max {xs.max():.4f}")
    for lab, m in (("(2,2)", 2), ("(3,3)", 3), ("(5,5)", 5)):
        print(f"  lowest M with {lab} starting below f_low = {a.f_low:g} Hz: "
              f"median system {np.median(xs) * m / 2 / (a.f_low * T_SUN):.0f} Msun, "
              f"every system {xs.max() * m / 2 / (a.f_low * T_SUN):.0f} Msun")
    print(f"\n{'M':>6s} {'iota':>6s} {'covered':>8s} {'median':>10s} {'90%':>10s} {'max':>10s} "
          f"{'rho* median':>11s} {'rho* 10%':>9s} {'rho* min':>9s}")
    for iota in a.inclinations:
        for M in a.masses:
            r = [s["mm"][f"{M:g}|{iota:.4f}"] for s in out["systems"]]
            mm = np.array([v["mismatch"] for v in r]); rho = np.array([v["rho_star"] for v in r])
            cov = np.mean([v["covered"] for v in r])
            print(f"{M:6g} {iota:6.3f} {cov:8.2f} {np.median(mm):10.2e} {np.quantile(mm, 0.9):10.2e} {mm.max():10.2e} "
                  f"{np.median(rho):11.0f} {np.quantile(rho, 0.1):9.0f} {rho.min():9.0f}")


if __name__ == "__main__":
    main()
