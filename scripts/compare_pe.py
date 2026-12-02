"""Compare a romjax PE run with a bilby run on the same data.

Per parameter: medians and 90% intervals, the Jensen-Shannon divergence (bits) and its
sampling floor (JS between random halves of each posterior; a parameter is flagged
when its JS exceeds 3x the floor + 1e-3);
ln Z of both; wall time and cost per likelihood. Writes a JSON summary and a ten-
parameter corner overlay (pooled ranges, smoothed contours).

    python scripts/compare_pe.py ours.npz bilby_posterior.npz --label injection --out data/pe/
"""

from __future__ import annotations

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import corner
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.distance import jensenshannon

LABELS = {"mtot": r"$M$ [$M_\odot$]", "q": r"$q$", "chi1": r"$\chi_1$", "chi2": r"$\chi_2$",
          "d_l": r"$d_L$ [Mpc]", "cos_iota": r"$\cos\iota$", "psi": r"$\psi$", "ra": r"$\alpha$",
          "sin_dec": r"$\sin\delta$", "t_c": r"$t_c$ [s]"}
OURS, THEIRS = "#2a78d6", "#eb6834"


def big_fonts(fig, tick=17, label=26):
    """Corner figures are ~2 in per panel and printed at the text width: scale the text with them."""
    for ax in fig.axes:
        ax.tick_params(labelsize=tick)
        ax.xaxis.label.set_size(label)
        ax.yaxis.label.set_size(label)


def js_1d(a, b, bins=60):
    lo, hi = min(a.min(), b.min()), max(a.max(), b.max())
    pa, _ = np.histogram(a, bins=bins, range=(lo, hi), density=True)
    pb, _ = np.histogram(b, bins=bins, range=(lo, hi), density=True)
    return float(jensenshannon(pa + 1e-12, pb + 1e-12, base=2) ** 2)


def same_data(o, b, truth):
    """Refuse to compare runs on different data: the event file named by both, or the injected truth."""
    ours = os.path.basename(json.loads(str(o["settings"]))["data"]).lower()
    if "source" in b.files:
        theirs = os.path.basename(str(b["source"])).lower()
        if ours != theirs:
            raise SystemExit(f"different data: romjax ran on {ours}, bilby on {theirs}")
    if "truth" in b.files:
        bt = json.loads(str(b["truth"])) if str(b["truth"]) not in ("", "None") else {}
        for k in set(bt) & set(truth) & {"mtot", "q", "chi1", "chi2", "d_l"}:
            if not np.isclose(float(bt[k]), float(truth[k]), rtol=1e-6):
                raise SystemExit(f"different injections: {k} = {truth[k]} (romjax) vs {bt[k]} (bilby)")
        if bool(bt) != bool(truth):
            raise SystemExit("one run is an injection and the other is not: different data")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ours")
    ap.add_argument("bilby")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", default="data/pe")
    ap.add_argument("--figures", default="figures")
    a = ap.parse_args()
    o, b = np.load(a.ours, allow_pickle=True), np.load(a.bilby, allow_pickle=True)
    # compared on bilby's parameters: ours may carry phi_c as well (sampled), and bilby's phase
    # follows another convention, so it is not compared
    ours_names = [str(x) for x in o["names"]]
    names = [str(x) for x in b["names"]]
    assert set(names) <= set(ours_names), (ours_names, names)
    A = o["samples"][:, [ours_names.index(n) for n in names]]
    B = b["samples"]
    truth = json.loads(str(o["truth"]))
    same_data(o, b, truth)
    if "dec" in truth:
        truth["sin_dec"] = float(np.sin(truth.pop("dec")))
    rng = np.random.default_rng(1)
    rows, flagged = [], []
    print(f"  {'param':9s} {'truth':>9s} | {'romjax median':>13s} {'90%':>19s} | {'bilby median':>12s} {'90%':>19s} | {'JS':>7s} {'floor':>7s}")
    for i, nm in enumerate(names):
        x, y = A[:, i], B[:, i]
        qa, qb = np.quantile(x, [0.05, 0.5, 0.95]), np.quantile(y, [0.05, 0.5, 0.95])
        js = js_1d(x, y)
        hx, hy = rng.permutation(x), rng.permutation(y)
        floor = 0.5 * (js_1d(hx[: len(x) // 2], hx[len(x) // 2:]) + js_1d(hy[: len(y) // 2], hy[len(y) // 2:]))
        if js >= 3 * floor + 1e-3:
            flagged.append(nm)
        rows.append(dict(param=nm, truth=truth.get(nm), ours=qa.tolist(), bilby=qb.tolist(), js=js, floor=floor))
        print(f"  {nm:9s} {truth.get(nm, np.nan):9.4f} | {qa[1]:13.4f} [{qa[0]:8.4f},{qa[2]:8.4f}] | "
              f"{qb[1]:12.4f} [{qb[0]:8.4f},{qb[2]:8.4f}] | {js:7.4f} {floor:7.4f}{'  <-- differs' if nm in flagged else ''}")
    s = dict(label=a.label, log_z_ours=float(o["log_z"]), log_z_bilby=float(b["log_z"]),
             log_z_err_bilby=float(b["log_z_err"]), wall_ours_s=float(o["wall_s"]),
             wall_bilby_s=float(b["sampling_time_s"]), n_calls_min_ours=int(o["n_calls_min"]) if "n_calls_min" in o.files else -1,
             n_like_bilby=int(b["n_likelihood"]), us_per_like_ours=float(o["us_per_like"]),
             ess_ours=float(o["ess"]), flagged=flagged, params=rows, ours_file=a.ours, bilby_file=a.bilby)
    print(f"\nln Z: romjax {s['log_z_ours']:.2f}, bilby {s['log_z_bilby']:.2f} +- {s['log_z_err_bilby']:.2f} "
          f"(diff {s['log_z_ours'] - s['log_z_bilby']:+.2f})")
    print(f"wall: romjax {s['wall_ours_s'] / 60:.1f} min, bilby {s['wall_bilby_s'] / 3600:.1f} h | "
          f"likelihood calls >= {s['n_calls_min_ours']:.1e} vs {s['n_like_bilby']:.2e} | flagged: {flagged or 'none'}")
    os.makedirs(a.out, exist_ok=True)
    json.dump(s, open(os.path.join(a.out, f"compare_{a.label}.json"), "w"), indent=1)

    # ten-parameter overlay: pooled ranges (corner takes them from the first call) and smoothing
    rngs = [(min(np.quantile(A[:, i], 0.001), np.quantile(B[:, i], 0.001)),
             max(np.quantile(A[:, i], 0.999), np.quantile(B[:, i], 0.999))) for i in range(len(names))]
    def kw(color):
        # a FRESH hist_kwargs per call: corner writes the colour into the dict it is given, so a
        # shared one draws the second set's 1-D histograms in the first set's colour
        return dict(color=color, range=rngs, bins=40, smooth=1.0, smooth1d=1.0, plot_datapoints=False,
                    plot_density=False, levels=(0.5, 0.9), hist_kwargs=dict(lw=1.6, color=color),
                    labels=[LABELS[n] for n in names], label_kwargs=dict(fontsize=26), max_n_ticks=3,
                    labelpad=0.12)
    fig = corner.corner(B, weights=np.full(len(B), 1.0 / len(B)), **kw(THEIRS))
    corner.corner(A, fig=fig, weights=np.full(len(A), 1.0 / len(A)), truths=[truth.get(n) for n in names],
                  truth_color="#6b6b6b", **kw(OURS))
    fig.legend(handles=[plt.Line2D([], [], color=OURS, label=f"romjax (ln Z {s['log_z_ours']:.2f})"),
                        plt.Line2D([], [], color=THEIRS, label=f"bilby (ln Z {s['log_z_bilby']:.2f})")],
               loc="upper right", frameon=False, fontsize=34, handlelength=1.6)
    for h in fig.legends[-1].get_lines():
        h.set_linewidth(4)
    big_fonts(fig)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(a.figures, f"fig_pe_{a.label}.{ext}"), bbox_inches="tight", dpi=150)
    print("wrote", os.path.join(a.out, f"compare_{a.label}.json"), "and", os.path.join(a.figures, f"fig_pe_{a.label}.pdf"))


if __name__ == "__main__":
    main()
