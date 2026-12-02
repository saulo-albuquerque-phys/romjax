"""Write the paper's LaTeX tables from the committed report.json files.

Every number in tables/*.tex comes from models/<MODEL>/<build>/report.json;
rerun after any rebuild:  python scripts/paper_tables.py

Ladder tables use the champion protocol of notebooks/colab_ladder_builds.ipynb:
the test set (rows 24000+) is split in halves A (first) and B (second); builds
are ranked on A and reported on B.
"""

from __future__ import annotations

import json
import os

import numpy as np

ROOT = "models"
OUT = "tables"
# regressor comparisons (ladder, 6k table): NRHybSur3dq8 is the control case, reported on its own
LADDER_MODELS = ["SEOBNRv5HM", "IMRPhenomTHM", "TEOBResumS"]
ALL_MODELS = ["SEOBNRv5HM", "IMRPhenomTHM", "TEOBResumS", "NRHybSur3dq8"]
REG = {"model_0_default": "TPS", "model_5_gpr": "GPR", "model_9_mlp_tuned": "MLP"}


def load(model, build):
    with open(os.path.join(ROOT, model, build, "report.json")) as f:
        return json.load(f)


def n_coeffs(r):
    if "n_coefficients" in r:
        return int(r["n_coefficients"])
    return int(sum(r["basis_sizes_new"].values()))


def e(x):
    """1.23e-05 -> $1.2\\times10^{-5}$"""
    m, p = f"{x:.1e}".split("e")
    return f"${m}\\times10^{{{int(p)}}}$"


def half_b(r, key="h+ all modes"):
    per = np.asarray(r["per_system"][key])
    a, b = per[:len(per) // 2], per[len(per) // 2:]
    return np.median(a), np.median(b), np.quantile(b, 0.9), b.max()


def ladder():
    lines = [r"\begin{tabular}{llrrcccc}", r"\toprule",
             r"model & regressor & $N$ & $N_\mathrm{coef}$ & median & 90\% & max & $(2,2)$ median \\", r"\midrule"]
    for model in LADDER_MODELS:
        for build, name in REG.items():
            if not os.path.exists(os.path.join(ROOT, model, f"{build}_ladder_6k")):
                continue                          # NRHybSur3dq8 has no network ladder
            for n in ["6k", "12k", "24k"]:
                r = load(model, f"{build}_ladder_{n}")
                _, med, p90, mx = half_b(r)
                _, med22, _, _ = half_b(r, "h+ (2,2) only")
                lines.append(f"{model if (name == 'TPS' and n == '6k') else ''} & {name if n == '6k' else ''} & "
                             f"{r['n_train']} & {n_coeffs(r)} & {e(med)} & {e(p90)} & {e(mx)} & {e(med22)} \\\\")
        lines.append(r"\midrule" if model != LADDER_MODELS[-1] else r"\bottomrule")
    lines.append(r"\end{tabular}")
    return "\n".join(lines)


def champions():
    rows = [r"\begin{tabular}{@{}lrrccc@{}}", r"\toprule",
            r"model & $N$ & $N_\mathrm{coef}$ & median & 90\% & max \\", r"\midrule"]
    for model in LADDER_MODELS:          # NRHybSur3dq8, the control case, is reported in its own subsection
        # every champion is the default pipeline (TPS) at 24k; the half-A rule picks GPR for
        # SEOBNRv5HM by <1% in the median, a tie, so the default is kept everywhere
        b, n = "model_0_default", "24k"
        r = load(model, f"{b}_ladder_{n}")
        _, med, p90, mx = half_b(r)
        rows.append(f"{model} & {r['n_train'] / 1e3:.3g}k & {n_coeffs(r)} & {e(med)} & {e(p90)} & {e(mx)} \\\\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(rows)


def regressors_6k():
    """The original protocol: each model's own ~6k (SEOB 11.7k) set, last 300 kept systems held out."""
    builds = [("model_0_default", "TPS"), ("model_5_gpr", "GPR"), ("model_6_mlp", "MLP (default)"),
              ("model_9_mlp_tuned", "MLP (tuned)")]
    rows = [r"\begin{tabular}{l" + "c" * len(builds) + "}", r"\toprule",
            "model & " + " & ".join(n for _, n in builds) + r" \\", r"\midrule"]
    for model in LADDER_MODELS:
        cells = []
        for b, _ in builds:
            h = load(model, b)["held_out"]["h+ all modes"]
            cells.append(f"{e(h['median'])} / {e(h['max'])}")
        rows.append(f"{model} & " + " & ".join(cells) + r" \\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(rows)


def design_seob():
    builds = [("model_0_default", "default: co, greedy, TPS"), ("model_1_downsampling", "+ downsampling"),
              ("model_2_amp_pha_pn_res", "amp/pha + PN residual"),
              ("model_3_downsampling_amp_pha_pn_res", "both of the above"),
              ("model_4_pca", "PCA greedy tolerance"), ("model_8_pca_matched", "PCA at the greedy size"),
              ("model_5_gpr", "GPR"), ("model_6_mlp", "MLP (default)"), ("model_7_mlgw_like", "MLGW-like"),
              ("model_9_mlp_tuned", "MLP (tuned)"), ("model_10_mlp_targets_22only", "MLP ($A_{22}$, $\\Phi_{22}$ tuned)"), ("model_10_mlp_targets", "MLP (targets retuned)")]
    rows = [r"\begin{tabular}{lrccc}", r"\toprule", r"variant & $N_\mathrm{coef}$ & median & 90\% & max \\", r"\midrule"]
    for b, name in builds:
        try:
            r = load("SEOBNRv5HM", b)
        except FileNotFoundError:
            continue
        h = r["held_out"]["h+ all modes"]
        rows.append(f"{name} & {n_coeffs(r)} & {e(h['median'])} & {e(h['p90'])} & {e(h['max'])} \\\\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(rows)


def timing():
    """Champion (TPS 24k) cost on the GPU against the source model on one CPU core; the network for contrast."""
    t = json.load(open(os.path.join(ROOT, "timing", "timing_A100.json")))["results"]
    src = json.load(open(os.path.join(ROOT, "timing", "source_rate.json")))["models"]
    rows = [r"\begin{tabular}{lrrrrrrr}", r"\toprule",
            r" & \multicolumn{4}{c}{spline, 24\,000 centres ($\mu$s per system)} & \multicolumn{2}{c}{network ($\mu$s)} & source \\",
            r"\cmidrule(lr){2-5}\cmidrule(lr){6-7}",
            r"model & modes, 1 & modes, 64 & modes, 1024 & gradient, 1024 & modes, 1 & modes, 1024 & (ms, 1 core) \\", r"\midrule"]
    for model in ALL_MODELS:
        c = t[f"{model}:model_0_default_ladder_24k"]["us_per_system"]
        m = t.get(f"{model}:model_9_mlp_tuned_ladder_24k", {}).get("us_per_system")
        net = f"{m['1']['modes']:.0f} & {m['1024']['modes']:.1f}" if m else "-- & --"
        rows.append(f"{model} & {c['1']['modes']:.0f} & {c['64']['modes']:.1f} & {c['1024']['modes']:.1f} & "
                    f"{c['1024']['grad']:.1f} & {net} & {1e3 * src[model]['model_call_median_s']:.0f} \\\\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(rows)


def mlp_targets():
    """Appendix: per-target retuned networks against the spline and the shared network (each model's
    original held-out set: the last 300 kept systems of its ~6k file)."""
    builds = [("model_0_default", "spline (TPS)"), ("model_9_mlp_tuned", "shared network"),
              ("model_10_mlp_targets_22only", "retuned $A_{22}$, $\\Phi_{22}$"),
              ("model_10_mlp_targets", "all retuned")]
    rows = [r"\begin{tabular}{llccc}", r"\toprule",
            r"model & regressor & median & 90\% & max \\", r"\midrule"]
    models = ["SEOBNRv5HM", "IMRPhenomTHM", "TEOBResumS"]
    short = {"SEOBNRv5HM": "Sv5HM", "IMRPhenomTHM": "IMRTHM", "TEOBResumS": "TEOBRS"}
    for model in models:
        first = True
        for b, name in builds:
            try:
                r = load(model, b)
            except FileNotFoundError:
                continue
            h = r["held_out"]["h+ all modes"]
            rows.append(f"{short[model] if first else ''} & {name} & {e(h['median'])} & {e(h['p90'])} & {e(h['max'])} \\\\")
            first = False
        rows.append(r"\midrule" if model != models[-1] else r"\bottomrule")
    rows.append(r"\end{tabular}")
    return "\n".join(rows)


PE_LABELS = {"mtot": r"$M$ [$M_\odot$]", "q": r"$q$", "chi1": r"$\chi_1$", "chi2": r"$\chi_2$",
             "d_l": r"$d_L$ [Mpc]", "cos_iota": r"$\cos\iota$", "psi": r"$\psi$", "ra": r"$\alpha$",
             "sin_dec": r"$\sin\delta$", "t_c": r"$t_c - t_\mathrm{ref}$ [ms]"}


def pe_table(label, root="data/pe"):
    """Posterior medians and 90% intervals, romjax against bilby, with the JS divergence and its
    split-half floor (data/pe/compare_<label>.json, written by scripts/compare_pe.py)."""
    c = json.load(open(f"{root}/compare_{label}.json"))
    has_truth = any(r["truth"] is not None for r in c["params"])
    rows = [r"\begin{tabular}{l" + ("r" if has_truth else "") + "ccrr}", r"\toprule",
            "parameter & " + ("truth & " if has_truth else "") +
            r"romjax & bilby & JS [$10^{-3}$ bit] & floor \\", r"\midrule"]

    def fmt(q, nm):
        if nm == "t_c":                                   # ms from the segment reference
            q = [1e3 * (v - 6.0) for v in q]
        d = 1 if nm in ("mtot",) else 0 if nm == "d_l" else 2 if nm in ("q", "t_c") else 2
        return f"${q[1]:.{d}f}^{{+{q[2] - q[1]:.{d}f}}}_{{-{q[1] - q[0]:.{d}f}}}$"

    for r in c["params"]:
        nm = r["param"]
        t = r["truth"]
        if nm == "t_c" and t is not None:
            t = 1e3 * (t - 6.0)
        cells = [PE_LABELS[nm]] + ([f"{t:.2f}" if t is not None else "--"] if has_truth else [])
        cells += [fmt(r["ours"], nm), fmt(r["bilby"], nm), f"{1e3 * r['js']:.1f}", f"{1e3 * r['floor']:.1f}"]
        rows.append(" & ".join(cells) + r" \\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(rows)


def pe_ladder(root="data/pe", first="gw150914"):
    """GW150914: our posterior against bilby's as the inner slice chain grows (<root>/compare_*.json;
    `first`: the label of the 40-step run)."""
    runs = [(first, "40", "5"), ("gw150914_inner160_del100_seed5", "160", "5"),
            ("gw150914_inner160_del100_seed6", "160", "6"), ("gw150914_inner160_del100_seed7", "160", "7"),
            ("gw150914_inner320_del100_seed5", "320", "5")]
    show = ["d_l", "cos_iota", "ra", "sin_dec", "t_c"]
    rows = [r"\begin{tabular}{rr" + "c" * (len(show) + 1) + "r}", r"\toprule",
            r"inner steps & seed & $\ln\mathcal Z$ & " + " & ".join(PE_LABELS[k].split(" [")[0] for k in show)
            + r" & wall [min] \\", r"\midrule"]
    for lab, inner, seed in runs:
        c = json.load(open(f"{root}/compare_{lab}.json"))
        j = {r["param"]: r["js"] for r in c["params"]}
        rows.append(f"{inner} & {seed} & {c['log_z_ours']:.2f} & " + " & ".join(f"{1e3 * j[k]:.0f}" for k in show)
                    + f" & {c['wall_ours_s'] / 60:.0f} \\\\")
    c = json.load(open(f"{root}/compare_{first}.json"))
    rows += [r"\midrule", f"\\multicolumn{{2}}{{l}}{{\\code{{bilby}}}} & ${c['log_z_bilby']:.2f}\\pm{c['log_z_err_bilby']:.2f}$ & "
             + " & ".join(["--"] * len(show)) + f" & {c['wall_bilby_s'] / 60:.0f} \\\\", r"\bottomrule", r"\end{tabular}"]
    return "\n".join(rows)


def main():
    """The paper's tables. The injection table uses the run with t_c converted to bilby's convention
    (results/tc/, scripts/tc_convention.py); the two GW150914 tables come from paper3_gw150914_tables.py."""
    os.makedirs(OUT, exist_ok=True)
    for name, fn in [("ladder", ladder), ("champions", champions), ("regressors_6k", regressors_6k),
                     ("design_seob", design_seob), ("timing", timing), ("mlp_targets", mlp_targets),
                     ("pe_injection", lambda: pe_table("tc_seobnrv5hm_injection_seed6_tcsum", root="results/tc"))]:
        with open(os.path.join(OUT, f"{name}.tex"), "w") as f:
            f.write("% generated by scripts/paper_tables.py -- do not edit\n" + fn() + "\n")
        print("wrote", os.path.join(OUT, f"{name}.tex"))


if __name__ == "__main__":
    main()
