"""Odpowiedzi na RQ1-RQ4 of plików results/*.csv -> results/summary.md (zdania z liczbami na slajdy)."""

from common import RESULTS

import glob

import pandas as pd


def rq1(lines):
    df = pd.read_csv(RESULTS / "e1_rq1.csv")
    ref = df[df.method == "DEJMPS"].set_index("F0")
    v = df[df.method == "VQC_random_init"].groupby("F0")
    dK = (v.K.mean() - ref.K).abs().max()
    dF = (v.F_best.mean() - ref.F_best).abs().max()
    dp = (v.p_succ.mean() - ref.p_succ).abs().max()
    lines += ["## RQ1: does training from random angles recover DEJMPS?", "",
              f"Yes. In {len(ref)} points F0 ∈ [{ref.index.min():.2f}, {ref.index.max():.2f}] the maximum difference "
              f"from DEJMPS is: K {dK:.1e}, F (to the closest Bell state) {dF:.1e}, p_succ {dp:.1e}.", ""]


def rq2(lines):
    df = pd.read_csv(RESULTS / "e2_rq2.csv")
    lines += ["## RQ2: does the learned circuit beat DEJMPS under memory noise?", "",
              "Mean K over age Δt/T2 ∈ [0, 1.5] (M4, M5: mean over seeds):", "",
              "| Regime | M0 | M3 DEJMPS | M3c DEJMPS + cutoff | M4 VQC | M5 VQC + age | M5 − M3c (max pointwise) |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    for s, d in df.groupby("setting", sort=False):
        k = d.groupby("method").K.mean()
        m5 = d[d.method == "M5_VQC_hypernet"].groupby("age").K.mean()
        m3c = d[d.method == "M3c_DEJMPS_cutoff"].groupby("age").K.mean()
        lines.append(f"| {s} | {k['M0_no_distill']:.4f} | {k['M3_DEJMPS_fresh_target']:.4f} | "
                     f"{k['M3c_DEJMPS_cutoff']:.4f} | {k['M4_VQC_static']:.4f} | {k['M5_VQC_hypernet']:.4f} | "
                     f"{(m5 - m3c).max():+.4f} |")
    lines.append("")


def rq3(lines):
    df = pd.read_csv(RESULTS / "e3_rq3.csv")
    k = df.groupby(["p_gen", "method"]).K.mean().unstack()
    lines += ["## RQ3: how much is the age worth?", "",
              "| p_gen | M0 | M3 | M3c | M4 (no age) | M5 (with age) | gain M5 / M4 |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for p, r in k.iterrows():
        gain = r["M5_VQC_hypernet"] / r["M4_VQC_static"] - 1 if r["M4_VQC_static"] > 0 else float("nan")
        lines.append(f"| {p} | {r['M0_no_distill']:.4f} | {r['M3_DEJMPS_fresh_target']:.4f} | {r['M3c_DEJMPS_cutoff']:.4f} | "
                     f"{r['M4_VQC_static']:.4f} | {r['M5_VQC_hypernet']:.4f} | {gain:+.0%} |")
    lines.append("")


def rq4(lines):
    for path in sorted(glob.glob(str(RESULTS / "e4_rq4_F0_*.csv"))):
        df = pd.read_csv(path)
        F0 = df.F0.iloc[0]
        cells = df.groupby(["T2_over_tau", "p_gen"])
        n = cells.ngroups
        win_m0 = sum(1 for _, d in cells if d.set_index("method").K.idxmax() == "M0_no_distill")
        lines += [f"## RQ4 (F0 = {F0}): when does distillation pay off?", "",
                  f"No distillation (M0) wins in {win_m0} of {n} cells of the T2/τ × p_gen grid.", "",
                  "| T2/τ \\ p_gen | " + " | ".join(str(p) for p in sorted(df.p_gen.unique())) + " |",
                  "| --- |" + " --- |" * df.p_gen.nunique()]
        for mem, d in df.groupby("T2_over_tau"):
            row = []
            for p, dd in d.groupby("p_gen"):
                s = dd.set_index("method").K
                row.append(f"{s.idxmax().split('_')[0]} {s.max():.3f}")
            lines.append(f"| {mem} | " + " | ".join(row) + " |")
        lines.append("")


def main():
    lines = ["# Summary of results", ""]
    for f in (rq1, rq2, rq3, rq4):
        try:
            f(lines)
        except FileNotFoundError as e:
            lines += [f"_{f.__name__}: no data ({e.filename})_", ""]
    out = RESULTS / "summary.md"
    out.write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
