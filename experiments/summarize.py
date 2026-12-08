"""Odpowiedzi na RQ1-RQ5 z plików results/*.csv -> results/summary.md (zdania z liczbami na slajdy)."""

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
    lines += ["## RQ1: czy trening z losowych kątów odtwarza DEJMPS?", "",
              f"Tak. W {len(ref)} punktach F0 ∈ [{ref.index.min():.2f}; {ref.index.max():.2f}] maksymalna różnica "
              f"względem DEJMPS wynosi: K {dK:.1e}, F (do najbliższego stanu Bella) {dF:.1e}, p_succ {dp:.1e}.", ""]


def rq2(lines):
    df = pd.read_csv(RESULTS / "e2_rq2.csv")
    lines += ["## RQ2: czy przy szumie pamięci wyuczony obwód bije DEJMPS?", "",
              "Średnie K po wieku Δt/T2 ∈ [0; 1,5] (M4, M5: średnia z seedów):", "",
              "| Reżim | M0 | M3 DEJMPS | M3c DEJMPS + próg | M4 VQC | M5 VQC + wiek | M5 − M3c (maks. punktowo) |",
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
    lines += ["## RQ3: ile daje informacja o wieku?", "",
              "| p_gen | M0 | M3 | M3c | M4 (bez wieku) | M5 (z wiekiem) | zysk M5 / M4 |", "| --- | --- | --- | --- | --- | --- | --- |"]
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
        lines += [f"## RQ4 (F0 = {F0}): kiedy destylacja się opłaca?", "",
                  f"Brak destylacji (M0) wygrywa w {win_m0} z {n} komórek siatki T2/τ × p_gen.", "",
                  "| T2/τ \\ p_gen | " + " | ".join(str(p) for p in sorted(df.p_gen.unique())) + " |",
                  "| --- |" + " --- |" * df.p_gen.nunique()]
        for mem, d in df.groupby("T2_over_tau"):
            row = []
            for p, dd in d.groupby("p_gen"):
                s = dd.set_index("method").K
                row.append(f"{s.idxmax().split('_')[0]} {s.max():.3f}")
            lines.append(f"| {mem} | " + " | ".join(row) + " |")
        lines.append("")


def rq5(lines):
    for path in sorted(glob.glob(str(RESULTS / "e6_*.csv"))):
        df = pd.read_csv(path)
        s = df[df["summary"].notna()].set_index("summary")
        lines += [f"## RQ5 ({path.split('/')[-1]}): symulacja dokładna vs wykonanie obwodów", "",
                  "| | p_succ | Q_Z | Q_X | K |", "| --- | --- | --- | --- | --- |"]
        for name, r in s.iterrows():
            lines.append(f"| {name} | {r.p_succ:.4f} | {r.QZ:.4f} | {r.QX:.4f} | {r.K:.4f} |")
        lines.append("")


def e5(lines):
    df = pd.read_csv(RESULTS / "e5_gate_noise.csv")
    k = df.groupby(["p_gate", "method"]).K.mean().unstack()
    lines += ["## E5: odporność na szum bramek (średnie K po wieku 0-0,6 T2)", "",
              "| p_g = p_m | " + " | ".join(c.split("_")[0] for c in k.columns) + " |", "| --- |" + " --- |" * len(k.columns)]
    for pg, r in k.iterrows():
        lines.append(f"| {pg} | " + " | ".join(f"{v:.4f}" for v in r.values) + " |")
    lines.append("")


def main():
    lines = ["# Podsumowanie wyników", ""]
    for f in (rq1, rq2, rq3, rq4, e5, rq5):
        try:
            f(lines)
        except FileNotFoundError as e:
            lines += [f"_{f.__name__}: brak danych ({e.filename})_", ""]
    out = RESULTS / "summary.md"
    out.write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
