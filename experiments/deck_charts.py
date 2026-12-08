"""Wykresy do prezentacji (kolory i rozmiary pod slajd 1920x1080) -> figures/deck_*.png."""

from common import FIGURES, RESULTS

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

INK, MUTED, GRID = "#14213D", "#4A5568", "#D9D1C1"
C = {
    "M0_no_distill": ("M0 no distillation", "#8A8F98", (0, (2, 2)), 2.5),
    "M1_BBPSSW": ("M1 BBPSSW", "#9C7BB0", "--", 2),
    "M3_DEJMPS_fresh_target": ("M3 DEJMPS", "#2F5DA8", "-", 3),
    "M3c_DEJMPS_cutoff": ("M3c DEJMPS + cutoff", "#2E8B7A", "-", 3),
    "M4_VQC_static": ("M4 VQC without age", "#C9A227", "-", 3),
    "M5_VQC_hypernet": ("M5 VQC + age", "#B4501F", "-", 3),
}
plt.rcParams.update({
    "font.size": 22, "axes.labelsize": 22, "axes.titlesize": 24, "xtick.labelsize": 20, "ytick.labelsize": 20,
    "legend.fontsize": 20, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1, "savefig.transparent": True,
})


def save(fig, name):
    fig.savefig(FIGURES / f"deck_{name}.png", dpi=100)
    print("figures/deck_" + name + ".png")


def line(ax, df, x, method, with_band=True):
    label, color, ls, lw = C[method]
    g = df[df.method == method].groupby(x).K
    m, s = g.mean(), g.std().fillna(0)
    ax.plot(m.index, m.values, linestyle=ls, color=color, lw=lw + (1 if method.startswith("M5") else 0), label=label)
    if with_band and (s > 0).any():
        ax.fill_between(m.index, m - s, m + s, color=color, alpha=0.15, lw=0)


def rq1():
    df = pd.read_csv(RESULTS / "e1_rq1.csv")
    ref = df[df.method == "DEJMPS"].sort_values("F0")
    v = df[df.method == "VQC_random_init"].groupby("F0").F_best.mean()
    fig, ax = plt.subplots(figsize=(10, 6.4))
    ax.plot([0.8, 0.97], [0.8, 0.97], color="#8A8F98", lw=2, ls=(0, (2, 2)), label="no distillation (F = F0)")
    ax.plot(ref.F0, ref.F_best, color="#2F5DA8", lw=4, label="DEJMPS (formula)")
    ax.plot(v.index, v.values, "o", color="#B4501F", ms=14, mfc="none", mew=3, label="VQC from a random start")
    ax.set_xlabel("F0: fidelity of the fresh pair")
    ax.set_ylabel("fidelity after distillation")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    save(fig, "rq1")


def rq2():
    df = pd.read_csv(RESULTS / "e2_rq2.csv")
    panels = [("Werner F0=0.85", "Werner noise (F0 = 0.85)"), ("AD-dominated F0=0.85", "memory: amplitude damping (F0 = 0.85)")]
    fig, axes = plt.subplots(1, 2, figsize=(16.6, 6.2))
    for ax, (s, title) in zip(axes, panels):
        d = df[(df.setting == s) & (df.age <= 0.8)]
        for m in ("M0_no_distill", "M3_DEJMPS_fresh_target", "M4_VQC_static", "M3c_DEJMPS_cutoff", "M5_VQC_hypernet"):
            line(ax, d, "age", m)
        ax.set_title(title, color=INK, loc="left")
        ax.set_xlabel("age of the older pair Δt / T2")
        ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8], ["0", "0.2", "0.4", "0.6", "0.8"])
    axes[0].set_ylabel("K: key bits per pair")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.0), fontsize=19)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    save(fig, "rq2")


def rq3():
    df = pd.read_csv(RESULTS / "e3_rq3.csv")
    fig, ax = plt.subplots(figsize=(10, 6.4))
    for m in ("M0_no_distill", "M3_DEJMPS_fresh_target", "M4_VQC_static", "M3c_DEJMPS_cutoff", "M5_VQC_hypernet"):
        line(ax, df, "p_gen", m)
    ax.set_xscale("log")
    ax.set_xticks([0.01, 0.02, 0.05, 0.1, 0.2, 0.5], ["0,01", "0,02", "0,05", "0,1", "0,2", "0,5"])
    ax.set_xlabel("p_gen: success probability of one attempt")
    ax.set_ylabel("E[K]: key bits per pair")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    save(fig, "rq3")


def rq4():
    files = sorted(RESULTS.glob("e4_rq4_F0_*.csv"))
    fig, axes = plt.subplots(1, len(files), figsize=(16.6, 6.6))
    cmap = LinearSegmentedColormap.from_list("d", ["#8A8F98", "#F6F4EF", "#B4501F"])
    for ax, path in zip(np.atleast_1d(axes), files):
        df = pd.read_csv(path)
        F0 = df.F0.iloc[0]
        mems, ps = sorted(df.T2_over_tau.unique()), sorted(df.p_gen.unique())
        grid = np.zeros((len(mems), len(ps)))
        for i, mem in enumerate(mems):
            for j, p in enumerate(ps):
                k = df[(df.T2_over_tau == mem) & (df.p_gen == p)].set_index("method").K
                best = max(k["M3_DEJMPS_fresh_target"], k["M3c_DEJMPS_cutoff"], k["M5_VQC_hypernet"])
                ratio = best / k["M0_no_distill"]
                grid[i, j] = np.log2(ratio)
                txt = f"distill\n×{ratio:.1f}" if ratio > 1 else f"don't wait\n×{1 / ratio:.1f}"
                ax.text(j, i, txt, ha="center", va="center", fontsize=17, color=INK)
        ax.imshow(grid, cmap=cmap, vmin=-2, vmax=2, origin="lower", aspect="auto")
        ax.set_xticks(range(len(ps)), [str(p) for p in ps])
        ax.set_yticks(range(len(mems)), [str(m) for m in mems])
        ax.grid(False)
        ax.set_xlabel("p_gen")
        ax.set_title(f"F0 = {F0:.2f}", color=INK)
    np.atleast_1d(axes)[0].set_ylabel("memory: T2 / τ (slots)")
    fig.tight_layout()
    save(fig, "rq4")


def rq3_log():
    """RQ3 z dziennika E3 (gdy pełny CSV nie powstał): wiersze 'p_gen=... M0=... M3=...'."""
    import re

    rows = []
    for line_ in open(RESULTS / "e3_rq3_partial_log.txt", encoding="utf-8"):
        if line_.startswith("p_gen="):
            vals = dict(re.findall(r"(\w+)=([\d.]+)", line_))
            rows.append({k: float(v) for k, v in vals.items()})
    df = pd.DataFrame(rows)
    names = {"M0": "M0_no_distill", "M3": "M3_DEJMPS_fresh_target", "M4": "M4_VQC_static",
             "M3c": "M3c_DEJMPS_cutoff", "M5": "M5_VQC_hypernet"}
    fig, ax = plt.subplots(figsize=(10, 6.4))
    for short, m in names.items():
        label, color, ls, lw = C[m]
        ax.plot(df.p_gen, df[short], linestyle=ls, color=color, lw=lw + (1 if short == "M5" else 0),
                marker="o", ms=8, label=label)
    ax.set_xscale("log")
    ax.set_xticks(list(df.p_gen), [str(p) for p in df.p_gen])
    ax.set_xlabel("p_gen: success probability of one attempt")
    ax.set_ylabel("E[K]: key bits per pair")
    ax.legend(frameon=False, loc="upper left", fontsize=18)
    fig.tight_layout()
    save(fig, "rq3")


if __name__ == "__main__":
    wanted = sys.argv[1:] or ["rq1", "rq2", "rq3", "rq4"]
    for name in wanted:
        try:
            globals()[name]()
        except FileNotFoundError as e:
            print(f"-- {name}: missing {e.filename}")

