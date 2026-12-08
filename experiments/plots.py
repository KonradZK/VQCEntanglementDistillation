"""Wykresy na slajdy z plików results/*.csv -> figures/*.png (jeden wykres na pytanie badawcze)."""

from common import FIGURES, RESULTS

import glob

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

STYLE = {
    "M0_no_distill": ("M0 bez destylacji", "#888888", ":"),
    "M1_BBPSSW": ("M1 BBPSSW", "#b07aa1", "--"),
    "M2_DEJMPS": ("M2 DEJMPS", "#9c755f", "--"),
    "M3_DEJMPS_fresh_target": ("M3 DEJMPS", "#4e79a7", "-"),
    "M3c_DEJMPS_cutoff": ("M3c DEJMPS + próg", "#59a14f", "-."),
    "M4_VQC_static": ("M4 VQC bez wieku", "#f28e2b", "-"),
    "M5_VQC_hypernet": ("M5 VQC + hipersieć", "#e15759", "-"),
}
plt.rcParams.update({"figure.dpi": 150, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def band(ax, df, x, y, method):
    label, color, ls = STYLE[method]
    g = df[df.method == method].groupby(x)[y]
    m, s = g.mean(), g.std().fillna(0)
    ax.plot(m.index, m.values, ls, color=color, label=label, lw=2 if method.startswith("M5") else 1.4)
    if (s > 0).any():
        ax.fill_between(m.index, m - s, m + s, color=color, alpha=0.15, lw=0)


def fig_e1():
    df = pd.read_csv(RESULTS / "e1_rq1.csv")
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    for ax, col, title in ((axes[0], "F_best", "Wierność po destylacji (do najbliższego stanu Bella)"), (axes[1], "p_succ", "Prawdopodobieństwo sukcesu")):
        ref = df[df.method == "DEJMPS"]
        ax.plot(ref.F0, ref[col], "-", color="#4e79a7", label="DEJMPS (wzór)")
        v = df[df.method == "VQC_random_init"].groupby("F0")[col]
        ax.errorbar(v.mean().index, v.mean().values, yerr=v.std().values, fmt="o", color="#e15759", ms=4,
                    label="VQC z losowego startu")
        ax.set_xlabel("F0 (wierność świeżej pary)")
        ax.set_title(title)
    axes[0].plot([0.8, 0.97], [0.8, 0.97], color="#cccccc", lw=0.8, zorder=0)
    axes[0].legend(frameon=False)
    fig.suptitle("RQ1: trening z losowych kątów odtwarza DEJMPS", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES / "e1_rq1.png")


def fig_e2():
    df = pd.read_csv(RESULTS / "e2_rq2.csv")
    settings = list(dict.fromkeys(df.setting))
    fig, axes = plt.subplots(1, len(settings), figsize=(4 * len(settings), 3.4), sharey=False, squeeze=False)
    for ax, s in zip(axes[0], settings):
        d = df[df.setting == s]
        for m in STYLE:
            if m in set(d.method) and m not in ("M2_DEJMPS",):
                band(ax, d, "age", "K", m)
        ax.set_title(s)
        ax.set_xlabel("wiek starszej pary Δt / T2")
    axes[0][0].set_ylabel("K: bity klucza na parę")
    axes[0][0].legend(frameon=False, fontsize=8)
    fig.suptitle("RQ2: klucz w funkcji wieku starszej pary", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES / "e2_rq2.png")


def fig_e3():
    df = pd.read_csv(RESULTS / "e3_rq3.csv")
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for m in STYLE:
        if m in set(df.method):
            band(ax, df, "p_gen", "K", m)
    ax.set_xscale("log")
    ax.set_xlabel("p_gen (szansa sukcesu jednej próby generacji)")
    ax.set_ylabel("E[K]: bity klucza na parę")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("RQ3: wartość informacji o wieku pary", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES / "e3_rq3.png")


def fig_e4():
    for path in glob.glob(str(RESULTS / "e4_rq4_F0_*.csv")):
        df = pd.read_csv(path)
        F0 = df.F0.iloc[0]
        mems, ps = sorted(df.T2_over_tau.unique()), sorted(df.p_gen.unique())
        names = ["M0_no_distill", "M3_DEJMPS_fresh_target", "M3c_DEJMPS_cutoff", "M5_VQC_hypernet"]
        grid = np.zeros((len(mems), len(ps)))
        text = [["" for _ in ps] for _ in mems]
        for i, mem in enumerate(mems):
            for j, p in enumerate(ps):
                d = df[(df.T2_over_tau == mem) & (df.p_gen == p)].set_index("method").K
                k0 = d["M0_no_distill"]
                kd = max(d[n] for n in names[1:])
                grid[i, j] = kd - k0
                best = d.idxmax()
                text[i][j] = f"{STYLE[best][0].split()[0]}\n{d.max():.3f}"
        fig, ax = plt.subplots(figsize=(5.5, 4))
        lim = np.abs(grid).max() or 1
        im = ax.imshow(grid, cmap="RdBu", vmin=-lim, vmax=lim, origin="lower", aspect="auto")
        for i in range(len(mems)):
            for j in range(len(ps)):
                ax.text(j, i, text[i][j], ha="center", va="center", fontsize=8)
        ax.set_xticks(range(len(ps)), [str(p) for p in ps])
        ax.set_yticks(range(len(mems)), [str(m) for m in mems])
        ax.set_xlabel("p_gen")
        ax.set_ylabel("T2 / τ (jakość pamięci w slotach)")
        fig.colorbar(im, label="K(najlepsza destylacja) − K(M0)")
        ax.set_title(f"RQ4: kiedy destylacja się opłaca (F0={F0})", fontweight="bold")
        fig.tight_layout()
        fig.savefig(FIGURES / f"e4_rq4_F0_{F0:.2f}.png")


def fig_e5():
    df = pd.read_csv(RESULTS / "e5_gate_noise.csv")
    pgs = sorted(df.p_gate.unique())
    fig, axes = plt.subplots(1, len(pgs), figsize=(3.2 * len(pgs), 3.2), sharey=True, squeeze=False)
    for ax, pg in zip(axes[0], pgs):
        d = df[df.p_gate == pg]
        for m in STYLE:
            if m in set(d.method):
                band(ax, d, "age", "K", m)
        ax.set_title(f"p_g = p_m = {pg}")
        ax.set_xlabel("Δt / T2")
    axes[0][0].set_ylabel("K")
    axes[0][0].legend(frameon=False, fontsize=7)
    fig.suptitle("E5: odporność na szum bramek i pomiaru", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES / "e5_gate_noise.png")


def main():
    for f in (fig_e1, fig_e2, fig_e3, fig_e4, fig_e5):
        try:
            f()
            print(f"OK  {f.__name__}")
        except FileNotFoundError as e:
            print(f"--  {f.__name__}: brak danych ({e.filename})")


if __name__ == "__main__":
    main()
