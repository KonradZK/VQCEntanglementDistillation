"""E5: odporność na szum operacji lokalnych (depolaryzacja CNOT p_g, odwrócenie pomiaru p_m = p_g).

Ustawienie jak w E2 (F0 = 0.85, Werner, T1/T2 = 10); modele trenujemy z szumem.
"""

from common import Timer, n_seeds, parser, save

import torch

from distill import Scenario
from distill.protocols import DEJMPS, DEJMPSWithCutoff, HyperVQC, NoDistill, tune_cutoff
from distill.train import evaluate_pointwise, train_multistart, uniform_ages

AGE_MAX = 0.6


def main():
    args = parser(__doc__).parse_args()
    pg_grid = [0.0, 0.01] if args.quick else [0.0, 0.005, 0.01, 0.02]
    grid = torch.tensor([0.0, 0.1, 0.2, 0.4, 0.6])
    steps = 250 if args.quick else 500
    rows = []
    with Timer():
        for pg in pg_grid:
            sc = Scenario(F0=0.85, T1_over_T2=10, p_gate=pg, p_meas=pg)

            def add(method, m, seed):
                for i, a in enumerate(grid.tolist()):
                    rows.append({"p_gate": pg, "method": method, "seed": seed, "age": a,
                                 **{k: float(v[i]) for k, v in m.items()}})

            add("M0_no_distill", evaluate_pointwise(NoDistill(), sc, grid), -1)
            add("M3_DEJMPS_fresh_target", evaluate_pointwise(DEJMPS(1), sc, grid), -1)
            cut = tune_cutoff(sc, torch.linspace(0, AGE_MAX, 121))
            add("M3c_DEJMPS_cutoff", evaluate_pointwise(DEJMPSWithCutoff(cut), sc, grid), -1)
            for seed in range(n_seeds(args)):
                m5, _ = train_multistart(lambda i, s: HyperVQC(age_scale=AGE_MAX, init=i, seed=s), sc,
                                         uniform_ages(0, AGE_MAX), seed=seed, steps=steps, lr=0.02)
                add("M5_VQC_hypernet", evaluate_pointwise(m5, sc, grid), seed)
            k = {r["method"]: r["K"] for r in rows if r["p_gate"] == pg and r["age"] == 0.0}
            print(f"p_g={pg}: K przy wieku 0 -> " + " ".join(f"{a.split('_')[0]}={b:.4f}" for a, b in k.items()))
    save(rows, "e5_gate_noise")


if __name__ == "__main__":
    main()
