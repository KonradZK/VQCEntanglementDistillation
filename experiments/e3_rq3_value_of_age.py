"""E3 / RQ3: ile daje informacja o wieku pary w zależności od p_gen?

Wiek starszej pary ~ Geom(p_gen) * tau. Dla każdego p_gen trenujemy M4 (bez wieku)
i M5 (hipersieć) na tym rozkładzie i liczymy DOKŁADNĄ wartość oczekiwaną K
(suma po rozkładzie wieku). Porównujemy też z M3 i M3c (próg dobrany na tym rozkładzie).
"""

from common import Timer, n_seeds, parser, save

import torch

from distill import Scenario
from distill.protocols import DEJMPS, DEJMPSWithCutoff, HyperVQC, NoDistill, StaticVQC, tune_cutoff
from distill.train import evaluate, geometric_ages, train_multistart


def main():
    args = parser(__doc__).parse_args()
    p_grid = [0.01, 0.05, 0.2, 0.5] if args.quick else [0.01, 0.02, 0.05, 0.1, 0.2, 0.5]
    steps = 200 if args.quick else 400
    rows = []
    with Timer():
        for p_gen in p_grid:
            sc = Scenario(F0=0.85, T1_over_T2=10, tau=0.01, p_gen=p_gen)
            ages, w = sc.age_distribution()
            scale = float((ages * w).sum()) * 2 or 1.0
            base = {"p_gen": p_gen, "mean_age": float((ages * w).sum())}
            rows.append({**base, "method": "M0_no_distill", "seed": -1, **evaluate(NoDistill(), sc, ages, w)})
            rows.append({**base, "method": "M3_DEJMPS_fresh_target", "seed": -1, **evaluate(DEJMPS(1), sc, ages, w)})
            cut = tune_cutoff(sc, ages, w)
            rows.append({**base, "method": "M3c_DEJMPS_cutoff", "seed": -1, "cutoff": cut,
                         **evaluate(DEJMPSWithCutoff(cut), sc, ages, w)})
            for seed in range(n_seeds(args)):
                m4, _ = train_multistart(lambda i, s: StaticVQC(init=i, seed=s), sc, geometric_ages(sc),
                                         seed=seed, steps=steps, lr=0.03)
                rows.append({**base, "method": "M4_VQC_static", "seed": seed, **evaluate(m4, sc, ages, w)})
                m5, _ = train_multistart(lambda i, s: HyperVQC(age_scale=scale, init=i, seed=s), sc,
                                         geometric_ages(sc), seed=seed, steps=steps, lr=0.02)
                rows.append({**base, "method": "M5_VQC_hypernet", "seed": seed, **evaluate(m5, sc, ages, w)})
            ks = {r["method"]: r["K"] for r in rows if r["p_gen"] == p_gen}
            print(f"p_gen={p_gen:<5} " + "  ".join(f"{k.split('_')[0]}={v:.4f}" for k, v in ks.items()))
    save(rows, "e3_rq3")


if __name__ == "__main__":
    main()
