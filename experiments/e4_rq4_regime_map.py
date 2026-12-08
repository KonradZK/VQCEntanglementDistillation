"""E4 / RQ4: mapa reżimów - kiedy destylacja się opłaca, a kiedy lepiej nie czekać?

Oś 1: jakość pamięci T2/tau (ile slotów generacji mieści się w T2).
Oś 2: p_gen.
Dla każdej komórki: dokładne E[K] dla M0 (nie czekaj), M3 (zawsze DEJMPS),
M3c (DEJMPS z progiem) i M5 (hipersieć). Bity klucza na wygenerowaną parę są
równoważne bitom na slot (obie strategie generują pary w tym samym tempie p_gen).
"""

from common import Timer, parser, save

from distill import Scenario
from distill.protocols import DEJMPS, DEJMPSWithCutoff, HyperVQC, NoDistill, tune_cutoff
from distill.train import evaluate, geometric_ages, train_multistart


def main():
    p = parser(__doc__)
    p.add_argument("--F0", type=float, default=0.85)
    args = p.parse_args()
    mem_grid = [10, 100, 1000] if args.quick else [10, 30, 100, 300, 1000]
    p_grid = [0.01, 0.1, 0.3] if args.quick else [0.01, 0.03, 0.1, 0.3]
    steps = 150 if args.quick else 300
    rows = []
    with Timer():
        for mem in mem_grid:
            for p_gen in p_grid:
                sc = Scenario(F0=args.F0, T1_over_T2=10, tau=1.0 / mem, p_gen=p_gen)
                ages, w = sc.age_distribution()
                scale = float((ages * w).sum()) * 2 or 1.0
                cut = tune_cutoff(sc, ages, w)
                res = {
                    "M0_no_distill": evaluate(NoDistill(), sc, ages, w)["K"],
                    "M3_DEJMPS_fresh_target": evaluate(DEJMPS(1), sc, ages, w)["K"],
                    "M3c_DEJMPS_cutoff": evaluate(DEJMPSWithCutoff(cut), sc, ages, w)["K"],
                }
                m5, _ = train_multistart(lambda i, s: HyperVQC(age_scale=scale, init=i, seed=s), sc,
                                         geometric_ages(sc), inits=("dejmps", "zcheck"), steps=steps, lr=0.02)
                res["M5_VQC_hypernet"] = evaluate(m5, sc, ages, w)["K"]
                best = max(res, key=res.get)
                for k, v in res.items():
                    rows.append({"F0": args.F0, "T2_over_tau": mem, "p_gen": p_gen, "method": k, "K": v,
                                 "winner": best, "cutoff": cut})
                print(f"T2/tau={mem:<5} p_gen={p_gen:<5} zwycięzca: {best:24s} "
                      + " ".join(f"{k.split('_')[0]}={v:.4f}" for k, v in res.items()))
    save(rows, f"e4_rq4_F0_{args.F0:.2f}")


if __name__ == "__main__":
    main()
