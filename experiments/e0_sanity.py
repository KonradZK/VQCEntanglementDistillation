"""E0: symulator kontra wzory analityczne BBPSSW i DEJMPS. Bramka G1 w harmonogramie."""

from common import Timer, parser, save

import numpy as np
import torch

from distill import Scenario
from distill.metrics import bell_weights, fidelity
from distill.noise import bell_diagonal
from distill.protocols import BBPSSW, DEJMPS


def bbpssw_formula(F):
    q = (1 - F) / 3
    N = F**2 + 2 * F * q + 5 * q**2
    return (F**2 + q**2) / N, N


def dejmps_formula(A, B, C, D):
    """A=Phi+, B=Psi-, C=Psi+, D=Phi-  ->  (A', B', C', D'), N."""
    N = (A + B) ** 2 + (C + D) ** 2
    return ((A * A + B * B) / N, 2 * C * D / N, (C * C + D * D) / N, 2 * A * B / N), N


def main():
    args = parser(__doc__).parse_args()
    rows, max_err = [], 0.0
    with Timer():
        for F in np.linspace(0.55, 0.99, 12):
            sc = Scenario(F0=float(F))
            ro, rn = sc.pair_states(torch.zeros(1))
            fa, pa = bbpssw_formula(F)
            o1 = BBPSSW()(ro, rn, None, sc)
            o2 = DEJMPS(0)(ro, rn, None, sc)
            errs = [abs(fidelity(o1.rho).item() - fa), abs(o1.p.item() - pa),
                    abs(fidelity(o2.rho).item() - fa), abs(o2.p.item() - pa)]
            max_err = max(max_err, *errs)
            rows.append({"test": "werner", "F0": F, "F_formula": fa, "F_BBPSSW": fidelity(o1.rho).item(),
                         "F_DEJMPS": fidelity(o2.rho).item(), "p_formula": pa, "p_sim": o1.p.item()})
        rng = np.random.default_rng(0)
        for i in range(20):  # losowe stany diagonalne w bazie Bella
            w = rng.dirichlet(np.ones(4))
            A, C, B, D = w  # kolejność wag: Phi+, Psi+, Psi-, Phi-
            rho = bell_diagonal({"phi_p": A, "psi_p": C, "psi_m": B, "phi_m": D}).unsqueeze(0)
            (A2, B2, C2, D2), N = dejmps_formula(A, B, C, D)
            o = DEJMPS(0)(rho, rho, None, Scenario())
            bw = bell_weights(o.rho)[0].numpy()  # Phi+, Psi+, Psi-, Phi-
            err = max(abs(bw[0] - A2), abs(bw[1] - C2), abs(bw[2] - B2), abs(bw[3] - D2), abs(o.p.item() - N))
            max_err = max(max_err, err)
            rows.append({"test": "bell_diagonal", "case": i, "max_abs_err": err})
    save(rows, "e0_sanity")
    status = "ZALICZONE" if max_err < 1e-9 else "NIEZALICZONE"
    print(f"E0 {status}: maksymalny błąd {max_err:.2e}")


if __name__ == "__main__":
    main()
