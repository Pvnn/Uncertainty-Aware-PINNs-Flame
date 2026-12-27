"""Expected 90 % half-widths of the Case 1 least-squares fit from the Jacobian at the true parameters (no fitting).

Two questions about the least-squares reference at 5 % Gaussian noise:
  1. What if the pre-exponential factor A is unknown too? Everywhere else it is fixed at its true value.
  2. What if the fuel mass fraction is that of a methane-air mixture? Case 1 itself has no nitrogen (0.103, burnt gas 5450 K);
     with air it is 0.026 (1600 K). The domain is then 20 mm long because the flame is slower and thicker.
With (lambda, Ea) free on Case 1 the result agrees with the mean of the actual fits (reference/lsq_case1_summary.csv).
With A free the Jacobian is nearly singular, so the Ea width depends on the finite-difference step; the range is what matters.

    python -m reference.case1_design
"""
import numpy as np

from data_generation import build_library as BL
from reference import case1_solver as S

FUEL = {"case 1": (0.46 / (0.46 + 4), 0.0015), "air": (0.46 / (0.46 + 4 * (1 + 3.76 * 28 / 32)), 0.02)}


def half_widths(fuel, n_obs, free, step, level=0.05):
    """Half-widths in % of (sL, then the free parameters); free indexes (lambda, Ea, A)."""
    YF0, L = FUEL[fuel]

    def model(z):
        T, u, sL, _, stopped = S._shoot(S.LAM_TRUE * np.exp(z[0]), S.EA_TRUE * np.exp(z[1]), 298.0, 101325.0, YF0,
                                        S.N_GRIDS, S.N_STEPS, L, S.NU, S.A * np.exp(z[2]))
        assert stopped
        return T, u, sL

    T, u, _ = model(np.zeros(3))
    d, _ = BL.make_dataset({"x": np.linspace(0, L, S.N_GRIDS), "T": T, "u": u}, "gaussian", level, n_obs, seed=1, m_seed=1000 + n_obs)
    idx, sigma = d["idx"], np.concatenate([d["sigma_T"], d["sigma_u"]])
    J, ds = [], []
    for k in free:
        e = np.zeros(3)
        e[k] = step
        p, m = model(e), model(-e)
        J.append((np.concatenate([p[0][idx], p[1][idx]]) - np.concatenate([m[0][idx], m[1][idx]])) / (2 * step) / sigma)
        ds.append(np.log(p[2] / m[2]) / (2 * step))
    J, ds = np.array(J).T, np.array(ds)
    cov = np.linalg.inv(J.T @ J)
    return 164.5 * np.sqrt(np.concatenate([[ds @ cov @ ds], np.diag(cov)]))


if __name__ == "__main__":
    for fuel, free in (("case 1", (0, 1)), ("case 1", (0, 1, 2)), ("air", (0, 1))):
        for step in (5e-3, 1e-2, 2e-2, 3e-2, 4e-2):
            w = half_widths(fuel, 25, free, step)
            print(f"{fuel:7s} step {step:.3f}  " + "  ".join(f"{n} {v:6.2f} %" for n, v in zip(["sL"] + [("lambda", "Ea", "A")[k] for k in free], w)), flush=True)
