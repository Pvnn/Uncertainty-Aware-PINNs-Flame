"""Case 1 forward solver as a function of (lambda, Ea), for the classical reference (Module G5).

A line-for-line port of the shooting/bisection loop in
freely_prop_simple/ref_solution/ref_free_simple.py: same constants, grid, inlet
conditions, bisection bounds and stopping rule, so with the true parameters it
reproduces the stored reference profile. The flame speed sL is not an input: it is
the eigenvalue the bisection finds, so the forward model is (lambda, Ea) -> (sL, T(x), u(x)).

The inner loop is compiled with numba when available (same arithmetic, about 100x
faster); otherwise it runs in plain Python like the original script.

Stopping rule: as in the original (a full sweep, or bracket < 1e-16), plus one addition: stop when the
bracket cannot be halved any more (its midpoint equals an end). The original rule alone can never be met
when sL >= 0.5, because doubles there are 1.1e-16 apart; the loop then ran all 500 steps and left the
profile beyond the last sweep unfilled (T = 0). For sL < 0.5 the original rule always fires first, so
results there are unchanged bit for bit. If the loop still runs out of steps, solve() raises.
"""
import math

import numpy as np

try:
    from numba import njit
except ImportError:  # plain Python fallback
    def njit(*a, **k):
        return (lambda f: f) if not (a and callable(a[0])) else a[0]

# constants of ref_free_simple.py / case_free_simple.py
W = 28.97e-3       # kg/mol
CP = 1000.0        # J/(kg K)
QF = 5.0e7         # J/kg
R = 8.3145         # J/(mol K)
A = 1.4e8
NU = 1.6
RG = R / W
LAM_TRUE = 2.6e-2  # W/(m K)
EA_TRUE = 1.214172e5  # J/mol
L = 0.0015
N_GRIDS = 10000
N_STEPS = 500
GRADT_IN = 1e5


@njit(cache=True)
def _shoot(lam, Ea, T0, p0, YF0, n_grids, n_steps, L, nu=NU, pre=A):
    dx = L / (n_grids - 1)
    T = np.zeros(n_grids); gradT = np.zeros(n_grids); u = np.zeros(n_grids)
    rho = np.zeros(n_grids); YF = np.zeros(n_grids); omega = np.zeros(n_grids)
    T[0] = T0
    gradT[0] = GRADT_IN
    YF[0] = YF0
    rho[0] = p0 / (RG * T[0])
    omega[0] = pre * math.exp(-Ea / (R * T[0])) * (YF[0] * rho[0]) ** nu
    T_max = T[0] + QF * YF[0] / CP
    u0_l, u0_r = 0.0, 1.0
    i = 0
    stopped = False
    for k in range(n_steps):
        u[0] = (u0_l + u0_r) / 2
        c1 = dx * rho[0] * CP / lam * u[0]
        c2 = dx * QF / lam
        c3 = u[0] + RG * T[0] / u[0]
        is_converge = True
        for i in range(1, n_grids):
            gradT[i] = gradT[i - 1] + c1 * gradT[i - 1] - c2 * omega[i - 1]
            T[i] = T[i - 1] + dx * gradT[i]
            if gradT[i] < 0:        # flashback: u0 too small
                u0_l = u[0]
                is_converge = False
                break
            elif T[i] > T_max:      # blow-out: u0 too large
                u0_r = u[0]
                is_converge = False
                break
            else:
                u[i] = 0.5 * (c3 - math.sqrt(c3 ** 2 - 4 * RG * T[i]))
                rho[i] = rho[0] * u[0] / u[i]
                YF[i] = YF[0] + CP * (T[0] - T[i]) / QF
                omega[i] = pre * math.exp(-Ea / (R * T[i])) * (YF[i] * rho[i]) ** nu
        mid = (u0_l + u0_r) / 2
        if is_converge or u0_r - u0_l < 1e-16 or mid == u0_l or mid == u0_r:
            stopped = True
            if i < n_grids - 1:
                for j in range(i, n_grids):
                    T[j] = T[i - 1]
                    u[j] = u[i - 1]
            break
    return T, u, u[0], i, stopped


def solve(lam=LAM_TRUE, Ea=EA_TRUE, T_in=298.0, phi=0.46, p_atm=1.0, n_grids=N_GRIDS, L=L, nu=NU):
    """Return x, T, u (arrays on the reference grid) and sL for given lambda (W/(m K)) and Ea (J/mol).

    ``nu`` (reaction order) differs from the default only for the model-error test: data with another order than the
    one the PINN and the least-squares fit assume."""
    YF0 = phi / (phi + (2 * 32 / 16))
    T, u, sL, _, stopped = _shoot(float(lam), float(Ea), float(T_in), 101325.0 * p_atm, YF0, n_grids, N_STEPS, L, float(nu))
    if not stopped:
        raise RuntimeError(f"case1_solver: bisection did not stop in {N_STEPS} steps (lambda={lam}, Ea={Ea})")
    return np.linspace(0, L, n_grids), T, u, float(sL)


def predict(theta, idx, fields=("T", "u")):
    """Model values at the sensor indices for theta = (lambda, Ea). Returns (stacked values, sL)."""
    _, T, u, sL = solve(theta[0], theta[1])
    prof = {"T": T, "u": u}
    return np.concatenate([prof[f][idx] for f in fields]), sL
