"""Tests for reference/case1_solver.py.  Run from the repo root:  python -m pytest reference/test_case1_solver.py -q"""
import os

import numpy as np
import pytest

from reference import case1_solver as s

REF = "freely_prop_simple/ref_solution/results/p1.00_T298_phi0.46/data/"


@pytest.mark.skipif(not os.path.exists(REF + "T.npy"), reason="run from the repo root")
def test_truth_reproduces_stored_reference_bit_for_bit():
    _, T, u, sL = s.solve()
    assert np.array_equal(T, np.load(REF + "T.npy"))
    assert np.array_equal(u, np.load(REF + "u.npy"))
    assert sL == float(np.load(REF + "sL.npy"))


@pytest.mark.parametrize("fl, fe", [(0.85, 0.95), (0.85, 1.05), (1.15, 0.95), (1.15, 1.05),
                                    (0.70, 0.90), (0.70, 1.10), (1.30, 0.90), (1.30, 1.10)])
def test_corners_give_a_complete_profile(fl, fe):
    _, T, u, sL = s.solve(s.LAM_TRUE * fl, s.EA_TRUE * fe)
    T_max = 298.0 + s.QF * (0.46 / 4.46) / s.CP
    assert T[0] == 298.0 and np.all(np.diff(T) >= 0)        # no unfilled tail (T = 0) and no drop
    assert T[-1] > 298.0 + 0.99 * (T_max - 298.0)           # the whole flame is inside the domain
    assert np.all(u > 0) and u[0] == sL


@pytest.mark.parametrize("nu", [1.55, 1.65])
def test_other_reaction_order_gives_a_complete_and_different_profile(nu):
    _, T, u, sL = s.solve(nu=nu)
    assert np.all(np.diff(T) >= 0) and T[-1] > 298.0 + 0.99 * s.QF * (0.46 / 4.46) / s.CP
    assert abs(sL - s.solve()[3]) > 1e-3


def test_sL_above_one_half_stops_at_the_float_limit():
    # lambda x 1.30, Ea x 0.90 gives sL = 0.512: doubles there are 1.1e-16 apart, so the original rule
    # (bracket < 1e-16) can never fire; the solver must still stop and fill the profile
    YF0 = 0.46 / 4.46
    T, u, sL, i, stopped = s._shoot(s.LAM_TRUE * 1.30, s.EA_TRUE * 0.90, 298.0, 101325.0, YF0, s.N_GRIDS, s.N_STEPS, s.L)
    assert stopped and sL > 0.5 and T.min() == 298.0
