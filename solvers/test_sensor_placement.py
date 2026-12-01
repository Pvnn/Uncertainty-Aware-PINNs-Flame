"""Sensor placement driver: selection rules, fixed noise per grid point, and the trajectory loop with a fake evaluator (CPU, seconds)."""
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from solvers import sensor_placement as SP  # noqa: E402
from data_generation import build_library as BL  # noqa: E402


def fake_preds(k=5, bump=0.5, seed=0):
    """Ensemble of K fields on the 5001 grid whose members disagree most around ``bump`` (fraction of the domain)."""
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 1, SP.N_PRED)
    base = 300 + 2000 * (np.tanh((x - 0.4) * 30) + 1)
    wiggle = np.exp(-((x - bump) / 0.03) ** 2)
    T = np.stack([base + 80 * wiggle * rng.standard_normal() for _ in range(k)])
    u = np.stack([1 + 0.01 * rng.standard_normal(SP.N_PRED) for _ in range(k)])
    return {"T": T, "u": u}


class Selection(unittest.TestCase):
    n = 10000

    def test_initial_sensors_even_with_ends(self):
        idx = SP.initial_sensors(self.n, 10)
        self.assertEqual(len(idx), 10)
        self.assertEqual((idx[0], idx[-1]), (0, self.n - 1))
        self.assertLess(np.ptp(np.diff(idx)), 3)

    def test_uniform_fills_the_largest_gap(self):
        idx = [0, 100, 5000, 9999]
        new = SP.choose("uniform", idx, self.n, None, 25, np.random.default_rng(0))
        self.assertEqual(new, (5000 + 9999) // 2)  # gaps are 100, 4900, 4999

    def test_random_respects_the_separation(self):
        idx = SP.initial_sensors(self.n, 10)
        rng = np.random.default_rng(1)
        for _ in range(200):
            new = SP.choose("random", idx, self.n, None, 25, rng)
            self.assertTrue(np.all(np.abs(np.array(idx) - new) >= 25))

    def test_variance_picks_where_members_disagree(self):
        p = fake_preds(bump=0.7)
        idx = SP.initial_sensors(self.n, 10)
        new = SP.choose("variance", idx, self.n, p, 25, np.random.default_rng(0), (2000.0, 1.0))
        self.assertLess(abs(new / (self.n - 1) - 0.7), 0.05)

    def test_gradient_picks_the_flame_front(self):
        p = fake_preds(bump=0.9)
        idx = [0, 9999]
        new = SP.choose("gradient", idx, self.n, p, 25, np.random.default_rng(0))
        self.assertLess(abs(new / (self.n - 1) - 0.4), 0.03)

    def test_bad_strategy(self):
        with self.assertRaises(ValueError):
            SP.choose("nope", [0, 9999], self.n, fake_preds(), 25, np.random.default_rng(0))

    def test_allowed_mask(self):
        ok = SP.allowed_mask(100, [10, 50], 5)
        self.assertFalse(ok[6:15].any())
        self.assertTrue(ok[5] and ok[15])


class Data(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref = SP.Reference("gaussian", 0.05, 3)

    def test_a_sensor_keeps_its_measurement_when_others_are_added(self):
        with tempfile.TemporaryDirectory() as t:
            a = BL.load_dataset(self.ref.write([0, 4000, 9999], os.path.join(t, "a.npz"), "a"))
            b = BL.load_dataset(self.ref.write([0, 2000, 4000, 9999], os.path.join(t, "b.npz"), "b"))
        ia, ib = list(a["idx"]).index(4000), list(b["idx"]).index(4000)
        self.assertEqual(a["fields"]["T"][ia], b["fields"]["T"][ib])
        self.assertEqual(a["meta"]["true_params"]["Ea"], 121417.2)
        self.assertEqual(a["meta"]["n_obs"], 3)

    def test_replicates_differ_and_are_reproducible(self):
        other = SP.Reference("gaussian", 0.05, 4)
        again = SP.Reference("gaussian", 0.05, 3)
        self.assertFalse(np.allclose(self.ref.noisy["T"], other.noisy["T"]))
        np.testing.assert_array_equal(self.ref.noisy["T"], again.noisy["T"])
        self.assertFalse(np.allclose(self.ref.noisy["T"], self.ref.ref["T"]))


class Trajectory(unittest.TestCase):
    def test_loop_adds_one_sensor_per_step_and_writes_rows(self):
        ref = SP.Reference("gaussian", 0.05, 0)
        calls = []

        def evaluate(strategy, rep, idx):
            calls.append(len(idx))
            p = fake_preds(seed=len(idx))
            T = p["T"]; u = p["u"]
            agg = {q: {"mean": 1.0, "sd": 0.1, "true": 1.0} for q in SP.PARAMS}
            return {"agg": agg, "T": T, "u": u, "Tref": T.mean(axis=0), "uref": u.mean(axis=0), "wall": 1.0}

        rows = []
        for strat in SP.STRATEGIES:
            init = evaluate("init", 0, SP.initial_sensors(ref.n, 10))
            idx = SP.run_trajectory(ref, strat, 0, 10, 14, 25, evaluate, init, rows.append)
            self.assertEqual(len(idx), 14)
            self.assertEqual(len(set(idx)), 14)
        self.assertEqual(len(rows), 4 * 5)  # step 0 plus 4 additions per strategy
        self.assertEqual(sorted({r["n_sensors"] for r in rows}), [10, 11, 12, 13, 14])
        self.assertEqual(set(rows[0]), set(SP.COLUMNS))


class ModelBasedRules(unittest.TestCase):
    """D-optimal and Laplace-variance rules on a synthetic sensitivity model (no solver)."""
    n = 1000

    def model(self):
        from solvers.placement_rules import Model
        x = np.linspace(0, 1, self.n)
        # parameter 1 is seen everywhere, parameter 2 only around x = 0.8
        gT = np.stack([np.ones(self.n), np.exp(-((x - 0.8) / 0.05) ** 2)], axis=1)
        gu = np.stack([np.zeros(self.n), np.zeros(self.n)], axis=1)
        sig = {"T": np.ones(self.n), "u": np.ones(self.n)}
        return Model({"T": gT, "u": gu}, sig, {"T": 1.0, "u": 1.0})

    def test_doptimal_adds_the_missing_direction(self):
        m = self.model()
        idx = [0, 100, 300, 500]  # only parameter 1 is informed there
        new = SP.choose("doptimal", idx, self.n, None, 5, np.random.default_rng(0), model=m)
        self.assertLess(abs(new / (self.n - 1) - 0.8), 0.06)

    def test_laplace_picks_the_most_uncertain_prediction(self):
        m = self.model()
        idx = [0, 100, 300, 500]
        new = SP.choose("laplace", idx, self.n, None, 5, np.random.default_rng(0), model=m)
        self.assertLess(abs(new / (self.n - 1) - 0.8), 0.06)

    def test_respects_separation_and_needs_a_model(self):
        m = self.model()
        idx = [0, 800]
        new = SP.choose("doptimal", idx, self.n, None, 25, np.random.default_rng(0), model=m)
        self.assertGreaterEqual(abs(new - 800), 25)
        with self.assertRaises(ValueError):
            SP.choose("doptimal", idx, self.n, None, 25, np.random.default_rng(0))

    def test_real_sensitivities_have_the_right_shape(self):
        from solvers.placement_rules import build
        ref = SP.Reference("gaussian", 0.05, 0)
        m = build(ref)
        self.assertEqual(m.F.shape, (ref.n, 2, 2))
        self.assertTrue(np.all(np.isfinite(m.F)))
        # the information is largest near the flame front, and the greedy D-optimal design beats evenly spaced sensors
        score = m.F[:, 0, 0] + m.F[:, 1, 1]
        front = int(np.argmax(np.abs(np.gradient(ref.ref["T"]))))
        self.assertLess(abs(int(np.argmax(score)) - front) / ref.n, 0.1)
        from solvers.placement_rules import choose_model_based
        idx = SP.initial_sensors(ref.n, 10)
        even = SP.initial_sensors(ref.n, 25)
        for _ in range(15):
            idx = sorted(idx + [choose_model_based("doptimal", idx, m, SP.allowed_mask(ref.n, idx, 25))])
        self.assertGreater(np.linalg.det(m.information(idx)), np.linalg.det(m.information(even)))


if __name__ == "__main__":
    unittest.main()
