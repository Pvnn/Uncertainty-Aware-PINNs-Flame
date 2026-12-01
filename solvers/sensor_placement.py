"""Sensor placement test on Case 1 (CPU): does choosing the next sensor where the ensemble disagrees narrow the parameter uncertainty
faster than other rules?

One *replicate* = one noise realisation of the whole reference grid (so a sensor keeps its measurement when others are added). A
*trajectory* starts from ``n0`` evenly spaced sensors (the same for every strategy of a replicate) and adds one sensor at a time up to
``n_final``. After every addition an ensemble of K warm-started members is trained on the sensors so far (``solvers/ensemble.py``,
bootstrap members, all warm from one anchor), which gives, per step, the parameter estimates, their ensemble standard deviation and
the ensemble mean / variance of the predicted fields on the reference grid. Strategies for the next sensor (all keep at least
``min_sep`` grid points from existing sensors, except ``uniform``):

  variance  largest normalised ensemble variance of the predicted T and u (the proposal's rule)
  random    uniformly random allowed position
  uniform   middle of the largest gap between sensors (space filling)
  gradient  largest |dT/dx| of the ensemble-mean temperature (put sensors on the flame front)
  doptimal  greedy D-optimal design from the reference solver's sensitivities (solvers/placement_rules.py; not run by default)
  laplace   largest field variance implied by the Laplace covariance of the parameters (solvers/placement_rules.py; not run by default)

Output: ``data/records/placement/<config>.csv``, one row per (replicate, strategy, step) with the parameter means, standard deviations
and errors, the field error of the ensemble mean, the chosen position and the wall-clock; per-step arrays in ``solvers/runs/placement``.
A (replicate, strategy) trajectory that was interrupted is redone from the start; finished ones are skipped.

    python solvers/sensor_placement.py --replicates 0 3 --noise gaussian --level 0.05 --k 6 --n0 10 --n-final 25
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from data_generation import build_library as BL  # noqa: E402
from data_generation.noise_models import add_noise, noise_std  # noqa: E402

STRATEGIES = ("uniform", "random", "gradient", "variance")
MODEL_RULES = ("doptimal", "laplace")  # model-based rules (solvers/placement_rules.py): need no ensemble to choose; run with --strategies
ALL_STRATEGIES = STRATEGIES + MODEL_RULES
PARAMS = ("sL", "lam", "Ea")
COLUMNS = ["replicate", "strategy", "step", "n_sensors", "new_idx", "new_x"] \
    + [f"{p}_{s}" for p in PARAMS for s in ("mean", "sd", "err_pct")] \
    + ["T_l2re_pct", "u_l2re_pct", "mean_var_T", "mean_var_u", "wall_s", "git"]
N_PRED = 5001  # the PINN's prediction grid (linspace over the same domain as the library grid)


# ------------------------------------------------------------------------------------------------ data
class Reference:
    """Library reference profiles and the full-grid noise of one replicate."""

    def __init__(self, noise_type="gaussian", level=0.05, replicate=0):
        cfg = BL.CASES["case1"]
        self.cfg, self.noise_type, self.level, self.replicate = cfg, noise_type, level, replicate
        self.ref = BL.load_reference(os.path.join(ROOT, cfg["ref"]), cfg["species"])
        self.true = dict(cfg["true"], **{k: float(self.ref[v]) for k, v in cfg["true_from_ref"].items() if v in self.ref})
        self.fields = [f for f in cfg["observed"] if f not in BL.DEFAULT_HIDDEN]
        self.x, self.n = self.ref["x"], len(self.ref["x"])
        ss = np.random.SeedSequence([7_000_000, int(replicate), int(round(level * 1000))]).spawn(len(self.fields))
        self.sigma, self.noisy = {}, {}
        for f, s in zip(self.fields, ss):
            sg, _, _ = noise_std(self.x, self.ref["T"], self.ref[f], level, BL.DEFAULT_GAMMA, cfg["floor_frac"])
            self.sigma[f] = sg
            self.noisy[f] = add_noise(self.ref[f], sg, noise_type, s)  # one noise draw per grid point, fixed for the replicate

    def write(self, idx, path, tag):
        idx = np.asarray(sorted(int(i) for i in idx))
        arrays = {"x": self.x[idx], "idx": idx}
        for f in self.fields:
            arrays[f] = self.noisy[f][idx]
            arrays[f + "_clean"] = self.ref[f][idx]
            arrays["sigma_" + f] = self.sigma[f][idx]
        settings = {"case": self.cfg["label"], "noise_type": self.noise_type, "noise_level": self.level, "n_obs": int(len(idx)),
                    "noise_seed": -1, "mask_seed": -1, "gamma": BL.DEFAULT_GAMMA, "floor_frac": self.cfg["floor_frac"],
                    "uniform_frac": -1, "observed_fields": self.fields, "hidden_fields": list(BL.DEFAULT_HIDDEN),
                    "data_seed": int(len(idx)), "placement_tag": tag}
        BL.save_dataset(path, arrays, settings, self.true, self.cfg["ref"])
        return path


def initial_sensors(n, n0):
    """n0 evenly spaced grid indices including both ends."""
    return sorted({int(round(i)) for i in np.linspace(0, n - 1, n0)})


# ------------------------------------------------------------------------------------------------ choosing the next sensor
def allowed_mask(n, idx, min_sep):
    ok = np.ones(n, dtype=bool)
    for i in idx:
        ok[max(0, i - min_sep + 1):i + min_sep] = False
    return ok


def to_library(score_pred, n):
    """Map a score on the 5001-point prediction grid to the n-point library grid (nearest prediction point)."""
    j = np.rint(np.arange(n) * (len(score_pred) - 1) / (n - 1)).astype(int)
    return score_pred[j]


def choose(strategy, idx, n, preds, min_sep, rng, ref_ranges=(1.0, 1.0), model=None):
    """Next sensor (library grid index). ``preds``: dict with 'T' and 'u' arrays (K, 5001) of the current ensemble."""
    idx = sorted(idx)
    if strategy == "uniform":
        gaps = np.diff(idx)
        k = int(np.argmax(gaps))
        return int((idx[k] + idx[k + 1]) // 2)
    ok = allowed_mask(n, idx, min_sep)
    if not ok.any():
        raise RuntimeError("no allowed sensor position left")
    if strategy == "random":
        return int(rng.choice(np.flatnonzero(ok)))
    if strategy in MODEL_RULES:
        if model is None:
            raise ValueError(f"{strategy} needs the sensitivity model (placement_rules.build)")
        from solvers.placement_rules import choose_model_based
        return choose_model_based(strategy, idx, model, ok)
    if strategy == "gradient":
        T = preds["T"].mean(axis=0)
        score = to_library(np.abs(np.gradient(T)), n)
    elif strategy == "variance":
        vT, vu = preds["T"].var(axis=0, ddof=1), preds["u"].var(axis=0, ddof=1)
        score = to_library(vT / ref_ranges[0] ** 2 + vu / ref_ranges[1] ** 2, n)
    else:
        raise ValueError(strategy)
    score = np.where(ok, score, -np.inf)
    return int(np.argmax(score))


# ------------------------------------------------------------------------------------------------ evaluation of one sensor set
def make_evaluator(ref, anchor, k, out_root, records_dir):
    from solvers import ensemble

    def evaluate(strategy, replicate, idx):
        n = len(idx)
        tag = f"rep{replicate}_{strategy}_n{n:02d}"
        os.makedirs(os.path.join(out_root, "data"), exist_ok=True)
        f = ref.write(idx, os.path.join(out_root, "data", tag + ".npz"), tag)
        rows, agg = ensemble.run_ensemble("case1", f, "boot", k, anchor, os.path.join(out_root, "members", f"rep{replicate}_{strategy}"),
                                          "placement", f"rep{replicate}_{strategy}", case_id=f"n{n:02d}", records_dir=records_dir,
                                          seed_base=10000 * replicate + 100 * n)
        T = np.stack([np.load(os.path.join(r["run_dir"], "data", "T_1D_predicted.npy")) for r in rows])
        u = np.stack([np.load(os.path.join(r["run_dir"], "data", "u_1D_predicted.npy")) for r in rows])
        Tref = np.load(os.path.join(rows[0]["run_dir"], "data", "T_1D_reference.npy"))
        uref = np.load(os.path.join(rows[0]["run_dir"], "data", "u_1D_reference.npy"))
        # the members' files are the only large outputs; keep the summary arrays, drop the per-member prediction folders' pictures
        return {"agg": agg, "T": T, "u": u, "Tref": Tref, "uref": uref, "wall": agg["total_wall_s"]}
    return evaluate


def metrics_row(replicate, strategy, step, idx, new_idx, ref, res):
    row = {"replicate": replicate, "strategy": strategy, "step": step, "n_sensors": len(idx),
           "new_idx": "" if new_idx is None else int(new_idx), "new_x": "" if new_idx is None else float(ref.x[new_idx]),
           "wall_s": round(res["wall"], 1), "git": ""}
    for p in PARAMS:
        a = res["agg"][p]
        row.update({f"{p}_mean": a["mean"], f"{p}_sd": a["sd"], f"{p}_err_pct": (a["mean"] - a["true"]) / abs(a["true"]) * 100})
    for name, key, rk in (("T", "T", "Tref"), ("u", "u", "uref")):
        m = res[key].mean(axis=0)
        row[f"{name}_l2re_pct"] = float(np.linalg.norm(m - res[rk]) / np.linalg.norm(res[rk]) * 100)
        row[f"mean_var_{name}"] = float(res[key].var(axis=0, ddof=1).mean())
    return row


def run_trajectory(ref, strategy, replicate, n0, n_final, min_sep, evaluate, init_res, write_row, seed=0):
    """Run one strategy from the common start; ``evaluate(strategy, replicate, idx)`` -> result dict; returns the final sensor set."""
    rng = np.random.default_rng(np.random.SeedSequence([8_000_000, replicate, ALL_STRATEGIES.index(strategy), seed]))
    idx = initial_sensors(ref.n, n0)
    res = init_res
    ranges = (float(np.ptp(ref.ref["T"])), float(np.ptp(ref.ref["u"])))
    model = None
    if strategy in MODEL_RULES:
        from solvers.placement_rules import build
        model = build(ref)
    write_row(metrics_row(replicate, strategy, 0, idx, None, ref, res))
    for step in range(1, n_final - n0 + 1):
        new = choose(strategy, idx, ref.n, res, min_sep, rng, ranges, model)
        idx = sorted(idx + [new])
        res = evaluate(strategy, replicate, idx)
        write_row(metrics_row(replicate, strategy, step, idx, new, ref, res))
    return idx


# ------------------------------------------------------------------------------------------------ driver
def read_rows(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--replicates", type=int, nargs="+", required=True, help="replicate numbers, e.g. 0 3")
    ap.add_argument("--noise", default="gaussian")
    ap.add_argument("--level", type=float, default=0.05)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--n0", type=int, default=10)
    ap.add_argument("--n-final", type=int, default=25)
    ap.add_argument("--min-sep", type=int, default=25, help="minimum distance (library grid points) between sensors")
    ap.add_argument("--strategies", nargs="+", default=list(STRATEGIES))
    ap.add_argument("--anchor", default=os.path.join(ROOT, "solvers", "runs", "case1_grid", "anchors", "C1-G5-25", "*", "models", "final-*.pt"))
    ap.add_argument("--config-id", default="C1-G5")
    ap.add_argument("--out-root", default=os.path.join(ROOT, "solvers", "runs", "placement"))
    ap.add_argument("--records", default=os.path.join(ROOT, "data", "records"))
    a = ap.parse_args()
    import glob
    anchors = sorted(glob.glob(a.anchor))
    if not anchors:
        raise SystemExit(f"no anchor matches {a.anchor}")
    os.makedirs(os.path.join(a.records, "placement"), exist_ok=True)
    out_csv = os.path.join(a.records, "placement", f"{a.config_id}.csv")
    git = ""
    try:
        from solvers.ensemble import _git
        git = _git()
    except Exception:
        pass
    for rep in a.replicates:
        ref = Reference(a.noise, a.level, rep)
        evaluate = make_evaluator(ref, anchors[-1], a.k, os.path.join(a.out_root, f"rep{rep}"), os.path.join(a.out_root, f"rep{rep}", "records"))
        start = initial_sensors(ref.n, a.n0)
        existing = read_rows(out_csv)
        t0 = time.time()
        init_res = evaluate("init", rep, start)
        print(f"replicate {rep}: initial ensemble of {a.n0} sensors done in {time.time() - t0:.0f} s", flush=True)
        for strat in a.strategies:
            done = [r for r in existing if r["replicate"] == str(rep) and r["strategy"] == strat]
            if any(int(r["step"]) == a.n_final - a.n0 for r in done):
                print(f"replicate {rep} {strat}: finished, skipped", flush=True)
                continue
            if done:  # interrupted trajectory: drop its rows and redo it
                keep = [r for r in existing if not (r["replicate"] == str(rep) and r["strategy"] == strat)]
                with open(out_csv, "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
                    w.writeheader()
                    w.writerows(keep)
            def write_row(row):
                row["git"] = git
                new = not os.path.exists(out_csv)
                with open(out_csv, "a", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
                    if new:
                        w.writeheader()
                    w.writerow(row)
            t1 = time.time()
            run_trajectory(ref, strat, rep, a.n0, a.n_final, a.min_sep, evaluate, init_res, write_row)
            print(f"replicate {rep} {strat}: trajectory done in {time.time() - t1:.0f} s", flush=True)
            existing = read_rows(out_csv)


if __name__ == "__main__":
    main()
