"""Laplace baseline on the cases of a coverage grid: ONE warm-started fine-tune per case (no ensemble), then the Gauss-Newton
Laplace covariance of the inferred parameters (``solvers/laplace.py``) in both modes (``params`` and ``last_layer``).

    python solvers/laplace_baseline.py --case case3 --noise gaussian --level 0.05 --n-obs 25 --seeds 1 6 \\
        --anchor "solvers/runs/guard_test/G5-25/case3_v1_hybrid_seed42_guard/models/final-*.pt" --study case3_laplace --config-id C3-G5-25

Output ``data/records/<study>/<config_id>.csv``: one row per (case, mode) with the parameter estimates, their Laplace standard
deviations (physical units) and the true values. The case and fine-tune recipe are those of ``solvers/ensemble.py`` (same data
files, same member recipe), so the rows compare directly with the ensemble records of the same cases (``data_seed``). A re-run of a
case replaces its rows.
"""
import argparse
import csv
import glob
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

NAMES = {"sL": "sL", "lam": "lam", "Ea": "Ea", "pCurv": "pCurv", "Ea1": "Ea"}
PARAMS = ("sL", "lam", "Ea", "pCurv")
COLUMNS = ["study", "case", "config_id", "noise_type", "noise_level", "n_obs", "data_seed", "mode", "member_seed", "init_from"] \
    + [p + "_est" for p in PARAMS] + [p + "_sd" for p in PARAMS] + ["true_" + p for p in PARAMS] \
    + ["loss", "s2", "m", "p", "train_wall_s", "laplace_wall_s", "run_dir", "git"]


def one_case(case, data_file, anchor, out_root, study, config_id, seed_base=None, modes=("params", "last_layer")):
    from solvers import ensemble
    from solvers.fast_pinn import FastPinnConfig, HybridConfig, run
    from solvers.laplace import laplace
    from solvers.noisy_data import make_hook
    with np.load(data_file) as d:
        meta = json.loads(str(d["meta"]))
    data_seed = int(meta.get("data_seed", 0))
    seed = (1000 * data_seed if seed_base is None else seed_base) + 900  # not a member seed of the ensemble grid
    cid = os.path.splitext(os.path.basename(data_file))[0]
    rec = ensemble.RECIPES[case]
    kw = dict(case=case, seed=seed, out_root=os.path.join(out_root, cid), tag="laplace", init_from=anchor, observation_hook=make_hook(data_file))
    if case == "case1":
        cfg = FastPinnConfig(engine=rec["engine"], optimizer=rec["optimizer"], n_iter=rec["n_iter"], hybrid=HybridConfig(adam_lr=rec["adam_lr"]), **kw)
    else:
        cfg = FastPinnConfig(engine=rec["engine"], optimizer=rec["optimizer"], n_domain=rec["n_domain"], fresh_guard=rec.get("fresh_guard", False),
                             hybrid=HybridConfig(adam_steps=rec["adam_steps"], lbfgs_maxiter=rec["lbfgs_maxiter"], adam_lr=rec["adam_lr"], lbfgs_iter_per_step=50), **kw)
    s, b = run(cfg, return_built=True)
    ensemble.prune_model_last(s["run_dir"])  # the redundant DeepXDE-format checkpoint (34 MB); final-N.pt holds the same weights
    true = meta.get("true_params", {})
    keys = list(b.para_dict)
    est = {NAMES[k]: b.para_dict[k].detach().item() / b.scales[k] for k in keys}
    rows = []
    for mode in modes:
        t0 = time.time()
        res = laplace(b.model, b.ext_vars, mode)
        sd = {NAMES[k]: float(res["sd"][i]) / b.scales[k] for i, k in enumerate(keys)}
        rows.append({"study": study, "case": case, "config_id": config_id, "noise_type": meta["noise_type"], "noise_level": meta["noise_level"],
                     "n_obs": meta["n_obs"], "data_seed": data_seed, "mode": mode, "member_seed": seed, "init_from": ensemble._rel(anchor),
                     **{p + "_est": est.get(p, "") for p in PARAMS}, **{p + "_sd": sd.get(p, "") for p in PARAMS},
                     **{"true_" + p: true.get(p, "") for p in PARAMS},
                     "loss": res["loss"], "s2": res["s2"], "m": res["m"], "p": res["p"],
                     "train_wall_s": round(s.get("total_wall_s", 0), 2), "laplace_wall_s": round(time.time() - t0, 2),
                     "run_dir": s["run_dir"], "git": ensemble._git()})
    return rows


def main():
    from solvers import draws
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case", choices=["case1", "case3"], required=True)
    ap.add_argument("--noise", choices=["gaussian", "laplace"], required=True)
    ap.add_argument("--level", type=float, required=True)
    ap.add_argument("--n-obs", type=int, required=True)
    ap.add_argument("--seeds", type=int, nargs=2, metavar=("FIRST", "LAST"), required=True)
    ap.add_argument("--anchor", required=True)
    ap.add_argument("--study", required=True)
    ap.add_argument("--config-id", required=True)
    ap.add_argument("--modes", nargs="+", default=["params", "last_layer"])
    ap.add_argument("--draws-dir", default=os.path.join(ROOT, "data", "draws"))
    ap.add_argument("--out-root", default=os.path.join(ROOT, "solvers", "runs", "laplace"))
    ap.add_argument("--records", default=os.path.join(ROOT, "data", "records"))
    a = ap.parse_args()
    anchors = sorted(glob.glob(a.anchor))
    if not anchors:
        raise SystemExit(f"no anchor checkpoint matches {a.anchor}")
    os.makedirs(os.path.join(a.records, a.study), exist_ok=True)
    path = os.path.join(a.records, a.study, f"{a.config_id}.csv")
    for sd_ in range(a.seeds[0], a.seeds[1] + 1):
        f = draws.make_case_file(a.case, a.noise, a.level, a.n_obs, sd_, a.draws_dir)
        old = []
        if os.path.exists(path):
            with open(path, newline="") as fh:
                old = list(csv.DictReader(fh))
        if any(r["data_seed"] == str(sd_) for r in old):
            print("skip seed", sd_, flush=True)
            continue
        rows = one_case(a.case, f, anchors[-1], os.path.join(a.out_root, a.study, a.config_id), a.study, a.config_id, modes=tuple(a.modes))
        new = not os.path.exists(path)
        with open(path, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=COLUMNS, lineterminator="\n")
            if new:
                w.writeheader()
            w.writerows(rows)
        print("case", sd_, "done", [(r["mode"], r["laplace_wall_s"]) for r in rows], flush=True)


if __name__ == "__main__":
    main()
