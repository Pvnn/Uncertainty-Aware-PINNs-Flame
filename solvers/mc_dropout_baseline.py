"""MC-dropout baseline on the cases of a coverage grid (Case 3 or Case 1).

Per case: ONE warm-started fine-tune of the dropout network (initialised from the configuration's dropout anchor, same member recipe
as ``solvers/ensemble.py``, same data file), then T dropout masks; for each mask the network is frozen and only the inferred
parameters are re-optimised (``solvers/mc_dropout.parameter_samples``). The T parameter vectors are the MC-dropout samples.

Training detail (our adaptation, to be stated in the paper): dropout (shared mask on the last hidden layer's features) is active in the
Adam phase of the anchor and of the fine-tune; it is paused for L-BFGS, which needs a fixed objective (``mc_dropout.DropoutPause``).

    python solvers/fast_pinn.py --case case3 --engine v1 --optimizer hybrid --n-domain 1000 --seed 42 --adam-steps 500 \\
        --lbfgs-maxiter 5000 --iter-per-step 50 --fresh-guard --dropout 0.1 --data-file data/noisy/case3/case3_gaussian_n05_obs25.npz \\
        --out-root solvers/runs/dropout/anchor --tag dropout_anchor            # the dropout anchor
    python solvers/mc_dropout_baseline.py --case case3 --noise gaussian --level 0.05 --n-obs 25 --seeds 1 6 --dropout 0.1 \\
        --anchor "solvers/runs/dropout/anchor/*/models/final-*.pt" --study case3_dropout --config-id C3-G5-25

Output ``data/records/<study>/<config_id>.csv``: one row per case with the trained estimate, the mean and standard deviation of the
MC samples, the 5 % and 95 % sample quantiles (physical units) and the true values. A re-run of a case is skipped.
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
COLUMNS = ["study", "case", "config_id", "noise_type", "noise_level", "n_obs", "data_seed", "member_seed", "init_from", "dropout", "n_samples", "n_failed", "n_retried"] \
    + [p + "_est" for p in PARAMS] + [p + "_mcmean" for p in PARAMS] + [p + "_sd" for p in PARAMS] \
    + [p + "_q05" for p in PARAMS] + [p + "_q95" for p in PARAMS] + ["true_" + p for p in PARAMS] \
    + ["train_wall_s", "mc_wall_s", "run_dir", "git"]


def one_case(case, data_file, anchor, out_root, study, config_id, dropout, n_samples, max_iter):
    from solvers import ensemble
    from solvers.fast_pinn import FastPinnConfig, HybridConfig, run
    from solvers.mc_dropout import parameter_samples
    from solvers.noisy_data import make_hook
    with np.load(data_file) as d:
        meta = json.loads(str(d["meta"]))
    data_seed = int(meta.get("data_seed", 0))
    seed = 1000 * data_seed + 950  # distinct from ensemble members (+1..+8) and the Laplace run (+900)
    cid = os.path.splitext(os.path.basename(data_file))[0]
    rec = ensemble.RECIPES[case]
    kw = dict(case=case, seed=seed, out_root=os.path.join(out_root, cid), tag="dropout", init_from=anchor, dropout=dropout,
              observation_hook=make_hook(data_file))
    if case == "case1":
        cfg = FastPinnConfig(engine=rec["engine"], optimizer=rec["optimizer"], n_iter=rec["n_iter"], hybrid=HybridConfig(adam_lr=rec["adam_lr"]), **kw)
    else:
        cfg = FastPinnConfig(engine=rec["engine"], optimizer=rec["optimizer"], n_domain=rec["n_domain"], fresh_guard=rec.get("fresh_guard", False),
                             hybrid=HybridConfig(adam_steps=rec["adam_steps"], lbfgs_maxiter=rec["lbfgs_maxiter"], adam_lr=rec["adam_lr"], lbfgs_iter_per_step=50), **kw)
    s, b = run(cfg, return_built=True)
    ensemble.prune_model_last(s["run_dir"])  # the redundant DeepXDE-format checkpoint (34 MB); final-N.pt holds the same weights
    keys = list(b.para_dict)
    est = {NAMES[k]: b.para_dict[k].detach().item() / b.scales[k] for k in keys}
    t0 = time.time()
    samp, info = parameter_samples(b.model, b.ext_vars, n_samples=n_samples, seed=data_seed, max_iter=max_iter, return_info=True)
    mc_wall = time.time() - t0
    phys = {NAMES[k]: samp[:, i] / b.scales[k] for i, k in enumerate(keys)}
    np.savez(os.path.join(s["run_dir"], "mc_samples.npz"), **phys)
    true = meta.get("true_params", {})
    row = {"study": study, "case": case, "config_id": config_id, "noise_type": meta["noise_type"], "noise_level": meta["noise_level"],
           "n_obs": meta["n_obs"], "data_seed": data_seed, "member_seed": seed, "init_from": ensemble._rel(anchor), "dropout": dropout,
           "n_samples": len(samp), "n_failed": info["failed"], "n_retried": info["retried"], "train_wall_s": round(s.get("total_wall_s", 0), 2), "mc_wall_s": round(mc_wall, 2),
           "run_dir": s["run_dir"], "git": ensemble._git()}
    for p in PARAMS:
        row["true_" + p] = true.get(p, "")
        if p in phys:
            v = phys[p]
            row.update({p + "_est": est[p], p + "_mcmean": float(v.mean()), p + "_sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                        p + "_q05": float(np.quantile(v, 0.05)), p + "_q95": float(np.quantile(v, 0.95))})
        else:
            row.update({p + "_est": "", p + "_mcmean": "", p + "_sd": "", p + "_q05": "", p + "_q95": ""})
    return row


def main():
    from solvers import draws
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case", choices=["case1", "case3"], required=True)
    ap.add_argument("--noise", choices=["gaussian", "laplace"], required=True)
    ap.add_argument("--level", type=float, required=True)
    ap.add_argument("--n-obs", type=int, required=True)
    ap.add_argument("--seeds", type=int, nargs=2, metavar=("FIRST", "LAST"), required=True)
    ap.add_argument("--anchor", required=True, help="final-*.pt of the dropout anchor (glob)")
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--n-samples", type=int, default=30)
    ap.add_argument("--max-iter", type=int, default=50, help="L-BFGS iterations per mask when re-optimising the parameters")
    ap.add_argument("--study", required=True)
    ap.add_argument("--config-id", required=True)
    ap.add_argument("--draws-dir", default=os.path.join(ROOT, "data", "draws"))
    ap.add_argument("--out-root", default=os.path.join(ROOT, "solvers", "runs", "dropout"))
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
        row = one_case(a.case, f, anchors[-1], os.path.join(a.out_root, a.study, a.config_id), a.study, a.config_id, a.dropout, a.n_samples, a.max_iter)
        new = not os.path.exists(path)
        with open(path, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=COLUMNS, lineterminator="\n")
            if new:
                w.writeheader()
            w.writerow(row)
        print("case", sd_, "done: train", row["train_wall_s"], "s, mc", row["mc_wall_s"], "s", flush=True)


if __name__ == "__main__":
    main()
