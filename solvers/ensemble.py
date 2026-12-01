"""Warm-started ensemble for ONE case (one noisy dataset): K members fine-tuned from the configuration's anchor.

Member diversity (``--method``):
  boot   sensor bootstrap: each member sees the sensors resampled with replacement (the proposal's "resampled sensor data")
  param  parametric bootstrap: each member sees the observed values plus a fresh draw of the stored noise (sigma_<field>,
         same noise family as the dataset)
  init   control: every member sees the same data; only the member seed (collocation points, optimiser) differs. This is
         the Tier 12 setup, which under-covers; it is kept to show that.

Every member runs through ``fast_pinn.run`` with the observation hook of ``solvers/noisy_data.py`` and ``init_from=anchor``. One
row per member is appended to ``<records>/<study>/<config_id>.csv`` (the interface to ``calibration/``), and
``<out_root>/<case_id>/ensemble.json`` holds the aggregate for this case.

    python solvers/ensemble.py --case case1 --data-file data/draws/case1_gaussian_n05_obs25_s0001.npz --method boot --k 8 \\
        --anchor "solvers/runs/anchors/case1_G5_25/models/final-*.pt" --study pilot --config-id G5-25
"""
import argparse
import csv
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

METHODS = ("boot", "param", "init")
PARAMS = ("sL", "lam", "Ea", "pCurv")
CANON = {"sL": "sL", "lambda": "lam", "lam": "lam", "Ea": "Ea", "Ea_1": "Ea", "Lambda": "pCurv"}
COLUMNS = ["study", "case", "config_id", "noise_type", "noise_level", "n_obs", "data_seed", "method", "member", "member_seed",
           "init_from", "sL_est", "lam_est", "Ea_est", "pCurv_est", "true_sL", "true_lam", "true_Ea", "true_pCurv",
           "wall_s", "steps", "run_dir", "git"]

# Member recipes (Tier 5 / Tier 12): Case 1 "warm B" = 2,000 Adam steps at lr 3e-4; Case 3 = 200 Adam + L-BFGS up to 1,000.
RECIPES = {
    "case1": dict(engine="orig", optimizer="adam", n_iter=2000, adam_lr=3e-4),
    "case3": dict(engine="v1", optimizer="hybrid", adam_steps=200, lbfgs_maxiter=1000, adam_lr=3e-4, n_domain=1000, fresh_guard=True),
}


def _git():
    try:
        return subprocess.check_output(["git", "describe", "--always", "--dirty"], cwd=ROOT, text=True).strip()
    except Exception:
        return ""


def member_dataset(path, method, member_seed, out_path):
    """Write the data one member trains on (same .npz layout as the library) and return out_path."""
    from data_generation.noise_models import add_noise
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    with np.load(path) as d:
        d = {k: d[k] for k in d.files}
    meta = json.loads(str(d["meta"]))
    fields = meta["observed_fields"]
    x = d["x"]
    n = len(x)
    arrays = {"x": x, "idx": d["idx"]}
    for f in fields:
        arrays[f], arrays[f + "_clean"], arrays["sigma_" + f] = d[f], d[f + "_clean"], d["sigma_" + f]
    if method == "boot":
        ii = np.random.default_rng(member_seed).integers(0, n, size=n)
        arrays = {k: v[ii] for k, v in arrays.items()}
    elif method == "param":
        ss = np.random.SeedSequence(member_seed).spawn(len(fields))
        for f, s in zip(fields, ss):
            arrays[f] = add_noise(d[f], d["sigma_" + f], meta["noise_type"], s)
    meta = dict(meta, member_seed=int(member_seed), member_method=method)
    np.savez(out_path, meta=np.array(json.dumps(meta)), **arrays)
    return out_path


def prune_model_last(run_dir):
    """Delete the DeepXDE-format ``model_last-N.pt`` of a member (net + optimizer state, about 34 MB for Case 3) once ``final-N.pt``
    exists. Checked on all 640 Case 3 grid members of pass 1: the two files hold identical network weights, and ``final`` also holds the
    inferred parameters, so nothing in the pipeline reads ``model_last`` of a member. Returns the bytes freed."""
    md = os.path.join(run_dir, "models")
    if not glob.glob(os.path.join(md, "final-*.pt")):
        return 0
    freed = 0
    for f in glob.glob(os.path.join(md, "model_last-*.pt")):
        if os.path.getsize(f) > 1_000_000:
            freed += os.path.getsize(f)
            os.remove(f)
    return freed


def drop_checkpoints(run_dir):
    """Delete every checkpoint of a member (used by studies that only need the summary and the record row, e.g. the fine-tune length
    ablation). Returns the bytes freed."""
    freed = 0
    for f in glob.glob(os.path.join(run_dir, "models", "*.pt")):
        freed += os.path.getsize(f)
        os.remove(f)
    return freed


def _rel(path):
    try:
        return os.path.relpath(path, ROOT)
    except ValueError:  # other drive (Windows)
        return os.path.abspath(path)


def _canon(inferred):
    return {CANON[k]: float(v["inferred"]) for k, v in inferred.items() if k in CANON}


def run_ensemble(case, data_file, method, k, anchor, out_root, study, config_id, case_id=None, records_dir=None,
                 seed_base=None, recipe=None, balance=None, data_weight=None, scratch=False, keep_last=False, drop_all_checkpoints=False):
    from solvers.fast_pinn import FastPinnConfig, HybridConfig, run
    from solvers.noisy_data import make_hook
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    with np.load(data_file) as d:
        meta = json.loads(str(d["meta"]))
    data_seed = int(meta.get("data_seed", 0))
    case_id = case_id or os.path.splitext(os.path.basename(data_file))[0]
    seed_base = 1000 * data_seed if seed_base is None else seed_base
    rec = dict(RECIPES[case], **(recipe or {}))
    cdir = os.path.join(out_root, case_id)
    os.makedirs(cdir, exist_ok=True)
    records_dir = records_dir or os.path.join(ROOT, "data", "records")
    os.makedirs(os.path.join(records_dir, study), exist_ok=True)
    rec_path = os.path.join(records_dir, study, f"{config_id}.csv")
    new = not os.path.exists(rec_path)
    if not new:  # re-running a case (e.g. after an interruption) replaces its earlier rows instead of duplicating them
        with open(rec_path, newline="") as f:
            old = list(csv.DictReader(f))
        keep = [r for r in old if not (r["data_seed"] == str(data_seed) and r["method"] == method)]
        if len(keep) != len(old):
            with open(rec_path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
                w.writeheader()
                w.writerows(keep)
    true = meta.get("true_params", {})
    true_row = {"true_sL": true.get("sL", ""), "true_lam": true.get("lam", ""), "true_Ea": true.get("Ea", ""),
                "true_pCurv": true.get("pCurv", "")}
    git = _git()
    rows = []
    for m in range(k):
        mseed = seed_base + m + 1
        mdata = member_dataset(data_file, method, mseed, os.path.join(cdir, f"data_member{m:02d}.npz"))
        kw = dict(case=case, seed=mseed, out_root=cdir, tag=f"m{m:02d}", init_from=None if scratch else anchor,
                  observation_hook=make_hook(mdata))
        if scratch:  # independent baseline: every member trains from scratch on its own (bootstrapped) data, anchor-recipe settings
            if case == "case1":
                cfg = FastPinnConfig(engine="orig", optimizer="adam", n_iter=rec.get("scratch_n_iter", 30000), **kw)
            else:  # Case 3 anchor recipe: Stage 1 data warm-up, 500 Adam, L-BFGS up to 5,000 on 1,000 frozen points, fresh-point guard
                cfg = FastPinnConfig(engine=rec["engine"], optimizer="hybrid", n_domain=rec["n_domain"], fresh_guard=True,
                                     stage1_steps=rec.get("scratch_stage1", 5000),
                                     hybrid=HybridConfig(adam_steps=rec.get("scratch_adam_steps", 500),
                                                         lbfgs_maxiter=rec.get("scratch_lbfgs_maxiter", 5000), lbfgs_iter_per_step=50), **kw)
        elif case == "case1":
            cfg = FastPinnConfig(engine=rec["engine"], optimizer=rec["optimizer"], n_iter=rec["n_iter"],
                                 hybrid=HybridConfig(adam_lr=rec["adam_lr"]), **kw)
        else:
            extra = {"fresh_guard": rec.get("fresh_guard", False)}
            if balance:
                extra.update(loss_balance=balance, balance_period=50)
            if data_weight:
                extra.update(data_weight=data_weight)
            cfg = FastPinnConfig(engine=rec["engine"], optimizer=rec["optimizer"], n_domain=rec["n_domain"],
                                 hybrid=HybridConfig(adam_steps=rec["adam_steps"], lbfgs_maxiter=rec["lbfgs_maxiter"],
                                                     adam_lr=rec["adam_lr"], lbfgs_iter_per_step=50), **extra, **kw)
        t0 = time.time()
        s = run(cfg)
        if drop_all_checkpoints:
            drop_checkpoints(s["run_dir"])
        elif not keep_last:
            prune_model_last(s["run_dir"])
        est = _canon(s["inferred_params"])
        steps = ""
        if "adam" in s:
            steps = s["adam"]["steps"] + (s["lbfgs"]["iterations"] if s.get("lbfgs") else 0)
        row = {"study": study, "case": case, "config_id": config_id, "noise_type": meta["noise_type"],
               "noise_level": meta["noise_level"], "n_obs": meta["n_obs"], "data_seed": data_seed, "method": method,
               "member": m, "member_seed": mseed, "init_from": "" if scratch else _rel(anchor),
               "wall_s": round(s.get("total_wall_s", time.time() - t0), 2), "steps": steps, "run_dir": s["run_dir"], "git": git,
               **{p + "_est": est.get(p, "") for p in PARAMS}, **true_row}
        rows.append(row)
        with open(rec_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
            if new:
                w.writeheader()
                new = False
            w.writerow(row)
    agg = {"case_id": case_id, "method": method, "k": k, "data_seed": data_seed, "records": rec_path,
           "total_wall_s": sum(r["wall_s"] for r in rows)}
    for p in PARAMS:
        v = [r[p + "_est"] for r in rows if r[p + "_est"] != ""]
        if v:
            agg[p] = {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
                      "true": true.get(p, None)}
    with open(os.path.join(cdir, "ensemble.json"), "w") as f:
        json.dump(agg, f, indent=1)
    return rows, agg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case", choices=["case1", "case3"], required=True)
    ap.add_argument("--data-file", required=True)
    ap.add_argument("--method", choices=METHODS, default="boot")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--anchor", required=True, help="final-*.pt of the configuration's anchor (glob allowed)")
    ap.add_argument("--out-root", default=os.path.join(ROOT, "solvers", "runs", "ensembles"))
    ap.add_argument("--study", required=True)
    ap.add_argument("--config-id", required=True)
    ap.add_argument("--case-id", default=None)
    ap.add_argument("--records", default=None, help="records directory (default data/records)")
    ap.add_argument("--balance", default=None, choices=["anneal", "anneal-mean"])
    ap.add_argument("--data-weight", type=float, default=None)
    a = ap.parse_args()
    anchors = sorted(glob.glob(a.anchor))
    if not anchors:
        raise SystemExit(f"no anchor checkpoint matches {a.anchor}")
    rows, agg = run_ensemble(a.case, a.data_file, a.method, a.k, anchors[-1], a.out_root, a.study, a.config_id, a.case_id,
                             a.records, balance=a.balance, data_weight=a.data_weight)
    print(json.dumps(agg, indent=1))


if __name__ == "__main__":
    main()
