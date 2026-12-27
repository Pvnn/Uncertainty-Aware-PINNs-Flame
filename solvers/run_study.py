"""Run the warm-started ensemble for a range of cases (data seeds) of one configuration; resumable.

    python solvers/run_study.py --case case1 --noise gaussian --level 0.05 --n-obs 25 --seeds 1 20 --method boot --k 8 \
        --anchor "solvers/runs/anchors/case1_orig_adam_seed42_G5_25/models/final-*.pt" --study pilot_interval --config-id G5-25-boot

Cases whose ``ensemble.json`` already exists under ``--out-root`` are skipped, so the command can be restarted after an interruption.
"""
import argparse
import glob
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from solvers import draws, ensemble  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case", choices=["case1", "case3"], required=True)
    ap.add_argument("--noise", choices=["gaussian", "laplace"], required=True)
    ap.add_argument("--level", type=float, required=True)
    ap.add_argument("--n-obs", type=int, required=True)
    ap.add_argument("--seeds", type=int, nargs=2, metavar=("FIRST", "LAST"), required=True)
    ap.add_argument("--method", choices=ensemble.METHODS, default="boot")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--adam-steps", type=int, default=None, help="Case 3 member recipe override: Adam steps of the fine-tune (default 200)")
    ap.add_argument("--lbfgs-maxiter", type=int, default=None, help="Case 3 member recipe override: L-BFGS iterations (default 1000)")
    ap.add_argument("--drop-checkpoints", action="store_true", help="delete every member checkpoint after the run (studies that need only the records)")
    ap.add_argument("--anchor", default=None, help="anchor checkpoint (glob); not used with --scratch")
    ap.add_argument("--scratch", action="store_true", help="independent baseline: members train from scratch (Case 1)")
    ap.add_argument("--hide", nargs="*", default=[], help="partial observability: observed fields to hide (Case 1: T or u)")
    ap.add_argument("--perturb", type=float, nargs=2, default=None, metavar=("F_LAM", "F_EA"), help="Case 1: generate the data at lambda*F_LAM and Ea*F_EA (reference solver)")
    ap.add_argument("--nu", type=float, default=None, help="Case 1 model-error test: generate the data with this reaction order (the PINN keeps 1.6)")
    ap.add_argument("--random-truth", type=float, nargs=2, default=None, metavar=("H_LAM", "H_EA"), help="Case 1: every dataset has its own true parameters, uniform in 1 +/- H_LAM and 1 +/- H_EA times the reference values")
    ap.add_argument("--study", required=True)
    ap.add_argument("--config-id", required=True)
    ap.add_argument("--draws-dir", default=os.path.join(ROOT, "data", "draws"))
    ap.add_argument("--out-root", default=os.path.join(ROOT, "solvers", "runs", "ensembles"))
    ap.add_argument("--records", default=None)
    a = ap.parse_args()
    anchors = [None] if a.scratch else sorted(glob.glob(a.anchor or ""))
    if not anchors:
        raise SystemExit(f"no anchor checkpoint matches {a.anchor}")
    out_root = os.path.join(a.out_root, a.study, a.config_id)
    for s in range(a.seeds[0], a.seeds[1] + 1):
        pert = draws.random_perturb(s, *a.random_truth) if a.random_truth else a.perturb
        f = draws.make_case_file(a.case, a.noise, a.level, a.n_obs, s, a.draws_dir, tuple(a.hide), pert, a.nu)
        cid = os.path.splitext(os.path.basename(f))[0]
        if os.path.exists(os.path.join(out_root, cid, "ensemble.json")):
            print("skip", cid, flush=True)
            continue
        recipe = {k: v for k, v in (("adam_steps", a.adam_steps), ("lbfgs_maxiter", a.lbfgs_maxiter)) if v is not None}
        rows, agg = ensemble.run_ensemble(a.case, f, a.method, a.k, anchors[-1], out_root, a.study, a.config_id, cid, a.records, scratch=a.scratch,
                                          recipe=recipe or None, drop_all_checkpoints=a.drop_checkpoints)
        print(cid, "done", round(agg["total_wall_s"]), "s", flush=True)


if __name__ == "__main__":
    main()
