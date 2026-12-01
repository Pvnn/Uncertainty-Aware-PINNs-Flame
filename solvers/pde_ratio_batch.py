"""PDE-only fresh-point ratio (plan 3.6 `fresh_pde_ratio`) for every member of a Case 3 grid record file. CPU only; resumable.

    python solvers/pde_ratio_batch.py data/records/case3_grid/C3-G5-25.csv --seeds 1 20 --out data/records/pde_ratio/C3-G5-25_a.csv

Per member: mean squared residual of the 8 PDE equations on fresh random points (3 draws of 1,000) divided by the PDE part of the final
training loss (losses_history.csv). Case 1 runs use another residual engine and are not covered by solvers/generalization.py.
"""
import argparse
import csv
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

from solvers.generalization import check  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("records")
    ap.add_argument("--seeds", type=int, nargs=2, required=True)
    ap.add_argument("--draws", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = [r for r in csv.DictReader(open(a.records, newline="")) if a.seeds[0] <= int(r["data_seed"]) <= a.seeds[1]]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    done = set()
    if os.path.exists(a.out):
        done = {(r["data_seed"], r["member"]) for r in csv.DictReader(open(a.out, newline=""))}
    fields = ["study", "config_id", "data_seed", "member", "fresh_pde", "train_pde", "fresh_pde_ratio", "lambda_err_pct", "Ea_err_pct", "worst_unseen_field_pct"]
    new = not os.path.exists(a.out)
    with open(a.out, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
        if new:
            w.writeheader()
        for r in rows:
            if (r["data_seed"], r["member"]) in done:
                continue
            d = r["run_dir"].rstrip("/\\")
            s = check(d, draws=a.draws, n=1000)
            w.writerow({"study": r["study"], "config_id": r["config_id"], "data_seed": r["data_seed"], "member": r["member"],
                        "fresh_pde": s["fresh_point_pde_loss"]["mean"], "train_pde": s["train_pde_loss"], "fresh_pde_ratio": s["fresh_over_train"],
                        "lambda_err_pct": s["Lambda"]["error_pct"], "Ea_err_pct": s["Ea"]["error_pct"], "worst_unseen_field_pct": s["fields_worst_unseen_pct"]})
            fh.flush()
            print(r["data_seed"], r["member"], s["fresh_over_train"], flush=True)


if __name__ == "__main__":
    main()
