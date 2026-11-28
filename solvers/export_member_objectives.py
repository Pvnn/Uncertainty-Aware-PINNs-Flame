"""Export, per ensemble member of the grids, the final training objective (and, for Case 3, the fresh-point objective kept by the guard).

    python solvers/export_member_objectives.py

Reads data/records/case1_grid/*.csv and case3_grid/*.csv and the member summary.json files they point to; writes
data/records/member_objectives.csv with one row per member:
    study, config_id, data_seed, member, train_objective, fresh_objective, fresh_over_train, guard_stopped_at
train_objective = final training loss (weighted sum of all terms) of the member; fresh_objective = objective on 1,000 points that are not
training points at the best state of the L-BFGS phase (Case 3 only, from the fresh-point guard; empty for Case 1);
fresh_over_train = fresh_objective / train_objective. The ratio of the PDE terms alone (plan 3.6 `fresh_pde_ratio`) needs the checkpoints:
solvers/generalization.py.
"""
import csv
import glob
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    rows = []
    for f in sorted(glob.glob(os.path.join(ROOT, "data", "records", "case[13]_grid", "*.csv"))):
        with open(f, newline="") as fh:
            recs = list(csv.DictReader(fh))
        missing = 0
        for r in recs:
            d = r["run_dir"] if os.path.isabs(r["run_dir"]) else os.path.join(ROOT, r["run_dir"])
            try:
                with open(os.path.join(d, "summary.json")) as sh:
                    s = json.load(sh)
            except OSError:
                missing += 1
                continue
            train = None
            for k in ("lbfgs", "adam"):
                v = s.get(k)
                if v and v.get("loss_train") is not None:
                    train = float(v["loss_train"])
                    break
            g = s.get("fresh_guard") or {}
            fresh = g.get("best_validation")
            rows.append({"study": r["study"], "config_id": r["config_id"], "data_seed": r["data_seed"], "member": r["member"],
                         "train_objective": "" if train is None else train, "fresh_objective": "" if fresh is None else fresh,
                         "fresh_over_train": "" if (train in (None, 0) or fresh is None) else fresh / train,
                         "guard_stopped_at": "" if g.get("stopped_at") is None else g["stopped_at"]})
        print(os.path.basename(f), len(recs), "members;", missing, "summaries missing")
    out = os.path.join(ROOT, "data", "records", "member_objectives.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print("wrote", out, len(rows), "rows")


if __name__ == "__main__":
    main()
