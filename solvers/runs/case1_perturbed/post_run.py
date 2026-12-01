"""Merge the per-worker record parts of the fresh-seed and perturbed-parameter runs, then run the held-out coverage tests.

    python solvers/runs/case1_perturbed/post_run.py        (project environment, repo root)

Writes data/records/case1_fresh/<config>.csv and data/records/case1_perturbed/<config>.csv, and the text of both coverage tests to
solvers/runs/case1_perturbed/post_run_output.txt.
"""
import csv
import glob
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
PY = sys.executable


def merge(parts_glob, out_dir):
    groups = {}
    for f in sorted(glob.glob(parts_glob)):
        groups.setdefault(os.path.basename(f), []).append(f)
    os.makedirs(out_dir, exist_ok=True)
    for name, files in groups.items():
        rows, header = [], None
        for f in files:
            with open(f, newline="") as fh:
                r = csv.DictReader(fh)
                header = header or r.fieldnames
                rows += list(r)
        seen, keep = set(), []
        for r in rows:
            k = (r["data_seed"], r["member"])
            if k not in seen:
                seen.add(k)
                keep.append(r)
        keep.sort(key=lambda r: (int(r["data_seed"]), int(r["member"])))
        with open(os.path.join(out_dir, name), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=header, lineterminator="\n")
            w.writeheader()
            w.writerows(keep)
        print(name, len(keep), "members,", len({r["data_seed"] for r in keep}), "cases", flush=True)


def run(args):
    p = subprocess.run([PY] + args, cwd=ROOT, capture_output=True, text=True)
    return p.stdout + p.stderr


def main():
    rec = os.path.join(ROOT, "data", "records")
    merge(os.path.join(rec, "_fresh_parts", "*", "case1_fresh", "*.csv"), os.path.join(rec, "case1_fresh"))
    merge(os.path.join(rec, "_perturbed_parts", "*", "case1_perturbed", "*.csv"), os.path.join(rec, "case1_perturbed"))
    out = []
    out.append("=== fresh seeds 41-60 (calibration on cases 1-40) ===\n" + run(["solvers/split_coverage.py", "--fresh"]))
    out.append("=== perturbed parameters (calibration at theta0) ===\n" + run(["solvers/perturbed_coverage.py"]))
    text = "\n".join(out)
    with open(os.path.join(ROOT, "solvers", "runs", "case1_perturbed", "post_run_output.txt"), "w", encoding="utf8") as fh:
        fh.write(text)
    print(text)


if __name__ == "__main__":
    main()
