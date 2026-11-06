"""
Shared evaluation / logging harness for the FlamePINN-1D reproduction.

One file, numpy + matplotlib only (torch only inside the checkpoint helpers).
Works on the existing run-folder layout:

    <run_dir>/
        metrics.txt
        parameters_history.csv     epoch,sL[,lambda,Ea ...]
        losses_history.csv         epoch,<loss terms>
        data/<field>_1D_predicted.npy, <field>_1D_reference.npy
        models/<tag>-<step>.pt

Command line (from the repo root, venv active):
    python utils\\harness.py <run_dir> [--true sL=0.28021] [--no-plots]
"""
import argparse
import csv
import glob
import json
import os
import re

import numpy as np
try:
    from utils.seed import set_seed
except ImportError:
    try:
        from seed import set_seed
    except ImportError:
        set_seed = None

FIELDS = ["T", "Y_O2", "Y_H2O", "Y_CH4", "Y_CO2", "Y_N2", "u", "rho"]


# --------------------------------------------------------------------------
# 1. Metrics (same formulas as utils/metric_funcs.py, but numpy-only)
# --------------------------------------------------------------------------
def rel_l2(pred, ref):
    pred, ref = np.asarray(pred, float).ravel(), np.asarray(ref, float).ravel()
    return float(np.linalg.norm(pred - ref) / np.linalg.norm(ref))


def rel_l1(pred, ref):
    pred, ref = np.asarray(pred, float).ravel(), np.asarray(ref, float).ravel()
    return float(np.linalg.norm(pred - ref, 1) / np.linalg.norm(ref, 1))


def max_abs_err(pred, ref):
    pred, ref = np.asarray(pred, float).ravel(), np.asarray(ref, float).ravel()
    return float(np.max(np.abs(pred - ref)))


def param_error_pct(inferred, true):
    """Signed percent error: (inferred - true) / |true| * 100."""
    return float((inferred - true) / abs(true) * 100.0)


def evaluate_fields(pred, ref):
    """pred, ref: dict name -> array. Returns dict name -> metrics (percent)."""
    out = {}
    for k in pred:
        if k in ref:
            out[k] = {
                "l2_pct": 100 * rel_l2(pred[k], ref[k]),
                "l1_pct": 100 * rel_l1(pred[k], ref[k]),
                "max_abs": max_abs_err(pred[k], ref[k]),
            }
    return out


def evaluate_params(inferred, true):
    """inferred, true: dict name -> float. Returns dict name -> metrics."""
    return {
        k: {"inferred": float(inferred[k]), "true": float(true[k]),
            "err_pct": param_error_pct(inferred[k], true[k])}
        for k in true if k in inferred
    }


# --------------------------------------------------------------------------
# 2. Reading a run folder
# --------------------------------------------------------------------------
def load_fields(run_dir, fields=None):
    """Load every <name>_1D_predicted.npy / _reference.npy pair found in <run_dir>/data.
    Names in FIELDS come first, in that order; any other names follow alphabetically."""
    data_dir = os.path.join(run_dir, "data")
    suffix = "_1D_predicted.npy"
    found = sorted(os.path.basename(p)[:-len(suffix)]
                   for p in glob.glob(os.path.join(data_dir, "*" + suffix)))
    if fields is None:
        fields = [f for f in FIELDS if f in found] + [f for f in found if f not in FIELDS]
    pred, ref = {}, {}
    for f in fields:
        p = os.path.join(data_dir, f"{f}_1D_predicted.npy")
        r = os.path.join(data_dir, f"{f}_1D_reference.npy")
        if os.path.exists(p) and os.path.exists(r):
            pred[f], ref[f] = np.load(p), np.load(r)
    return pred, ref

def read_history(path):
    """Read parameters_history.csv or losses_history.csv -> (names, array)."""
    with open(path, newline="") as fh:
        rows = list(csv.reader(fh))
    if not rows:
        return [], np.empty((0, 0))
    names = rows[0]
    data_rows = []
    for r in rows[1:]:
        if r:
            try:
                data_rows.append([float(x) for x in r])
            except ValueError:
                continue
    if not data_rows:
        return names, np.empty((0, len(names)))
    min_len = min(len(r) for r in data_rows)
    data = np.array([r[:min_len] for r in data_rows], dtype=float)
    return names, data


def last_params(run_dir):
    """Final inferred parameters = last row of parameters_history.csv."""
    names, data = read_history(os.path.join(run_dir, "parameters_history.csv"))
    if data.size == 0:
        return {}
    n_params = min(len(names) - 1, data.shape[1] - 1)
    return {names[i + 1]: float(data[-1, i + 1]) for i in range(n_params)}


def parse_metrics_txt(path, key="l2 relative error"):
    """Parse the per-field line of a metrics.txt written by main_*.py (percent)."""
    fields, vals = None, None
    with open(path) as fh:
        for line in fh:
            if line.startswith("field variables:"):
                fields = [s.strip() for s in line.split(":", 1)[1].split(",")]
            elif line.startswith(key + ":"):
                vals = [float(s.strip().rstrip("%")) for s in
                        line.split(":", 1)[1].split(",")]
    return dict(zip(fields, vals)) if fields and vals else {}


# --------------------------------------------------------------------------
# 3. Parameter-history logger (writes the same format VariableSaver does)
# --------------------------------------------------------------------------
class ParamHistoryLogger:
    """
    log = ParamHistoryLogger(["sL"])
    log.log(epoch, {"sL": 0.57})        # call every N steps
    log.save(os.path.join(run_dir, "parameters_history.csv"))
    """

    def __init__(self, names):
        self.names, self.rows = list(names), []

    def log(self, epoch, values):
        self.rows.append([epoch] + [float(values[n]) for n in self.names])

    def save(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["epoch"] + self.names)
            for r in self.rows:
                w.writerow([f"{r[0]:.4e}"] + [f"{v:.4e}" for v in r[1:]])


# --------------------------------------------------------------------------
# 4. Checkpoint convention:  <run_dir>/models/<tag>-<step>.pt
# --------------------------------------------------------------------------
def checkpoint_path(run_dir, tag, step):
    return os.path.join(run_dir, "models", f"{tag}-{step}.pt")


def save_checkpoint(run_dir, tag, step, model, optimizer=None, extra=None):
    import torch
    path = checkpoint_path(run_dir, tag, step)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        "step": step,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "extra": extra or {},
    }, path)
    return path


def load_checkpoint(path, model, optimizer=None, map_location="cpu"):
    """Accepts this harness's files and DeepXDE's (model_state_dict) files."""
    import torch
    ck = torch.load(path, map_location=map_location)
    model.load_state_dict(ck.get("model", ck.get("model_state_dict")))
    opt_sd = ck.get("optimizer", ck.get("optimizer_state_dict"))
    if optimizer is not None and opt_sd is not None:
        optimizer.load_state_dict(opt_sd)
    return ck


def latest_checkpoint(run_dir, tag=None):
    pat = os.path.join(run_dir, "models", f"{tag or '*'}-*.pt")
    best, best_step = None, -1
    for p in glob.glob(pat):
        m = re.search(r"-(\d+)\.pt$", p)
        if m and int(m.group(1)) > best_step:
            best, best_step = p, int(m.group(1))
    return best


# --------------------------------------------------------------------------
# 5. Plots (matplotlib, no display needed)
# --------------------------------------------------------------------------
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_fields(run_dir, out_dir):
    plt = _plt()
    pred, ref = load_fields(run_dir)
    if not pred:
        return None
    n = len(pred)
    fig, axs = plt.subplots(2, (n + 1) // 2, figsize=(3.2 * ((n + 1) // 2), 5.5))
    for ax, k in zip(np.ravel(axs), pred):
        ax.plot(np.ravel(ref[k]), "k-", lw=2, label="reference")
        ax.plot(np.ravel(pred[k]), "r--", lw=1.2, label="predicted")
        ax.set_title(k)
        ax.set_xlabel("grid index")
    np.ravel(axs)[0].legend()
    fig.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "fields_pred_vs_ref.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_params(run_dir, out_dir, true=None):
    plt = _plt()
    p = os.path.join(run_dir, "parameters_history.csv")
    if not os.path.exists(p):
        return None
    names, data = read_history(p)
    if data.size == 0:
        return None
    n_params = min(len(names) - 1, data.shape[1] - 1)
    if n_params <= 0:
        return None
    fig, axs = plt.subplots(1, n_params, figsize=(4.5 * n_params, 3.5), squeeze=False)
    for i in range(n_params):
        ax = axs[0][i]
        n = names[i + 1]
        ax.plot(data[:, 0], data[:, i + 1], "b-", label="inferred")
        if true and n in true:
            ax.axhline(true[n], color="k", ls="--", label="true")
        ax.set_title(n)
        ax.set_xlabel("epoch")
        ax.legend()
    fig.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "parameter_history.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_losses(run_dir, out_dir):
    plt = _plt()
    p = os.path.join(run_dir, "losses_history.csv")
    if not os.path.exists(p):
        return None
    names, data = read_history(p)
    if data.size == 0 or data.shape[1] < 2:
        return None
    fig, ax = plt.subplots(figsize=(7, 4))
    n_curves = min(len(names) - 1, data.shape[1] - 1)
    for i in range(n_curves):
        n = names[i + 1]
        ax.semilogy(data[:, 0], np.maximum(data[:, i + 1], 1e-16), lw=0.8, label=n)
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss term")
    ax.legend(ncol=3, fontsize=6)
    fig.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "loss_history.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------
# 6. One call: evaluate a run folder
# --------------------------------------------------------------------------
def evaluate_run(run_dir, true_params=None, plots=True):
    summary = {"run_dir": run_dir}
    pred, ref = load_fields(run_dir)
    if pred:
        summary["fields"] = evaluate_fields(pred, ref)
    if os.path.exists(os.path.join(run_dir, "parameters_history.csv")):
        inferred = last_params(run_dir)
        summary["inferred_params"] = inferred
        if true_params:
            summary["params"] = evaluate_params(inferred, true_params)
    mt = os.path.join(run_dir, "metrics.txt")
    if os.path.exists(mt) and "fields" in summary:
        logged = parse_metrics_txt(mt)
        summary["match_metrics_txt"] = {
            k: {"harness_l2_pct": summary["fields"][k]["l2_pct"],
                "metrics_txt_l2_pct": logged[k]}
            for k in summary["fields"] if k in logged
        }
    with open(os.path.join(run_dir, "eval_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    if plots:
        out = os.path.join(run_dir, "harness_pics")
        plot_fields(run_dir, out)
        plot_params(run_dir, out, true_params)
        plot_losses(run_dir, out)
    return summary


def _print(summary):
    print("Run:", summary["run_dir"])
    if "fields" in summary:
        print(f"\n{'field':<8}{'L2 %':>10}{'L1 %':>10}{'metrics.txt L2 %':>20}")
        mm = summary.get("match_metrics_txt", {})
        for k, v in summary["fields"].items():
            ref = f"{mm[k]['metrics_txt_l2_pct']:.4f}" if k in mm else "-"
            print(f"{k:<8}{v['l2_pct']:>10.4f}{v['l1_pct']:>10.4f}{ref:>20}")
    if "params" in summary:
        print(f"\n{'param':<8}{'true':>12}{'inferred':>12}{'err %':>10}")
        for k, v in summary["params"].items():
            print(f"{k:<8}{v['true']:>12.5g}{v['inferred']:>12.5g}{v['err_pct']:>10.4f}")
    elif "inferred_params" in summary:
        print("\ninferred (no --true given):", summary["inferred_params"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--true", nargs="*", default=[],
                    help="true parameter values, e.g. sL=0.28021 Ea=1.2e5")
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args()
    true = {k: float(v) for k, v in (s.split("=") for s in a.true)}
    _print(evaluate_run(a.run_dir, true or None, plots=not a.no_plots))