"""Observation hook for fast_pinn (Case 1): train on a Module 1 dataset file (data/noisy/case1/*.npz) instead of the built-in
noise. Format: one .npz per (noise type, level, N_obs); 1-D arrays x, idx, T, T_clean, sigma_T, u, u_clean, sigma_u and a JSON
string ``meta`` (see data_generation/README.md on branch phase2/gopika).

Only the observation points and values change (the last OC_T / OC_u constraints of the Case), so a run with this hook and a run
with Phase 1's own noise are directly comparable. ``clean=True`` uses the noise-free values at the same sensors, which separates
the effect of the noise from the effect of the sensor layout.

CLI:  python solvers/noisy_data.py --file data/noisy/case1/case1_gaussian_n05_obs25.npz [--clean] --out-root solvers/runs/x
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def load(path, clean=False):
    d = np.load(path)
    meta = json.loads(str(d["meta"]))
    fields = {f: (d[f + "_clean"] if clean else d[f]) for f in meta["observed_fields"]}
    return d["x"], fields, meta


def _like(old, new):
    """``new`` as the same kind of array as ``old`` (DeepXDE's PyTorch backend keeps tensors, others ndarrays)."""
    import torch
    if isinstance(old, torch.Tensor):
        return torch.as_tensor(new, dtype=old.dtype, device=old.device)
    return np.asarray(new, dtype=old.dtype)


def make_hook(path, clean=False):
    def hook(case, args):
        x, fields, meta = load(path, clean)
        ocs = case.icbcocs
        names = case.names["ICBCOCs"]
        for f, oc_name in (("T", "OC_T"), ("u", "OC_u")):
            if f in fields and oc_name in names:
                oc = ocs[len(ocs) - len(names) + names.index(oc_name)] if len(ocs) >= len(names) else ocs[names.index(oc_name)]
                oc.points = _like(oc.points, x[:, None])
                oc.values = _like(oc.values, fields[f][:, None])
        case.n_ob = len(x)
        print(f"[noisy_data] {os.path.basename(path)} ({'clean' if clean else 'noisy'}): {len(x)} sensors, "
              f"observed {list(fields)}, noise {meta['noise_type']} {meta['noise_level']}", flush=True)
    return hook


def main():
    from solvers.fast_pinn import FastPinnConfig, run
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True)
    ap.add_argument("--clean", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-iter", type=int, default=30000)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    tag = a.tag or (os.path.splitext(os.path.basename(a.file))[0] + ("_clean" if a.clean else ""))
    cfg = FastPinnConfig(case="case1", engine="orig", optimizer="adam", seed=a.seed, out_root=a.out_root, tag=tag,
                         n_iter=a.n_iter, observation_hook=make_hook(a.file, a.clean))
    s = run(cfg)
    print(json.dumps({k: s[k] for k in ("run_dir", "inferred_params", "total_wall_s")}, indent=2))


if __name__ == "__main__":
    main()
