"""Build the Case 1 noisy dataset library and its manifest (Module 1).

Run from the repo root:
    python -m data_generation.build_library              # all 32 files + manifest.csv
    python -m data_generation.build_library --sample     # 3 sample files only
    python -m data_generation.build_library --verify     # regenerate every file from the manifest and compare

One .npz per (noise type, noise level, N_obs). Each file is self-describing and
loads with plain numpy:
    d = np.load("data/noisy/case1/case1_gaussian_n05_obs25.npz")
    d["x"], d["T"], d["u"]                # noisy observations at the sensors
    d["T_clean"], d["sigma_T"], d["idx"]  # truth, per-point noise std, grid indices
    json.loads(str(d["meta"]))            # settings, seeds, true parameters
"""
import argparse
import csv
import hashlib
import json
import os

import numpy as np

from .noise_models import NOISE_LEVELS, NOISE_TYPES, DEFAULT_GAMMA, add_noise, noise_std
from .sensor_grids import N_OBS_LEVELS, DEFAULT_UNIFORM_FRAC, mask_seed, sensor_mask

CASE1_REF = "freely_prop_simple/ref_solution/results/p1.00_T298_phi0.46/data"
CASE1_TRUE = {"lam": 2.6e-2, "Ea": 1.214172e5}  # constants in ref_free_simple.py / case_free_simple.py
DEFAULT_OBSERVED = ("T", "u")       # what the Case 1 inverse script observes
DEFAULT_HIDDEN = ("OH", "O", "H")   # partial observability: never in the data, even if the reference has them
OUT_DIR = "data/noisy"
SUBDIR = "case1"
MANIFEST_COLS = ["file", "case", "noise_type", "noise_level", "n_obs", "noise_seed", "mask_seed",
                 "gamma", "uniform_frac", "observed_fields", "hidden_fields", "reference", "data_sha256"]
SAMPLE_SET = [("gaussian", 0.05, 25), ("gaussian", 0.10, 10), ("laplace", 0.05, 25)]


def noise_seed(noise_type, level, n_obs):
    """Fixed, unique seed per file, e.g. gaussian 5 % N_obs 25 -> 20255."""
    return 20000 + 1000 * NOISE_TYPES.index(noise_type) + 10 * int(n_obs) + int(round(level * 100))


def file_name(noise_type, level, n_obs, hidden_tag=""):
    return f"case1_{noise_type}_n{int(round(level * 100)):02d}_obs{n_obs}{hidden_tag}.npz"


def load_reference(ref_dir):
    ref = {}
    for f in sorted(os.listdir(ref_dir)):
        if f.endswith(".npy"):
            ref[f[:-4]] = np.load(os.path.join(ref_dir, f))
    return ref


def content_hash(arrays):
    """sha256 over the arrays (name, dtype, shape, bytes) in sorted key order."""
    h = hashlib.sha256()
    for k in sorted(arrays):
        a = np.ascontiguousarray(arrays[k])
        h.update(k.encode()); h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()


def make_dataset(ref, noise_type, level, n_obs, observed=DEFAULT_OBSERVED, hidden=DEFAULT_HIDDEN,
                 gamma=DEFAULT_GAMMA, uniform_frac=DEFAULT_UNIFORM_FRAC, seed=None):
    """Arrays for one dataset. Hidden fields are dropped before any noise is drawn."""
    x, T = ref["x"], ref["T"]
    fields = [f for f in observed if f not in hidden]
    missing = [f for f in fields if f not in ref]
    if missing:
        raise KeyError(f"fields {missing} not in the reference profiles")
    if not fields:
        raise ValueError("every observed field is hidden")

    m_seed = mask_seed(n_obs)
    idx = sensor_mask(x, T, n_obs, seed=m_seed, uniform_frac=uniform_frac)
    n_seed = noise_seed(noise_type, level, n_obs) if seed is None else seed

    out = {"x": x[idx], "idx": idx}
    rng_seeds = np.random.SeedSequence(n_seed).spawn(len(fields))  # independent stream per field
    for f, ss in zip(fields, rng_seeds):
        sigma, _, _ = noise_std(x, T, ref[f], level, gamma)
        out[f + "_clean"] = ref[f][idx]
        out["sigma_" + f] = sigma[idx]
        out[f] = add_noise(ref[f][idx], sigma[idx], noise_type, ss)
    settings = {"case": "case1_p1.00_T298_phi0.46", "noise_type": noise_type, "noise_level": level,
                "n_obs": int(n_obs), "noise_seed": int(n_seed), "mask_seed": int(m_seed),
                "gamma": gamma, "uniform_frac": uniform_frac,
                "observed_fields": fields, "hidden_fields": list(hidden)}
    return out, settings


def save_dataset(path, arrays, settings, true_params, reference):
    meta = dict(settings, true_params=true_params, reference=reference,
                data_sha256=content_hash(arrays),
                noise_model="sigma(x) = level*|f(x)| + alpha*|dT/dx|, alpha = gamma*level*mean(|f|)/max|dT/dx|")
    np.savez(path, meta=np.array(json.dumps(meta)), **arrays)
    return meta


def build(out_dir=OUT_DIR, ref_dir=CASE1_REF, combos=None, hidden=DEFAULT_HIDDEN, observed=DEFAULT_OBSERVED):
    ref = load_reference(ref_dir)
    true_params = dict(CASE1_TRUE, sL=float(ref["sL"]))
    combos = combos or [(t, l, n) for t in NOISE_TYPES for l in NOISE_LEVELS for n in N_OBS_LEVELS]
    hidden_tag = "" if set(observed) - set(hidden) == set(DEFAULT_OBSERVED) else \
        "_obs-" + "-".join(f for f in observed if f not in hidden)
    os.makedirs(os.path.join(out_dir, SUBDIR), exist_ok=True)

    rows = []
    for t, l, n in combos:
        rel = f"{SUBDIR}/{file_name(t, l, n, hidden_tag)}"
        arrays, settings = make_dataset(ref, t, l, n, observed, hidden)
        meta = save_dataset(os.path.join(out_dir, rel), arrays, settings, true_params, ref_dir)
        rows.append({"file": rel, **{k: settings[k] for k in MANIFEST_COLS if k in settings},
                     "observed_fields": "|".join(settings["observed_fields"]),
                     "hidden_fields": "|".join(settings["hidden_fields"]),
                     "reference": ref_dir, "data_sha256": meta["data_sha256"]})
    manifest = os.path.join(out_dir, "manifest.csv")
    with open(manifest, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=MANIFEST_COLS, lineterminator="\n")
        w.writeheader(); w.writerows(rows)
    return rows


def verify(out_dir=OUT_DIR):
    """Regenerate each file from its manifest row; compare against the file on disk."""
    with open(os.path.join(out_dir, "manifest.csv")) as fh:
        rows = list(csv.DictReader(fh))
    refs, bad = {}, []
    for r in rows:
        ref = refs.setdefault(r["reference"], load_reference(r["reference"]))
        arrays, _ = make_dataset(ref, r["noise_type"], float(r["noise_level"]), int(r["n_obs"]),
                                 observed=tuple(r["observed_fields"].split("|")),
                                 hidden=tuple(h for h in r["hidden_fields"].split("|") if h),
                                 gamma=float(r["gamma"]), uniform_frac=float(r["uniform_frac"]),
                                 seed=int(r["noise_seed"]))
        on_disk = np.load(os.path.join(out_dir, r["file"]))
        same = content_hash(arrays) == r["data_sha256"] and all(
            np.array_equal(arrays[k], on_disk[k]) for k in arrays) and set(arrays) == set(on_disk.files) - {"meta"}
        if not same:
            bad.append(r["file"])
    return len(rows), bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=OUT_DIR)
    ap.add_argument("--sample", action="store_true", help="only the 3 sample files")
    ap.add_argument("--verify", action="store_true", help="regenerate from manifest.csv and compare")
    ap.add_argument("--observe", nargs="+", default=list(DEFAULT_OBSERVED), help="fields to observe")
    ap.add_argument("--hide", nargs="*", default=[],
                    help="extra fields to hide, on top of OH, O, H (e.g. --hide u for T-only data)")
    a = ap.parse_args()
    if a.verify:
        n, bad = verify(a.out)
        print(f"verified {n} files: " + ("all identical" if not bad else f"MISMATCH in {bad}"))
        raise SystemExit(1 if bad else 0)
    rows = build(a.out, combos=SAMPLE_SET if a.sample else None, hidden=DEFAULT_HIDDEN + tuple(a.hide), observed=tuple(a.observe))
    print(f"wrote {len(rows)} files + {os.path.join(a.out, 'manifest.csv')}")


if __name__ == "__main__":
    main()
