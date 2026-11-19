"""Build the noisy dataset library and its manifest (Module 1).

Run from the repo root:
    python -m data_generation.build_library                 # Case 1 (32 files) + Case 3 (24 files) + manifest.csv
    python -m data_generation.build_library --case case3    # one case only (manifest keeps the other case's rows)
    python -m data_generation.build_library --sample        # 3 Case 1 sample files only
    python -m data_generation.build_library --verify        # regenerate every file from the manifest and compare

One .npz per (case, noise type, noise level, N_obs). Each file is self-describing
and loads with plain numpy, or with `load_dataset` below:
    d = np.load("data/noisy/case1/case1_gaussian_n05_obs25.npz")
    d["x"], d["T"], d["u"]                # noisy observations at the sensors, shape (N_obs,)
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

DEFAULT_HIDDEN = ("OH", "O", "H")   # partial observability: never in the data, even if the reference has them
OUT_DIR = "data/noisy"

# Per-case settings. Case 1 settings are frozen: changing them would change the published files.
CASES = {
    "case1": dict(
        label="case1_p1.00_T298_phi0.46",
        ref="freely_prop_simple/ref_solution/results/p1.00_T298_phi0.46/data",
        species=None,
        observed=("T", "u"),                          # what the Case 1 inverse script observes
        true={"lam": 2.6e-2, "Ea": 1.214172e5},       # constants in ref_free_simple.py; sL read from the reference
        true_from_ref={"sL": "sL"},
        n_obs_levels=N_OBS_LEVELS,                    # 10, 15, 25, 50
        floor_frac=0.0,                               # T and u never approach zero
        mask_seed_base=1000, noise_seed_base=20000),
    "case3": dict(
        label="case3_p1.00_phi0.80",
        ref="counterflow_prem/ref_solution/results/1S_CH4_MP1/p1.00_phi0.80/data",
        species=("O2", "H2O", "CH4", "CO2", "N2"),    # column order of Ys.npy (mechanism order)
        observed=("u", "V", "T", "Y_O2", "Y_H2O", "Y_CH4", "Y_CO2", "Y_N2"),
        true={"Ea": 8.368e7},                         # Cantera units (J/kmol), as used by main_ctf_pre_inv.py
        true_from_ref={"pCurv": "pCurv"},             # Lambda = -13646.1
        n_obs_levels=(16, 25, 50),
        floor_frac=0.05,                              # species, u (stagnation point) and V (edges) cross or touch zero
        mask_seed_base=3000, noise_seed_base=30000),
}
LABEL_TO_CASE = {c["label"]: k for k, c in CASES.items()}
MANIFEST_COLS = ["file", "case", "noise_type", "noise_level", "n_obs", "noise_seed", "mask_seed",
                 "gamma", "floor_frac", "uniform_frac", "observed_fields", "hidden_fields", "reference", "data_sha256"]
SAMPLE_SET = [("gaussian", 0.05, 25), ("gaussian", 0.10, 10), ("laplace", 0.05, 25)]


def noise_seed(noise_type, level, n_obs, base=20000):
    """Fixed, unique seed per file, e.g. Case 1 gaussian 5 % N_obs 25 -> 20255."""
    return base + 1000 * NOISE_TYPES.index(noise_type) + 10 * int(n_obs) + int(round(level * 100))


def file_name(case, noise_type, level, n_obs, hidden_tag=""):
    return f"{case}_{noise_type}_n{int(round(level * 100)):02d}_obs{n_obs}{hidden_tag}.npz"


def load_reference(ref_dir, species=None):
    """All .npy profiles in ref_dir; a (n, n_species) Ys.npy is split into Y_<name> fields."""
    ref = {}
    for f in sorted(os.listdir(ref_dir)):
        if f.endswith(".npy"):
            ref[f[:-4]] = np.load(os.path.join(ref_dir, f))
    if species and "Ys" in ref:
        Ys = ref.pop("Ys")
        Ys = Ys if Ys.shape[1] == len(species) else Ys.T
        for k, name in enumerate(species):
            ref["Y_" + name] = np.ascontiguousarray(Ys[:, k])
    return ref


def content_hash(arrays):
    """sha256 over the arrays (name, dtype, shape, bytes) in sorted key order."""
    h = hashlib.sha256()
    for k in sorted(arrays):
        a = np.ascontiguousarray(arrays[k])
        h.update(k.encode()); h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()


def make_dataset(ref, noise_type, level, n_obs, observed=CASES["case1"]["observed"], hidden=DEFAULT_HIDDEN,
                 gamma=DEFAULT_GAMMA, uniform_frac=DEFAULT_UNIFORM_FRAC, seed=None, m_seed=None,
                 floor_frac=0.0, label=CASES["case1"]["label"]):
    """Arrays for one dataset. Hidden fields are dropped before any noise is drawn."""
    x, T = ref["x"], ref["T"]
    fields = [f for f in observed if f not in hidden]
    missing = [f for f in fields if f not in ref]
    if missing:
        raise KeyError(f"fields {missing} not in the reference profiles")
    if not fields:
        raise ValueError("every observed field is hidden")

    m_seed = mask_seed(n_obs) if m_seed is None else m_seed
    idx = sensor_mask(x, T, n_obs, seed=m_seed, uniform_frac=uniform_frac)
    n_seed = noise_seed(noise_type, level, n_obs) if seed is None else seed

    out = {"x": x[idx], "idx": idx}
    rng_seeds = np.random.SeedSequence(n_seed).spawn(len(fields))  # independent stream per field
    for f, ss in zip(fields, rng_seeds):
        sigma, _, _ = noise_std(x, T, ref[f], level, gamma, floor_frac)
        out[f + "_clean"] = ref[f][idx]
        out["sigma_" + f] = sigma[idx]
        out[f] = add_noise(ref[f][idx], sigma[idx], noise_type, ss)
    settings = {"case": label, "noise_type": noise_type, "noise_level": level,
                "n_obs": int(n_obs), "noise_seed": int(n_seed), "mask_seed": int(m_seed),
                "gamma": gamma, "floor_frac": floor_frac, "uniform_frac": uniform_frac,
                "observed_fields": fields, "hidden_fields": list(hidden)}
    return out, settings


def save_dataset(path, arrays, settings, true_params, reference):
    model = "sigma(x) = level*|f(x)| + alpha*|dT/dx|, alpha = gamma*level*mean(|f|)/max|dT/dx|"
    if settings.get("floor_frac", 0.0) > 0:
        model = model.replace("level*|f(x)|", "level*max(|f(x)|, floor_frac*max|f|)")
    meta = dict(settings, true_params=true_params, reference=reference,
                data_sha256=content_hash(arrays), noise_model=model)
    np.savez(path, meta=np.array(json.dumps(meta)), **arrays)
    return meta


def load_dataset(path):
    """Read one library file. Returns a dict:
    x, idx (N_obs,); fields / clean / sigma: {name: (N_obs,)}; meta: settings incl. true_params."""
    d = np.load(path)
    meta = json.loads(str(d["meta"]))
    names = meta["observed_fields"]
    return {"x": d["x"], "idx": d["idx"], "meta": meta,
            "fields": {f: d[f] for f in names},
            "clean": {f: d[f + "_clean"] for f in names},
            "sigma": {f: d["sigma_" + f] for f in names}}


def _read_manifest(out_dir):
    path = os.path.join(out_dir, "manifest.csv")
    if not os.path.exists(path):
        return []
    with open(path) as fh:
        return list(csv.DictReader(fh))


def build(out_dir=OUT_DIR, case="case1", ref_dir=None, combos=None, hidden=DEFAULT_HIDDEN, observed=None):
    """Write one case's files; rows of other cases already in the manifest are kept."""
    cfg = CASES[case]
    ref_dir = ref_dir or cfg["ref"]
    observed = tuple(observed or cfg["observed"])
    ref = load_reference(ref_dir, cfg["species"])
    true_params = dict(cfg["true"], **{k: float(ref[v]) for k, v in cfg["true_from_ref"].items() if v in ref})
    combos = combos or [(t, l, n) for t in NOISE_TYPES for l in NOISE_LEVELS for n in cfg["n_obs_levels"]]
    hidden_tag = "" if set(observed) - set(hidden) == set(cfg["observed"]) else \
        "_obs-" + "-".join(f for f in observed if f not in hidden)
    os.makedirs(os.path.join(out_dir, case), exist_ok=True)

    rows = []
    for t, l, n in combos:
        rel = f"{case}/{file_name(case, t, l, n, hidden_tag)}"
        arrays, settings = make_dataset(
            ref, t, l, n, observed, hidden, seed=noise_seed(t, l, n, cfg["noise_seed_base"]),
            m_seed=cfg["mask_seed_base"] + n, floor_frac=cfg["floor_frac"], label=cfg["label"])
        meta = save_dataset(os.path.join(out_dir, rel), arrays, settings, true_params, ref_dir)
        rows.append({**{k: settings[k] for k in MANIFEST_COLS if k in settings}, "file": rel,
                     "observed_fields": "|".join(settings["observed_fields"]),
                     "hidden_fields": "|".join(settings["hidden_fields"]),
                     "reference": ref_dir, "data_sha256": meta["data_sha256"]})

    kept = [r for r in _read_manifest(out_dir) if r["case"] != cfg["label"]]
    for r in kept:
        r.setdefault("floor_frac", "0.0")
        if not r.get("floor_frac"):
            r["floor_frac"] = "0.0"
    all_rows = sorted(kept + rows, key=lambda r: r["file"])
    with open(os.path.join(out_dir, "manifest.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=MANIFEST_COLS, lineterminator="\n", extrasaction="ignore")
        w.writeheader(); w.writerows(all_rows)
    return rows


ROUNDING_RTOL = 1e-12   # allowed difference between operating systems (last-digit libm differences in log/exp)


def _max_rel_diff(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300))) if a.size else 0.0


def verify(out_dir=OUT_DIR, details=None):
    """Regenerate each file from its manifest row; compare against the file on disk.

    A file passes if it is bit-identical (same sha256), or if every array has the same keys,
    shapes and integer indices and the floats differ by at most ROUNDING_RTOL (relative).
    The second case happens across operating systems: numpy draws Laplace noise through log(),
    and Windows and Linux maths libraries can differ in the last bit for a few inputs.
    `details`, if given a dict, receives {file: "identical" | "rounding <max rel diff>" | "MISMATCH <...>"}.
    """
    rows = _read_manifest(out_dir)
    refs, bad = {}, []
    details = {} if details is None else details
    for r in rows:
        cfg = CASES.get(LABEL_TO_CASE.get(r["case"], "case1"))
        key = (r["reference"], cfg["species"])
        ref = refs.setdefault(key, load_reference(r["reference"], cfg["species"]))
        arrays, _ = make_dataset(ref, r["noise_type"], float(r["noise_level"]), int(r["n_obs"]),
                                 observed=tuple(r["observed_fields"].split("|")),
                                 hidden=tuple(h for h in r["hidden_fields"].split("|") if h),
                                 gamma=float(r["gamma"]), uniform_frac=float(r["uniform_frac"]),
                                 seed=int(r["noise_seed"]), m_seed=int(r["mask_seed"]),
                                 floor_frac=float(r.get("floor_frac") or 0.0), label=r["case"])
        on_disk = np.load(os.path.join(out_dir, r["file"]))
        disk = {k: on_disk[k] for k in on_disk.files if k != "meta"}
        if content_hash(disk) != r["data_sha256"]:
            details[r["file"]] = "MISMATCH: file changed since the manifest was written"
        elif set(arrays) != set(disk) or any(arrays[k].shape != disk[k].shape for k in arrays):
            details[r["file"]] = "MISMATCH: different arrays or shapes"
        elif not np.array_equal(arrays["idx"], disk["idx"]):
            details[r["file"]] = "MISMATCH: different sensor positions"
        else:
            diff = max(_max_rel_diff(arrays[k], disk[k]) for k in arrays)
            if diff == 0.0:
                details[r["file"]] = "identical"
            elif diff <= ROUNDING_RTOL:
                details[r["file"]] = f"rounding {diff:.1e}"
            else:
                details[r["file"]] = f"MISMATCH: max relative difference {diff:.3e}"
        if details[r["file"]].startswith("MISMATCH"):
            bad.append(r["file"])
    return len(rows), bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=OUT_DIR)
    ap.add_argument("--case", choices=["all"] + list(CASES), default="all")
    ap.add_argument("--sample", action="store_true", help="only the 3 Case 1 sample files")
    ap.add_argument("--verify", action="store_true", help="regenerate from manifest.csv and compare")
    ap.add_argument("--observe", nargs="+", default=None, help="fields to observe (default: the case's list)")
    ap.add_argument("--hide", nargs="*", default=[],
                    help="extra fields to hide, on top of OH, O, H (e.g. --hide u for T-only data)")
    a = ap.parse_args()
    if a.verify:
        details = {}
        n, bad = verify(a.out, details)
        rounding = {f: s for f, s in details.items() if s.startswith("rounding")}
        for f, s in rounding.items():
            print(f"  {f}: identical up to floating-point {s} (allowed <= {ROUNDING_RTOL:.0e})")
        for f in bad:
            print(f"  {f}: {details[f]}")
        if bad:
            print(f"verified {n} files: MISMATCH in {len(bad)}")
        elif rounding:
            print(f"verified {n} files: all identical ({n - len(rounding)} bit-for-bit, "
                  f"{len(rounding)} within floating-point rounding)")
        else:
            print(f"verified {n} files: all identical")
        raise SystemExit(1 if bad else 0)
    hidden = DEFAULT_HIDDEN + tuple(a.hide)
    if a.sample:
        rows = build(a.out, "case1", combos=SAMPLE_SET, hidden=hidden, observed=a.observe)
    else:
        cases = list(CASES) if a.case == "all" else [a.case]
        rows = [r for c in cases for r in build(a.out, c, hidden=hidden, observed=a.observe)]
    print(f"wrote {len(rows)} files + {os.path.join(a.out, 'manifest.csv')}")


if __name__ == "__main__":
    main()
