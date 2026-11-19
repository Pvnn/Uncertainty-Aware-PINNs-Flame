import csv
import json
import os

import numpy as np
import pytest

from data_generation import build_library as bl


@pytest.fixture
def ref():
    x = np.linspace(0.0, 1.5e-3, 2000)
    T = 300.0 + 2500.0 * (1.0 + np.tanh((x - 4e-4) / 5e-5))
    return {"x": x, "T": T, "u": 0.34 * T / 300.0, "rho": 1.18 * 300.0 / T, "sL": np.array(0.34)}


def test_dataset_keys_and_shapes(ref):
    arrays, settings = bl.make_dataset(ref, "gaussian", 0.05, 25)
    for k in ("x", "idx", "T", "T_clean", "sigma_T", "u", "u_clean", "sigma_u"):
        assert arrays[k].shape == (25,)
    assert settings["observed_fields"] == ["T", "u"]


def test_partial_observability_hides_fields(ref):
    ref = dict(ref, OH=np.ones_like(ref["x"]))
    arrays, settings = bl.make_dataset(ref, "laplace", 0.02, 15, observed=("T", "u", "OH"),
                                       hidden=bl.DEFAULT_HIDDEN)
    assert "OH" not in arrays and "OH_clean" not in arrays
    assert settings["observed_fields"] == ["T", "u"]

    t_only, s = bl.make_dataset(ref, "laplace", 0.02, 15, hidden=bl.DEFAULT_HIDDEN + ("u",))
    assert "u" not in t_only and s["observed_fields"] == ["T"]


def test_hiding_changes_nothing_else(ref):
    full, _ = bl.make_dataset(ref, "gaussian", 0.05, 25)
    t_only, _ = bl.make_dataset(ref, "gaussian", 0.05, 25, hidden=("u",))
    assert np.array_equal(full["idx"], t_only["idx"])


def test_errors(ref):
    with pytest.raises(KeyError):
        bl.make_dataset(ref, "gaussian", 0.05, 10, observed=("T", "Y_O2"), hidden=())
    with pytest.raises(ValueError):
        bl.make_dataset(ref, "gaussian", 0.05, 10, observed=("T",), hidden=("T",))


def test_seeds_unique_per_file():
    seeds = {bl.noise_seed(t, l, n) for t in bl.NOISE_TYPES for l in bl.NOISE_LEVELS for n in bl.N_OBS_LEVELS}
    assert len(seeds) == 32


def test_build_load_and_verify(ref, tmp_path):
    ref_dir = tmp_path / "ref"
    ref_dir.mkdir()
    for k, v in ref.items():
        np.save(ref_dir / f"{k}.npy", v)
    out = tmp_path / "noisy"
    rows = bl.build(str(out), ref_dir=str(ref_dir), combos=bl.SAMPLE_SET)
    assert len(rows) == 3

    d = np.load(out / rows[0]["file"])                 # plain numpy, no project code
    meta = json.loads(str(d["meta"]))
    assert meta["n_obs"] == len(d["x"]) and meta["true_params"]["sL"] == pytest.approx(0.34)

    n, bad = bl.verify(str(out))
    assert n == 3 and bad == []

    path = out / rows[0]["file"]                       # tamper -> verify must catch it
    arrays = {k: d[k] for k in d.files if k != "meta"}
    arrays["T"] = arrays["T"] + 1.0
    np.savez(path, meta=d["meta"], **arrays)
    assert bl.verify(str(out))[1] == [rows[0]["file"]]


@pytest.mark.skipif(not os.path.exists(os.path.join(bl.CASES["case1"]["ref"], "T.npy")), reason="run from repo root")
def test_real_case1_reference_loads():
    ref = bl.load_reference(bl.CASES["case1"]["ref"])
    arrays, _ = bl.make_dataset(ref, "gaussian", 0.10, 10)
    assert np.all(np.isfinite(arrays["T"])) and arrays["T"].shape == (10,)


def test_load_dataset(ref, tmp_path):
    ref_dir = tmp_path / "ref"
    ref_dir.mkdir()
    for k, v in ref.items():
        np.save(ref_dir / f"{k}.npy", v)
    rows = bl.build(str(tmp_path / "noisy"), ref_dir=str(ref_dir), combos=[("laplace", 0.02, 15)])
    d = bl.load_dataset(tmp_path / "noisy" / rows[0]["file"])
    assert set(d) == {"x", "idx", "meta", "fields", "clean", "sigma"}
    assert list(d["fields"]) == ["T", "u"] and d["fields"]["T"].shape == (15,)
    assert d["meta"]["noise_type"] == "laplace"


def test_species_are_split_from_Ys(tmp_path):
    x = np.linspace(0.0, 0.02, 101)
    T = 300.0 + 1700.0 * np.exp(-((x - 0.009) / 0.002) ** 2)
    Ys = np.stack([np.linspace(0.2, 0.0, 101), np.linspace(0.0, 0.1, 101)], axis=1)
    for k, v in {"x": x, "T": T, "Ys": Ys}.items():
        np.save(tmp_path / f"{k}.npy", v)
    ref = bl.load_reference(str(tmp_path), species=("O2", "CO2"))
    assert "Ys" not in ref and np.array_equal(ref["Y_CO2"], Ys[:, 1])
    arrays, s = bl.make_dataset(ref, "gaussian", 0.05, 16, observed=("T", "Y_O2", "Y_CO2"), floor_frac=0.05)
    assert s["observed_fields"] == ["T", "Y_O2", "Y_CO2"]
    assert arrays["sigma_Y_O2"].min() > 0 and arrays["sigma_Y_CO2"].min() > 0


def test_manifest_keeps_other_cases(ref, tmp_path):
    ref_dir = tmp_path / "ref"
    ref_dir.mkdir()
    for k, v in ref.items():
        np.save(ref_dir / f"{k}.npy", v)
    out = tmp_path / "noisy"
    bl.build(str(out), ref_dir=str(ref_dir), combos=[("gaussian", 0.05, 10)])
    with open(out / "manifest.csv") as fh:
        rows = list(csv.DictReader(fh))
    rows[0]["case"] = "other_case"                        # pretend a second case is already listed
    with open(out / "manifest.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)
    bl.build(str(out), ref_dir=str(ref_dir), combos=[("gaussian", 0.02, 10)])
    with open(out / "manifest.csv") as fh:
        cases = [r["case"] for r in csv.DictReader(fh)]
    assert sorted(cases) == ["case1_p1.00_T298_phi0.46", "other_case"]


@pytest.mark.skipif(not os.path.exists(os.path.join(bl.CASES["case3"]["ref"], "Ys.npy")), reason="run from repo root")
def test_real_case3_reference():
    cfg = bl.CASES["case3"]
    ref = bl.load_reference(cfg["ref"], cfg["species"])
    arrays, s = bl.make_dataset(ref, "gaussian", 0.10, 16, observed=cfg["observed"], floor_frac=cfg["floor_frac"])
    assert s["observed_fields"] == list(cfg["observed"])
    for f in cfg["observed"]:
        assert arrays[f].shape == (16,) and np.all(np.isfinite(arrays[f])) and arrays["sigma_" + f].min() > 0


def _rewrite(out, row, scale):
    """Overwrite one file with T scaled by (1 + scale) and record the new hash, as another OS would."""
    path = out / row["file"]
    d = np.load(path)
    arrays = {k: d[k] for k in d.files if k != "meta"}
    arrays["T"] = arrays["T"] * (1.0 + scale)
    np.savez(path, meta=d["meta"], **arrays)
    with open(out / "manifest.csv") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        if r["file"] == row["file"]:
            r["data_sha256"] = bl.content_hash(arrays)
    with open(out / "manifest.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)


@pytest.mark.parametrize("scale, ok", [(4e-16, True), (1e-6, False)])
def test_verify_allows_only_rounding_differences(ref, tmp_path, scale, ok):
    ref_dir = tmp_path / "ref"
    ref_dir.mkdir()
    for k, v in ref.items():
        np.save(ref_dir / f"{k}.npy", v)
    out = tmp_path / "noisy"
    rows = bl.build(str(out), ref_dir=str(ref_dir), combos=[("laplace", 0.05, 25)])
    _rewrite(out, rows[0], scale)
    details = {}
    n, bad = bl.verify(str(out), details)
    assert (bad == []) is ok
    assert details[rows[0]["file"]].startswith("rounding" if ok else "MISMATCH")
