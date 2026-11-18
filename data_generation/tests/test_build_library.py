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


@pytest.mark.skipif(not os.path.exists(os.path.join(bl.CASE1_REF, "T.npy")), reason="run from repo root")
def test_real_case1_reference_loads():
    ref = bl.load_reference(bl.CASE1_REF)
    arrays, _ = bl.make_dataset(ref, "gaussian", 0.10, 10)
    assert np.all(np.isfinite(arrays["T"])) and arrays["T"].shape == (10,)
