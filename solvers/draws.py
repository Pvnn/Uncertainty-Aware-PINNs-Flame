"""Extra noise draws for a Module 1 configuration (stand-in for ``build_library --seeds N``).

A *case* is one noisy dataset: the same reference profiles, sensor layout and noise model as the official library file of that
configuration, but a new noise seed. ``data_seed = 0`` is the official file (reserved for training the configuration's anchor);
cases use ``data_seed >= 1``. The noise seed is a hash that never falls in the range of the library's own seeds (20000-33999), so
these files cannot duplicate an official file. Everything else comes from ``data_generation.build_library`` unchanged, so when
Module 1 ships its own ``--seeds`` option the two kinds of file describe the same experiment; the per-case records carry
``data_seed`` so either source can be used.

    python solvers/draws.py --case case1 --noise gaussian --level 0.05 --n-obs 25 --seeds 1 40 --out data/draws
"""
import argparse
import hashlib
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from data_generation import build_library as BL  # noqa: E402

_REF_CACHE = {}


def noise_seed_for(case, noise_type, level, n_obs, data_seed):
    h = hashlib.sha256(f"{case}|{noise_type}|{level:.4f}|{n_obs}|{data_seed}".encode()).hexdigest()
    return 1_000_000 + int(h[:8], 16) % 2_000_000_000


def random_perturb(data_seed, half_lam, half_Ea):
    """Factors (f_lam, f_Ea) of one dataset, uniform in 1 +/- half_lam and 1 +/- half_Ea; fixed by the data seed."""
    h = hashlib.sha256(f"random_truth|{data_seed}".encode()).hexdigest()
    a, b = int(h[:8], 16) / 2 ** 32, int(h[8:16], 16) / 2 ** 32
    return 1 + half_lam * (2 * a - 1), 1 + half_Ea * (2 * b - 1)


def file_name(case, noise_type, level, n_obs, data_seed, hide=(), perturb=None, nu=None):
    tag = "".join("_hide" + h for h in hide) + ("" if perturb is None else "_pert%.2f_%.2f" % tuple(perturb)) + ("" if nu is None else "_nu%.2f" % nu)
    return f"{case}_{noise_type}_n{int(round(level * 100)):02d}_obs{n_obs}{tag}_s{data_seed:04d}.npz"


def make_case_file(case, noise_type, level, n_obs, data_seed, out_dir, hide=(), perturb=None, nu=None):
    """Write (or reuse) the file of one case and return its path.

    ``perturb=(f_lam, f_Ea)`` (Case 1 only): the data come from the Case 1 reference solver (reference/case1_solver.py) run at
    lambda * f_lam and Ea * f_Ea instead of the stored reference, and ``true_params`` hold those perturbed values and the solver's sL.
    ``nu`` (Case 1 only, model-error test): the data come from the same solver with another reaction order at the true lambda and Ea."""
    if nu is not None and (case != "case1" or perturb is not None):
        raise ValueError("nu is implemented for Case 1 at the true parameters")
    if data_seed < 1:
        raise ValueError("data_seed 0 is the official library file; draws start at 1")
    cfg = BL.CASES[case]
    path = os.path.join(out_dir, file_name(case, noise_type, level, n_obs, data_seed, hide, perturb, nu))
    if os.path.exists(path):
        return path
    os.makedirs(out_dir, exist_ok=True)
    if case not in _REF_CACHE:
        ref_dir = os.path.join(ROOT, cfg["ref"])
        ref = BL.load_reference(ref_dir, cfg["species"])
        true = dict(cfg["true"], **{k: float(ref[v]) for k, v in cfg["true_from_ref"].items() if v in ref})
        _REF_CACHE[case] = (ref, true, cfg["ref"])
    ref, true, ref_rel = _REF_CACHE[case]
    if perturb is not None:
        key = (case, tuple(perturb))
        if key not in _REF_CACHE:
            if case == "case1":
                from reference import case1_solver as S
                lam, ea = true["lam"] * perturb[0], true["Ea"] * perturb[1]
                x, T, u, sL = S.solve(lam, ea)
                _REF_CACHE[key] = ({"x": x, "T": T, "u": u}, {"lam": lam, "Ea": ea, "sL": sL}, "reference/case1_solver.py lam*%.3f Ea*%.3f" % tuple(perturb))
            elif case == "case3":
                if perturb[0] != 1.0:
                    raise ValueError("Case 3 perturbation is on the activation energy only: perturb=(1.0, f_Ea)")
                from solvers.case3_perturbed import solve_case3
                pref, ptrue = solve_case3(perturb[1])
                _REF_CACHE[key] = (pref, ptrue, "solvers/case3_perturbed.py Ea*%.3f" % perturb[1])
            else:
                raise ValueError("perturbed parameters are implemented for Case 1 and Case 3")
        ref, true, ref_rel = _REF_CACHE[key]
    if nu is not None:
        key = (case, "nu", float(nu))
        if key not in _REF_CACHE:
            from reference import case1_solver as S
            x, T, u, sL = S.solve(true["lam"], true["Ea"], nu=nu)
            _REF_CACHE[key] = ({"x": x, "T": T, "u": u}, dict(true, sL=sL), "reference/case1_solver.py nu=%.3f" % nu)
        ref, true, ref_rel = _REF_CACHE[key]
    arrays, settings = BL.make_dataset(ref, noise_type, level, n_obs, cfg["observed"], BL.DEFAULT_HIDDEN + tuple(hide),
                                       seed=noise_seed_for(case, noise_type, level, n_obs, data_seed),
                                       m_seed=cfg["mask_seed_base"] + n_obs, floor_frac=cfg["floor_frac"], label=cfg["label"])
    settings["data_seed"] = int(data_seed)
    BL.save_dataset(path, arrays, settings, true, ref_rel)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case", choices=list(BL.CASES), required=True)
    ap.add_argument("--noise", choices=["gaussian", "laplace"], required=True)
    ap.add_argument("--level", type=float, required=True)
    ap.add_argument("--n-obs", type=int, required=True)
    ap.add_argument("--seeds", type=int, nargs=2, metavar=("FIRST", "LAST"), required=True, help="inclusive range of data seeds")
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "draws"))
    a = ap.parse_args()
    for s in range(a.seeds[0], a.seeds[1] + 1):
        print(make_case_file(a.case, a.noise, a.level, a.n_obs, s, a.out))


if __name__ == "__main__":
    main()
