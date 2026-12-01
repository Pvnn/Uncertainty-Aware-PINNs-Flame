"""fast_pinn v0: Module 2.1 (vectorized autodiff) + Module 2.2 (Adam -> L-BFGS) behind one config.

One entry point for both testbeds:

    case   : "case3" (counterflow, infers Lambda and E_a) | "case1" (simplified freely-propagating, infers sL, lam, Ea)
    engine : "orig" | "v0" | "v1"   PDE-derivative engine (Case 1 supports "orig" only: its residual has just two
                                    derivative calls, so a vectorized engine gains nothing there)
    optimizer: "adam" | "hybrid"    Adam-only runs through the SAME code path (the benchmark needs
                                    orig+adam, v1+adam and v1+hybrid from one script to be a fair comparison)

Everything else mirrors the Phase 1 scripts so results are comparable with the baseline:
    Case 3: Stage 1 = 5,000 data-only Adam steps on 16 observations (ScaledDataSet), then Stage 2 with
            100 "pseudo" collocation points (resampled every 10 steps), 100 test points, loss weights
            [1]*8 + [100]*n_obs_terms, 6x64 ModifiedMLP, Adam lr 1e-3 * 0.95**floor(k/1000).
    Case 1: 1,001 Hammersley points + 4 boundary points, no resampler, no warmup, loss_weights=None, DebuggedFNN,
            noise 0.02, 10 observations.

Outputs a harness-format run folder (utils/harness.py reads it without changes):
    parameters_history.csv, losses_history.csv, metrics.txt, data/<field>_1D_{predicted,reference}.npy,
    models/<tag>-<step>.pt (final iterate; external variables stored in the checkpoint's "extra"),
    run_config.json (config, seed, git describe --dirty, hardware), summary.json (per-phase wall-clock and
    PDE-call counts, final parameters and errors), profiling_metrics.json / PROFILING_REPORT.md.

Final-iterate reporting: the network checkpoint does not contain the external variables (Lambda, E_a, ...), so the
"restore best checkpoint" step of the Phase 1 scripts is NOT performed; metrics describe the final iterate.

Reproducibility: ``utils.seed.set_seed`` is called before the Case is built (Case 1 draws observation noise with
np.random in its constructor) and again before the collocation points are sampled. Note that deterministic
algorithms are requested by set_seed, which can change GPU timings slightly relative to an unseeded run.

Observation hook (for Module 1 datasets): ``FastPinnConfig.observation_hook(case, args)`` is called after the Case is
built and before the training data objects are created, so a caller can replace entries of ``case.icbcocs``
(and, for Case 3, ``case.ob_*``). The on-disk format of ``data/noisy/`` is NOT implemented here: it has to be agreed
with the data-library owner first.

Usage (from the repo root, standalone shell for long GPU runs):
    python solvers/fast_pinn.py --case case3 --engine orig --optimizer adam   --n-iter 50000      # baseline
    python solvers/fast_pinn.py --case case3 --engine v1   --optimizer adam   --n-iter 50000      # 2.1 alone
    python solvers/fast_pinn.py --case case3 --engine v1   --optimizer hybrid --lbfgs-maxiter 5000 # 2.1 + 2.2
"""
import argparse
import dataclasses
import importlib.util
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Callable, Optional

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import deepxde as dde  # noqa: E402

dde.config.real.set_float64()

from utils import harness as H  # noqa: E402
from utils.callbacks_modi import VariableSaver  # noqa: E402
from utils.deploy_profiler import DeploymentProfiler  # noqa: E402
from utils.metric_funcs import l2_relative_error  # noqa: E402
from utils.seed import set_seed  # noqa: E402

from solvers.hybrid_lbfgs import EvalCounter, HybridConfig, ProgressLogger, train_hybrid  # noqa: E402
from solvers.vectorized_ad import make_ode  # noqa: E402

CASE1_SRC = os.path.join(ROOT, "freely_prop_simple", "src")
DEFAULT_OUT_ROOT = os.path.join(ROOT, "solvers", "runs")
DEFAULT_ADAM_ITERS = {"case3": 50000, "case1": 30000}


@dataclass
class FastPinnConfig:
    case: str = "case3"
    engine: str = "v1"                 # "orig" | "v0" | "v1"
    optimizer: str = "hybrid"          # "adam" | "hybrid"
    seed: int = 42
    out_root: str = DEFAULT_OUT_ROOT
    tag: str = ""                      # optional suffix for the run folder
    n_iter: Optional[int] = None       # Stage 2 Adam steps when optimizer == "adam"
    hybrid: HybridConfig = field(default_factory=HybridConfig)
    plots: bool = False                # field/parameter comparison plots (loss history is always written)
    observation_hook: Optional[Callable] = None
    init_from: Optional[str] = None    # warm start: final-*.pt of an anchor run (network + inferred parameters)
    save_better: bool = False          # keep model_better-N.pt files (one per improvement; large; off by default)
    # Case 3 (defaults = Phase 1 baseline)
    stage1_steps: int = 5000
    n_ob: int = 16
    noise_level: float = 0.0
    n_domain: int = 100
    n_test: int = 100
    fix_pressure: bool = True          # reset the gas to 1 atm after Case.__init__ (which leaves it at about 1.14 atm); False = Phase 1 behaviour
    resample_period: int = 10
    loss_balance: Optional[str] = None  # None (fixed weights 1 / 100), "anneal" (Wang et al. 2021, max/mean) or "anneal-mean" (case3 only)
    data_weight: float = 100.0         # case3: fixed weight of the observation terms (PDE terms are 1); start value when balancing
    fresh_guard: bool = False          # case3 hybrid: stop L-BFGS and keep the best state when the fresh-point validation objective explodes (solvers/fresh_guard.py)
    guard_factor: float = 3.0
    guard_patience: int = 3
    dropout: float = 0.0               # MC-dropout baseline: dropout rate on the last hidden layer's features (0 = off); see solvers/mc_dropout.py
    adaptive: Optional[str] = None     # case3 Adam phase: residual-adaptive collocation, "rar" or "rad" (solvers/adaptive_points.py); None = off
    adaptive_period: int = 100
    adaptive_cand: int = 5000
    adaptive_add: int = 50
    adaptive_max: int = 500
    balance_period: int = 100
    balance_alpha: float = 0.9
    balance_wmax: float = 1e4
    # Case 1 (defaults = Phase 1 script)
    case1_n_ob: int = 10
    case1_noise: float = 0.02
    case1_n_domain: int = 1001
    case1_n_boundary: int = 4


@dataclass
class Built:
    args: object
    case: object
    net: object
    model: object
    data: object
    ext_vars: list
    para_dict: dict
    scales: dict
    loss_weights: Optional[list]
    resampler: Optional[object]
    postprocess_cls: type
    stage1: Optional[Callable]         # callable(models_dir) -> checkpoint path to restore, or None


# ------------------------------------------------------------------------------------------------ helpers
def _load_by_path(module_name, path):
    """Load a module from a file under a unique name (Case 1 and Case 3 both use a package called ``configs``)."""
    spec = importlib.util.spec_from_file_location(module_name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _git_info():
    def run(*a):
        try:
            return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, timeout=20).stdout.strip()
        except Exception:
            return None
    return {"describe": run("describe", "--always", "--dirty"), "head": run("rev-parse", "HEAD"),
            "branch": run("rev-parse", "--abbrev-ref", "HEAD")}


def _device_info():
    if torch.cuda.is_available() and torch.cuda.device_count() > 0:
        return {"device": torch.cuda.get_device_name(0), "cuda": torch.version.cuda}
    return {"device": "CPU", "cuda": None}


def _make_run_dir(cfg):
    base = f"{cfg.case}_{cfg.engine}_{cfg.optimizer}_seed{cfg.seed}" + (f"_{cfg.tag}" if cfg.tag else "")
    os.makedirs(cfg.out_root, exist_ok=True)
    path, k = os.path.join(cfg.out_root, base), 1
    while os.path.exists(path):  # never overwrite an earlier run
        k += 1
        path = os.path.join(cfg.out_root, f"{base}_r{k}")
    os.makedirs(os.path.join(path, "models"))
    return os.path.abspath(path).replace("\\", "/") + "/"


def _json_safe(obj):
    if dataclasses.is_dataclass(obj):
        return {k: _json_safe(v) for k, v in dataclasses.asdict(obj).items() if k != "observation_hook"}
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj


# ------------------------------------------------------------------------------------------------ Case 3
def _build_case3(cfg, run_dir, counter):
    from solvers.case3_setup import build_case3  # lazy: puts counterflow_prem/src (package "configs") on sys.path
    from configs.post_ctf_pre import Postprocess
    from utils.dataset_modi import ScaledDataSet

    args, case, net = build_case3(n_ob=cfg.n_ob, noise_level=cfg.noise_level)
    if cfg.fix_pressure:
        # Case.__init__ sets the composition at constant density (args.gas.X = ...), which moves the shared gas to about
        # 115,735 Pa; Gas1D reads gas.P on every call. See solvers/SOLVER_BENCHMARK.md section 5b-7.
        args.gas.TP = args.gas.T, args.p
    if cfg.observation_hook is not None:
        cfg.observation_hook(case, args)
    n_spe = args.gas.n_species
    models_dir = run_dir + "models/"

    set_seed(cfg.seed)  # again, so collocation points do not depend on network-initialisation draws
    ode = counter.wrap(make_ode(case, net, cfg.engine))
    data = dde.data.PDE(case.geom, ode, case.icbcocs, num_domain=cfg.n_domain, num_boundary=0,
                        train_distribution="pseudo", num_test=(max(cfg.n_test, 1000) if cfg.fresh_guard else cfg.n_test))
    model = dde.Model(data, net)
    loss_weights = [1] * len(case.names["equations"]) + [cfg.data_weight] * len(data.bcs)

    ext_vars = [case.pCurv_infe_s] + list(case.Eas_infe_s)
    para_dict = {"pCurv": case.pCurv_infe_s}
    for k in range(args.gas.n_reactions):
        para_dict[f"Ea{k + 1}"] = case.Eas_infe_s[k]

    def stage1(profiler):
        ob_uVTYs = np.hstack([case.ob_u, case.ob_V, case.ob_T, case.ob_Ys])
        s = args.scales
        data_warm = ScaledDataSet(X_train=case.ob_x, y_train=ob_uVTYs, X_test=case.ob_x, y_test=ob_uVTYs,
                                  scales=[s["u"], s["V"], s["T"]] + [s["Ys"][k] for k in range(n_spe)])
        model_warm = dde.Model(data_warm, net)
        model_warm.compile("adam", 1e-3, decay=("step", 1000, 0.95), loss_weights=None,
                           external_trainable_variables=ext_vars)
        stage = "Stage 1 (Data Warmup)"
        profiler.start_stage(stage, cfg.stage1_steps)
        model_warm.train(iterations=cfg.stage1_steps, display_every=100, model_restore_path=None,
                         model_save_path=models_dir + "model_stage1_last")
        profiler.end_stage(stage)
        return models_dir + f"model_stage1_last-{cfg.stage1_steps}.pt"

    return Built(args, case, net, model, data, ext_vars, para_dict, args.scales, loss_weights,
                 dde.callbacks.PDEPointResampler(period=cfg.resample_period), Postprocess, stage1)


# ------------------------------------------------------------------------------------------------ Case 1
def _build_case1(cfg, run_dir, counter):
    if cfg.engine != "orig":
        raise ValueError("case1 supports engine='orig' only (its residual has two derivative calls; a vectorized "
                         "engine would gain nothing and would not be what the benchmark labels it as)")
    cdir = os.path.join(CASE1_SRC, "configs")
    case_mod = _load_by_path("fp_case1_case", os.path.join(cdir, "case_free_simple.py"))
    maps_mod = _load_by_path("fp_case1_maps", os.path.join(cdir, "maps_free_simple.py"))
    post_mod = _load_by_path("fp_case1_post", os.path.join(cdir, "post_free_simple.py"))

    length = 0.0015
    args = SimpleNamespace(
        case_id=1, problem_type="inverse", bc_type="none", oc_type="soft",
        p_in=101325 * 1.0, T_in=298.0, phi=0.46,
        scales={"x": 10 / length, "T": 1 / 298.0, "sL": 1.0, "lam": 10, "Ea": 1e-6},
        shifts={"x": 0.0},
        infer_paras={"sL": 0.4, "lam": 0.03, "Ea": 1.5e5},
        n_ob=cfg.case1_n_ob, noise_level=cfg.case1_noise, observe_u=True, i_run=1)

    old = os.getcwd()
    os.chdir(CASE1_SRC)  # Case reads reference data through "../ref_solution/..."
    try:
        case = case_mod.Case(args)  # draws observation noise with np.random: seeded by the caller
    finally:
        os.chdir(old)
    maps = maps_mod.Maps(args=args, case=case)
    net = maps.net
    if cfg.observation_hook is not None:
        cfg.observation_hook(case, args)

    set_seed(cfg.seed)
    data = dde.data.PDE(case.geom, counter.wrap(case.ode), case.icbcocs, num_domain=cfg.case1_n_domain,
                        num_boundary=cfg.case1_n_boundary, train_distribution="Hammersley", num_test=1000)
    model = dde.Model(data, net)
    ext_vars = [case.sL_infe_s, case.lam_infe_s, case.Ea_infe_s]
    para_dict = {"sL": case.sL_infe_s, "lam": case.lam_infe_s, "Ea": case.Ea_infe_s}
    return Built(args, case, net, model, data, ext_vars, para_dict, args.scales, None, None,
                 post_mod.Postprocess, None)


def _warm_start(path, built):
    """Load an anchor's network weights and inferred parameters (stored in the checkpoint's ``extra`` as physical
    values) into a freshly built model. The optimizer state is not restored."""
    ck = torch.load(path, map_location="cpu")  # our own file; checked before touching the network
    ev = (ck.get("extra") or {}).get("external_variables")
    if not ev:
        raise ValueError(f"{path} has no external variables in its checkpoint 'extra'; was it written by fast_pinn?")
    if set(ev) != set(built.para_dict):
        raise ValueError(f"anchor checkpoint parameters {sorted(ev)} do not match this case {sorted(built.para_dict)}; "
                         "it was trained for a different case")
    H.load_checkpoint(path, built.net)
    with torch.no_grad():
        for k, v in built.para_dict.items():
            v.fill_(ev[k] * built.scales[k])
    return {"init_from": os.path.abspath(path), "anchor_step": ck.get("step"), "anchor_parameters": ev}


# ------------------------------------------------------------------------------------------------ main entry
def run(cfg: FastPinnConfig, return_built: bool = False):
    """Train one configuration end to end; returns the summary dict (also written to summary.json).
    With ``return_built=True`` returns ``(summary, built)`` so tests can inspect the network and case."""
    if cfg.case not in ("case1", "case3"):
        raise ValueError(f"unknown case {cfg.case!r}")
    if cfg.engine not in ("orig", "v0", "v1"):
        raise ValueError(f"unknown engine {cfg.engine!r}")
    if cfg.optimizer not in ("adam", "hybrid"):
        raise ValueError(f"unknown optimizer {cfg.optimizer!r}")

    t_start = time.perf_counter()
    dde.config.real.set_float64()
    set_seed(cfg.seed)
    run_dir = _make_run_dir(cfg)
    counter = EvalCounter()
    built = (_build_case3 if cfg.case == "case3" else _build_case1)(cfg, run_dir, counter)
    dropout_layer = None
    if cfg.dropout > 0:
        from solvers.mc_dropout import install_dropout
        dropout_layer = install_dropout(built.net, cfg.dropout)
    args, case, net, model = built.args, built.case, built.net, built.model

    run_config = {"config": _json_safe(cfg), "git": _git_info(), **_device_info(),
                  "torch": torch.__version__, "deepxde": dde.__version__, "python": sys.version.split()[0],
                  "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
    with open(run_dir + "run_config.json", "w") as f:
        json.dump(run_config, f, indent=2)

    profiler = DeploymentProfiler(run_name=f"fast_pinn_{cfg.case}_{cfg.engine}_{cfg.optimizer}", output_dir=run_dir)
    args.profiler = profiler  # the engines and Case 3's original ode() report ODE-evaluation time through this
    profiler.start_run()

    models_dir = run_dir + "models/"
    warm_info = None
    if cfg.init_from:  # warm start from an anchor run: skips Stage 1, optimizer state starts fresh
        warm_info = _warm_start(cfg.init_from, built)
        restore_path = None
    else:
        restore_path = built.stage1(profiler) if built.stage1 is not None else None

    model_saver = (dde.callbacks.ModelCheckpoint(models_dir + "model_better", save_better_only=True, period=100)
                   if cfg.save_better else None)
    var_saver = VariableSaver(built.para_dict, built.scales, period=100, filename=run_dir + "parameters_history.csv")
    progress = ProgressLogger({k: (v, built.scales[k]) for k, v in built.para_dict.items()}, counter, period=100)
    callbacks = ([model_saver] if model_saver is not None else []) + ([built.resampler] if built.resampler is not None else []) + [var_saver, progress]
    guard = None
    if cfg.fresh_guard:
        if cfg.case != "case3" or cfg.optimizer != "hybrid":
            raise ValueError("fresh_guard applies to case3 with the hybrid optimizer")
        from solvers.fresh_guard import FreshPointGuard
        guard = FreshPointGuard(built.ext_vars, cfg.guard_factor, cfg.guard_patience, history_path=run_dir + "fresh_guard.csv")
        callbacks.append(guard)
    if dropout_layer is not None and cfg.optimizer == "hybrid":
        from solvers.mc_dropout import DropoutPause
        callbacks.append(DropoutPause(dropout_layer))
    adaptive = None
    if cfg.adaptive:
        if cfg.case != "case3":
            raise ValueError("adaptive collocation is implemented for case3 only")
        from solvers.adaptive_points import AdaptivePoints
        adaptive = AdaptivePoints(cfg.adaptive, period=cfg.adaptive_period, n_cand=cfg.adaptive_cand, n_add=cfg.adaptive_add,
                                  max_anchors=cfg.adaptive_max, seed=cfg.seed, history_path=run_dir + "adaptive_points.csv")
        callbacks.append(adaptive)
    balancer = None
    if cfg.loss_balance:
        if cfg.case != "case3" or cfg.loss_balance not in ("anneal", "anneal-mean"):
            raise ValueError("loss_balance in ('anneal', 'anneal-mean') is implemented for case3 only")
        from solvers.loss_balance import GradientBalancer
        if cfg.init_from:  # members continue from the anchor's balanced weights
            wf = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(cfg.init_from))), "loss_weights_final.json")
            if os.path.exists(wf):
                with open(wf) as f:
                    w0 = json.load(f)
                if len(w0) == len(built.loss_weights):
                    built.loss_weights[:] = w0
                    warm_info["loss_weights_from"] = wf
        balancer = GradientBalancer(built.loss_weights, len(case.names["equations"]), period=cfg.balance_period,
                                    alpha=cfg.balance_alpha, wmax=cfg.balance_wmax, history_path=run_dir + "loss_weights_history.csv",
                                    ref="mean" if cfg.loss_balance == "anneal-mean" else "max")
        callbacks.append(balancer)

    hyb = dataclasses.replace(cfg.hybrid)
    if cfg.optimizer == "adam":
        hyb.adam_steps = cfg.n_iter if cfg.n_iter is not None else DEFAULT_ADAM_ITERS[cfg.case]
    planned = hyb.adam_steps + (hyb.lbfgs_maxiter if cfg.optimizer == "hybrid" else 0)

    stage2 = "Stage 2 (Physics ODE + Data)"
    profiler.start_stage(stage2, planned)
    profiler.start_training(planned)
    summary = train_hybrid(model, hyb, loss_weights=built.loss_weights, external_trainable_variables=built.ext_vars,
                           callbacks=callbacks, var_saver=var_saver, eval_counter=counter,
                           model_restore_path=restore_path, model_save_path=models_dir + "model_last",
                           run_lbfgs=(cfg.optimizer == "hybrid"), progress=progress)
    progress.save(run_dir + "progress.csv")
    if guard is not None:
        summary["fresh_guard"] = guard.summary()
    if adaptive is not None:
        summary["adaptive"] = adaptive.summary()
    if balancer is not None:
        with open(run_dir + "loss_weights_final.json", "w") as f:
            json.dump([float(w) for w in built.loss_weights], f)
        summary["loss_balance"] = {"method": cfg.loss_balance, "period": cfg.balance_period, "alpha": cfg.balance_alpha,
                                   "wmax": cfg.balance_wmax, "updates": len(balancer.history),
                                   "final_weights": [float(w) for w in built.loss_weights]}
    actual = summary["adam"]["steps"] + (summary["lbfgs"]["iterations"] if summary["lbfgs"] else 0)
    profiler.stages[stage2]["iterations"] = actual  # iterations are only known after an L-BFGS phase
    profiler.end_stage(stage2)
    profiler.total_iterations = actual
    profiler.end_training()

    # ---- final-iterate checkpoint in the harness convention (external variables go into "extra")
    ext_values = {k: float(v.detach().item()) / built.scales[k] for k, v in built.para_dict.items()}
    ck_path = H.save_checkpoint(run_dir, "final", model.train_state.step, net, optimizer=model.opt,
                                extra={"external_variables": ext_values, "seed": cfg.seed,
                                       "engine": cfg.engine, "optimizer": cfg.optimizer})

    # ---- post-processing (same classes as the Phase 1 scripts)
    pp = built.postprocess_cls(args=args, case=case, model=model, output_dir=run_dir)
    pp.save_data()
    pp.save_metrics()
    pp.plot_save_loss_history()
    pp.save_para_metrics()
    if cfg.plots:
        pp.plot_para_history(var_saver)
        pp.plot_1dfields_comp(lws=(2.5, 3.5))

    inferred = {}
    for i, name in enumerate(pp.para_textnames):
        ref, inf = pp.para_refes[i], float(pp.para_infes[i])
        inferred[name] = {"true": None if ref is None else float(ref), "inferred": inf,
                          "error_percent": None if ref is None else round(abs((inf - ref) / ref) * 100.0, 4)}
    field_errors = {pp.textnames[i]: round(float(l2_relative_error(pp.refes[i], pp.preds[i]) * 100.0), 4)
                    for i in range(len(pp.preds))}

    st2 = profiler.stages[stage2]
    share = None
    s1 = profiler.stages.get("Stage 1 (Data Warmup)")
    if s1 and s1.get("ms_per_step", 0) > 0 and st2.get("ms_per_step", 0) > s1["ms_per_step"]:
        share = (st2["ms_per_step"] - s1["ms_per_step"]) / st2["ms_per_step"] * 100.0
    profiler.record_convergence(inferred_params=inferred, field_errors=field_errors, checkpoint_path=ck_path,
                                share_physics_percent=share, losshistory=model.losshistory)

    columns = list(built.para_dict.keys())
    assert len(columns) == len(pp.para_refes), "parameter columns and post-processing order disagree"
    summary.update({"warm_start": warm_info, "param_columns": columns,
                    "param_true": [None if r is None else float(r) for r in pp.para_refes],
                    "run_dir": run_dir, "checkpoint": ck_path, "inferred_params": inferred,
                    "field_errors_l2re_pct": field_errors, "total_wall_s": time.perf_counter() - t_start,
                    "pde_calls_total": counter.n, "git": run_config["git"], "device": run_config["device"]})
    with open(run_dir + "summary.json", "w") as f:
        json.dump(_json_safe(summary), f, indent=2)
    return (summary, built) if return_built else summary


# ------------------------------------------------------------------------------------------------ CLI
def main(argv=None):
    p = argparse.ArgumentParser(description="fast_pinn v0 (vectorized autodiff + hybrid Adam/L-BFGS)")
    p.add_argument("--case", default="case3", choices=["case1", "case3"])
    p.add_argument("--engine", default="v1", choices=["orig", "v0", "v1"])
    p.add_argument("--optimizer", default="hybrid", choices=["adam", "hybrid"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-root", default=DEFAULT_OUT_ROOT)
    p.add_argument("--tag", default="")
    p.add_argument("--n-iter", type=int, default=None, help="Stage 2 Adam steps (optimizer=adam)")
    p.add_argument("--stage1-steps", type=int, default=5000)
    p.add_argument("--adam-steps", type=int, default=500, help="Adam steps before the L-BFGS switch (hybrid)")
    p.add_argument("--lbfgs-maxiter", type=int, default=5000)
    p.add_argument("--iter-per-step", type=int, default=50, help="L-BFGS iterations per outer loop (log granularity)")
    p.add_argument("--n-domain", type=int, default=100,
                   help="number of PDE collocation points (case3; the paper uses 100, redrawn every 10 steps)")
    p.add_argument("--noise-level", type=float, default=0.0, help="case3: relative Gaussian noise on the observations (a new draw per --seed)")
    p.add_argument("--n-ob", type=int, default=16, help="case3: number of observation points")
    p.add_argument("--data-file", default=None,
                   help="train on a Module 1 dataset (.npz, data/noisy/case1|case3) instead of the built-in observations (see solvers/noisy_data.py)")
    p.add_argument("--data-clean", action="store_true", help="with --data-file: use the noise-free values at the same sensors (control run)")
    p.add_argument("--balance", default=None, choices=["anneal", "anneal-mean"],
                   help="case3: gradient-statistics loss balancing during Adam (Wang et al. 2021); L-BFGS then runs with the final weights")
    p.add_argument("--data-weight", type=float, default=100.0, help="case3: fixed weight of the observation terms (default 100, the Phase 1 value)")
    p.add_argument("--fresh-guard", action="store_true", help="case3 hybrid: stop L-BFGS when the fresh-point validation objective explodes and keep the best state")
    p.add_argument("--guard-factor", type=float, default=3.0)
    p.add_argument("--guard-patience", type=int, default=3)
    p.add_argument("--dropout", type=float, default=0.0, help="MC-dropout baseline: dropout rate on the last hidden layer (see solvers/mc_dropout.py)")
    p.add_argument("--adaptive", default=None, choices=["rar", "rad"],
                   help="case3: residual-adaptive collocation during Adam (RAR: Lu et al. 2021; RAD: Wu et al. 2023); anchors are kept for L-BFGS")
    p.add_argument("--adaptive-period", type=int, default=100)
    p.add_argument("--adaptive-cand", type=int, default=5000)
    p.add_argument("--adaptive-add", type=int, default=50)
    p.add_argument("--adaptive-max", type=int, default=500)
    p.add_argument("--balance-period", type=int, default=100)
    p.add_argument("--balance-alpha", type=float, default=0.9)
    p.add_argument("--plots", action="store_true")
    p.add_argument("--legacy-pressure", action="store_true",
                   help="case3: keep the Phase 1 behaviour (gas left at about 1.14 atm after Case.__init__). Default: reset to 1 atm")
    p.add_argument("--init-from", default=None,
                   help="warm start: final-*.pt of an anchor run (skips Stage 1; for ensemble fine-tuning)")
    p.add_argument("--adam-lr", type=float, default=1e-3, help="Adam learning rate (lower it for fine-tuning)")
    p.add_argument("--save-better", action="store_true",
                   help="keep a model_better-N.pt file at every improvement (about 34 MB each for Case 3; off by default)")
    a = p.parse_args(argv)
    hook = None
    if a.data_file:
        from solvers.noisy_data import make_hook
        hook = make_hook(a.data_file, a.data_clean)
    cfg = FastPinnConfig(case=a.case, observation_hook=hook, engine=a.engine, optimizer=a.optimizer, seed=a.seed, out_root=a.out_root,
                         tag=a.tag, n_iter=a.n_iter, stage1_steps=a.stage1_steps, plots=a.plots, n_domain=a.n_domain,
                         init_from=a.init_from, save_better=a.save_better, loss_balance=a.balance,
                         data_weight=a.data_weight, dropout=a.dropout, fresh_guard=a.fresh_guard, guard_factor=a.guard_factor, guard_patience=a.guard_patience, balance_period=a.balance_period, balance_alpha=a.balance_alpha, adaptive=a.adaptive, adaptive_period=a.adaptive_period, adaptive_cand=a.adaptive_cand, adaptive_add=a.adaptive_add, adaptive_max=a.adaptive_max, noise_level=a.noise_level, n_ob=a.n_ob, fix_pressure=not a.legacy_pressure,
                         hybrid=HybridConfig(adam_steps=a.adam_steps, adam_lr=a.adam_lr, lbfgs_maxiter=a.lbfgs_maxiter,
                                             lbfgs_iter_per_step=a.iter_per_step))
    s = run(cfg)
    print(json.dumps({k: s[k] for k in ("run_dir", "inferred_params", "total_wall_s")}, indent=2))


if __name__ == "__main__":
    main()
