"""PINN to solve the inverse problems of 1D counterflow premixed flames based on detailed physical models."""
import deepxde as dde
import numpy as np
import cantera as ct
import torch
import os
import time
import argparse
import sys
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC_DIR = os.path.abspath(os.path.dirname(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

# # relative import is not suggested
# # set projects_deepxde as root (by clicking), or use sys.path.insert like this (then ignore the red errors):
# import sys
# sys.path.insert(0, os.path.dirname("E:/Research_ASUS/1 PhD project/AI_PDE/projects_PINN/"))
from configs.case_ctf_pre import Case
from configs.maps_ctf_pre import Maps
from configs.post_ctf_pre import Postprocess
from utils.utils import efmt, cal_stat
from utils.gas1d import Gas1D, Gas1D_1stepIr
from utils.dataset_modi import ScaledDataSet
from utils.callbacks_modi import VariableSaver
from utils.deploy_profiler import DeploymentProfiler
from utils.metric_funcs import l2_relative_error
from utils.seed import set_seed
from solvers import resume as RS  # resumable training (see solvers/resume.py)

# dtype = torch.float64
# torch.set_default_dtype(dtype)
dde.config.real.set_float64()


def main(args):
    case = Case(args)
    if not args.legacy_pressure:
        # Case.__init__ sets the composition at constant density, which leaves the shared gas at about 1.14 atm; Gas1D reads gas.P
        # on every call. Reset it to the target pressure (solvers/SOLVER_BENCHMARK.md section 5b-7).
        args.gas.TP = args.gas.T, args.p
    mech_name = args.gas.source.split(".")[0]
    # case_name = mech_name
    case_name = mech_name + "/p{:.2f}_phi{:.2f}".format(case.p/101325, case.phi)

    scale_u, scale_V, scale_T, scale_Ys = args.scales["u"], args.scales["V"], args.scales["T"], args.scales["Ys"]
    scale_x, shift_x = args.scales["x"], args.shifts["x"]

    x_l, x_r = case.x_l, case.x_r

    n_spe = args.gas.n_species

    # ----------------------------------------------------------------------
    # define initial fields for warmup training
    ob_x = case.ob_x
    ob_u, ob_V, ob_T, ob_Ys = case.ob_u, case.ob_V, case.ob_T, case.ob_Ys

    # warmup with observed data
    ob_uVTYs = np.hstack([ob_u, ob_V, ob_T, ob_Ys])
    data_warm = ScaledDataSet(
        X_train=ob_x,
        y_train=ob_uVTYs,
        X_test=ob_x,
        y_test=ob_uVTYs,
        # standardize=True,
        scales=[scale_u, scale_V, scale_T] + [scale_Ys[k] for k in range(n_spe)],
    )

    # ----------------------------------------------------------------------
    # define sampling points
    n_dmn = 100
    n_bdr = 4 if args.bc_type == "soft" else 0
    data = dde.data.PDE(
        case.geom,
        case.ode,
        case.icbcocs,
        num_domain=n_dmn,
        num_boundary=n_bdr,
        # train_distribution="uniform",  # "Hammersley", "uniform", "pseudo"
        train_distribution="pseudo",  # "Hammersley", "uniform", "pseudo"
        num_test=100,
    )

    # ----------------------------------------------------------------------
    # define maps (network and input/output transforms)
    maps = Maps(args=args, case=case)
    net = maps.net
    model_warm = dde.Model(data_warm, net)
    model = dde.Model(data, net)

    # ----------------------------------------------------------------------
    # define training and train
    output_dir = f"{getattr(args, 'results_root', '../results')}/{case_name}/{args.problem_type}/"
    output_dir += f"dmn{n_dmn}"
    if args.bc_type == "soft":
        output_dir += f"_bdr{n_bdr}"
    elif args.bc_type == "hard":
        output_dir += f"_hardBC"
    if args.oc_type == "soft":
        output_dir += f"_ob{case.n_ob}-N{efmt(args.noise_level)}"

    # output_dir += f"_u{efmt(scale_u)}-V{efmt(scale_V)}-T{efmt(scale_T)}_x{efmt(scale_x)}_x{efmt(shift_x)}"
    output_dir += f"_x{efmt(scale_x)}_x{efmt(shift_x)}"

    if "pCurv" in args.infer_paras:
        output_dir += f"_pCurv{efmt(args.infer_paras['pCurv'])}"
    else:
        output_dir += f"_pCurv-known"

    resume_state = None
    if getattr(args, "resume", None):
        # continue an existing run folder from its last saved state (solvers/resume.py)
        output_dir = os.path.abspath(args.resume).replace("\\", "/").rstrip("/") + "/"
        state_path = RS.find_state(output_dir)
        if state_path is None:
            raise SystemExit(f"No resume state under {output_dir}resume/. The run was killed before its first "
                             "checkpoint (or never had one); start it again without --resume.")
        resume_state = RS._load(state_path)
        print(f"[resume] continuing {output_dir} from iteration {resume_state['iteration']} "
              f"(state saved {resume_state['meta'].get('saved_at')})")
        if resume_state["meta"].get("seed") not in (None, args.seed):
            raise SystemExit(f"--seed {args.seed} differs from the saved run's seed {resume_state['meta']['seed']}")
        if resume_state["meta"].get("n_iter_s1") not in (None, getattr(args, "n_iter_s1", 5000)):
            raise SystemExit("--n_iter_s1 differs from the saved run's value")
    else:
        i_run = args.i_run
        while True:
            if not os.path.exists(output_dir + f"/{i_run}/"):
                output_dir += f"/{i_run}/"
                os.makedirs(output_dir)
                os.makedirs(output_dir + "models/")
                break
            else:
                i_run += 1

    profiler = DeploymentProfiler(
        run_name=f"Counterflow_Inverse_{case_name.replace('/', '_')}",
        output_dir=output_dir,
    )
    args.profiler = profiler
    profiler.start_run()

    model_saver = dde.callbacks.ModelCheckpoint(
        output_dir + "models/model_better", save_better_only=True, period=100)
    callbacks = [model_saver, ]
    resampler = dde.callbacks.PDEPointResampler(period=10)
    callbacks += [resampler, ]
    
    external_trainable_variables, para_dict, var_saver = [], {}, None
    if "pCurv" in args.infer_paras:
        external_trainable_variables += [case.pCurv_infe_s, ]
        para_dict["pCurv"] = case.pCurv_infe_s
    if "Eas" in args.infer_paras:
        for k in range(args.gas.n_reactions):
            external_trainable_variables += [case.Eas_infe_s[k], ]
            para_dict[f"Ea{k + 1}"] = case.Eas_infe_s[k]
    if len(para_dict) > 0:
        if resume_state is not None:
            # drop what the killed segment wrote past the saved iteration, then continue the same CSV (no 2nd header)
            prep = RS.prepare_run_dir(output_dir, resume_state["iteration"])
            print(f"[resume] removed {prep['removed_checkpoints']} and {prep['dropped_csv_rows']} CSV rows "
                  "written after the saved state")
            var_saver = RS.ResumableVariableSaver(para_dict, args.scales, period=100, header_exists=True,
                                                  filename=output_dir + "parameters_history.csv")
        else:
            var_saver = VariableSaver(para_dict, args.scales, period=100,
                                      filename=output_dir + "parameters_history.csv")
        callbacks.append(var_saver)

    # stage 1: data fitting
    loss_weights = None
    n_iter_s1 = getattr(args, "n_iter_s1", 5000)
    if resume_state is None:  # a resumed run starts from the saved Stage 2 state; Stage 1 is already done
        t_c0 = time.perf_counter()
        model_warm.compile("adam", 1e-3, decay=("step", 1000, 0.95), loss_weights=loss_weights,
                           external_trainable_variables=external_trainable_variables,)
        profiler.record_compile_time(time.perf_counter() - t_c0)

        profiler.start_stage("Stage 1 (Data Warmup)", n_iter_s1)
        t0 = time.perf_counter()
        model_warm.train(
            iterations=n_iter_s1,
            display_every=100,
            model_restore_path=None,
            model_save_path=output_dir + "models/model_stage1_last", )
        t_took = time.perf_counter() - t0
        profiler.end_stage("Stage 1 (Data Warmup)")
        np.savetxt(output_dir + f"training_time_of_stage1_is_{t_took:.2f}s.txt", np.array([t_took]), fmt="%.2f")

        os.makedirs(output_dir + "stage1/", exist_ok=True)
        pp1d_s1 = Postprocess(args=args, case=case, model=model_warm, output_dir=output_dir + "stage1/")
        pp1d_s1.save_data()
        pp1d_s1.plot_save_loss_history()  # Note: the legend may be wrong
        # pp1d_s1.plot_1dfields()
        pp1d_s1.plot_1dfields_comp(lws=(2.5, 3.5), label_refe="Cantera")
        pp1d_s1.plot_species()
        pp1d_s1.save_metrics()
        data_warm, model_warm = None, None  # release memory

    # stage 2: data fitting + ODE training
    # loss_weights = None
    loss_weights = [1] * len(case.names["equations"]) + [100] * len(data.bcs)
    # model.compile("adam", 1e-4, decay=("step", 1000, 0.9), loss_weights=loss_weights,
    model.compile("adam", 1e-3, decay=("step", 1000, 0.95), loss_weights=loss_weights,
                  external_trainable_variables=external_trainable_variables,)
    print("[" + ", ".join(case.names["equations"] + case.names["ICBCOCs"]) + "]" + "\n")

    # resumable checkpoints: LAST in the list so every other callback has finished its step when the state is saved
    ckpt_period = getattr(args, "ckpt_period", 500)
    tracked = {"model_saver": model_saver, "resampler": resampler}
    if var_saver is not None:
        tracked["var_saver"] = var_saver
    if ckpt_period > 0:
        callbacks.append(RS.ResumeCheckpoint(
            output_dir, model, external_trainable_variables, tracked=tracked, period=ckpt_period,
            meta={"seed": getattr(args, "seed", None), "n_iter": args.n_iter, "n_iter_s1": n_iter_s1,
                  "code_fingerprint": RS.code_fingerprint(ROOT_DIR), "git": RS.git_describe(ROOT_DIR)}))

    n_train, restore_path = args.n_iter, output_dir + f"models/model_stage1_last-{n_iter_s1}.pt"
    if resume_state is not None:
        k0 = RS.restore(model, resume_state, external_trainable_variables, tracked=tracked)
        RS.log_resume(output_dir, k0, resume_state, root=ROOT_DIR, extra={"n_iter_target": args.n_iter})
        n_train, restore_path = max(args.n_iter - k0, 0), None  # a restore path would overwrite the restored state
        print(f"[resume] {k0} of {args.n_iter} steps done; running {n_train} more. NOTE: profiling_metrics.json of "
              "this run covers the resumed segment only.")

    profiler.start_stage("Stage 2 (Physics ODE + Data)", n_train)
    profiler.start_training(n_train if resume_state is not None else n_iter_s1 + args.n_iter)
    t0 = time.perf_counter()
    model.train(iterations=n_train,
                display_every=100,
                disregard_previous_best=False,
                callbacks=callbacks,
                model_restore_path=restore_path,
                model_save_path=output_dir + "models/model_last", )
    t_took = time.perf_counter() - t0
    profiler.end_stage("Stage 2 (Physics ODE + Data)")
    profiler.end_training()
    np.savetxt(output_dir + f"training_time_of_stage2_is_{t_took:.2f}s.txt", np.array([t_took]), fmt="%.2f")

    # ----------------------------------------------------------------------
    # restore the best model (do not if using LBFGS)
    model_list = os.listdir(output_dir + "models/")
    model_list_better = [s for s in model_list if "better" in s]
    saved_epochs = [int(s.split("-")[1][:-3]) for s in model_list_better]
    best_epoch = max(saved_epochs)
    best_ckpt_path = output_dir + f"models/model_better-{best_epoch}.pt"
    model.restore(best_ckpt_path)

    # ----------------------------------------------------------------------
    # post-process
    pp1d = Postprocess(args=args, case=case, model=model, output_dir=output_dir)
    pp1d.save_data()
    pp1d.save_metrics()
    pp1d.plot_save_loss_history()
    if len(args.infer_paras) > 0:
        pp1d.save_para_metrics()
        pp1d.plot_para_history(var_saver)
    pp1d.delete_old_models()
    # pp1d.plot_1dfields()
    pp1d.plot_1dfields_comp(lws=(2.5, 3.5), label_refe="Cantera")
    pp1d.plot_species()

    # Calculate Inferred Physical Parameters
    inferred_params = {}
    for i in range(len(pp1d.para_refes)):
        if pp1d.para_refes[i] is not None:
            ref_v = float(pp1d.para_refes[i])
            inf_v = float(pp1d.para_infes[i])
            err_v = abs((inf_v - ref_v) / ref_v) * 100.0
            inferred_params[pp1d.para_textnames[i]] = {
                "true": ref_v,
                "inferred": inf_v,
                "error_percent": round(err_v, 4),
            }

    # Calculate L2 relative errors for all fields
    field_errors = {}
    for i in range(len(pp1d.preds)):
        err = l2_relative_error(pp1d.refes[i], pp1d.preds[i]) * 100.0
        field_errors[pp1d.textnames[i]] = round(float(err), 4)

    # Compute latency decomposition
    st1 = profiler.stages.get("Stage 1 (Data Warmup)", {})
    st2 = profiler.stages.get("Stage 2 (Physics ODE + Data)", {})
    share_phys = None
    if st1.get("ms_per_step", 0) > 0 and st2.get("ms_per_step", 0) > 0:
        s1_ms = st1["ms_per_step"]
        s2_ms = st2["ms_per_step"]
        if s2_ms > s1_ms:
            share_phys = ((s2_ms - s1_ms) / s2_ms) * 100.0

    profiler.record_convergence(
        inferred_params=inferred_params,
        field_errors=field_errors,
        checkpoint_path=best_ckpt_path,
        share_physics_percent=share_phys,
        losshistory=model.losshistory,
    )

    return output_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Hyper-parameters")
    parser.add_argument("--case_id", type=int, default=1)

    parser.add_argument("--problem_type", type=str, default="forward", help="options: forward, inverse")
    parser.add_argument("--bc_type", type=str, default="soft", help="options: none, soft, hard")
    parser.add_argument("--oc_type", type=str, default="none", help="options: none, soft")

    parser.add_argument("--gas", default=ct.Solution("gri30.yaml"), help="mechanism")
    parser.add_argument("--gas1d", default=Gas1D(ct.Solution("gri30.yaml")), help="Gas class")
    parser.add_argument("--length", type=float, default=0.02, help="domain length [m]")
    parser.add_argument("--p", type=float, default=ct.one_atm, help="pressure [Pa]")
    parser.add_argument("--T_u", type=float, default=300.0, help="unburned-side inlet temperature [K]")
    parser.add_argument("--T_b", type=float, default=300.0, help="burned-side inlet temperature [K]")
    parser.add_argument("--mdot_u", type=float, default=1.0,
                        help="unburned-side inlet mass flow rate per unit area [kg/m^2/s]")
    parser.add_argument("--mdot_b", type=float, default=1.0,
                        help="burned-side inlet mass flow rate per unit area [kg/m^2/s]")
    # parser.add_argument("--Ys_u", type=list, default=[1.0, ], help="unburned-side inlet mass fractions")
    parser.add_argument("--phi", type=float, default=1.0, help="unburned-side inlet equivalence ratio")
    parser.add_argument("--fuel", type=str, default="CH4:1", help="fuel composition")
    parser.add_argument("--oxidizer", type=str, default="O2:1, N2:3.76", help="oxidizer composition")

    parser.add_argument("--scales", type=dict,
                        default={"x": 1.0, "u": 1.0, "V": 1.0, "T": 1.0, "Ys": [1.0, ], "pCurv": 1e-4},
                        help="(variables * scale) for NN I/O, PDE scaling, and parameter inference")
    parser.add_argument("--shifts", type=dict, default={"x": 0.0},
                        help="((independent variables + shift) * scale) for NN input and PDE scaling")

    parser.add_argument("--infer_paras", type=dict, default={"pCurv": -5000},
                        help="initial values for unknown physical parameters to be inferred")

    parser.add_argument("--n_ob", type=int, default=10, help="number of observation points for inverse problems")
    parser.add_argument("--noise_level", type=float, default=0.00,
                        help="noise level of observed data for inverse problems, such as 0.02 (2%)")

    parser.add_argument("--n_iter_s1", type=int, default=5000, help="number of stage 1 warmup iterations")
    parser.add_argument("--n_iter", type=int, default=50000, help="number of stage 2 training iterations")
    parser.add_argument("--i_run", type=int, default=1, help="index of the current run")
    parser.add_argument("--seed", type=int, default=42, help="global random seed (python/numpy/torch/deepxde)")
    parser.add_argument("--resume", type=str, default=None,
                        help="path of an existing run folder to continue from its last saved state "
                             "(use the same --seed/--n_iter_s1; pass --n_iter as the TOTAL target)")
    parser.add_argument("--ckpt_period", type=int, default=500,
                        help="save the full resumable state every N Stage 2 steps (0 disables; keep a multiple of 100)")
    parser.add_argument("--legacy_pressure", action="store_true",
                        help="reproduce Phase 1 exactly (gas left at about 1.14 atm after Case.__init__); default resets it to 1 atm")
    parser.add_argument("--results_root", type=str, default="../results", help="parent folder of the run folders")

    # ----------------------------------------------------------------------
    # set arguments
    args = parser.parse_args()

    # args.problem_type, args.bc_type, args.oc_type = "forward", "soft", "none"
    args.problem_type, args.bc_type, args.oc_type = "inverse", "none", "soft"

    args.case_id = 1
    if args.case_id == 1:
        args.gas = ct.Solution("1S_CH4_MP1.yaml")
        args.gas.transport_model = "Mix"

        args.infer_paras["Eas"], args.scales["Eas"] = [10e7, ], [1e-8, ]  # J/kmol
        for k in range(len(args.infer_paras["Eas"])):
            args.scales[f"Ea{k + 1}"] = args.scales["Eas"][k]

        args.gas1d = Gas1D_1stepIr(args.gas, args)
        args.mdot_u = 1.0  # kg/m^2/s
        args.mdot_b = 1.0  # kg/m^2/s
        args.fuel, args.oxidizer = "CH4:1.0", "O2:1.0, N2:3.76"
        args.scales["Ys"] = [1, 1, 1, 1, 1.]  # O2, H2O, CH4, CO2, N2 --may be changed in case file.

    else:
        pass
        # TODO: more cases.

    args.length = 0.02
    args.p = ct.one_atm
    args.T_u = 300.0
    args.T_b = 300.0
    args.phi = 0.8

    args.scales["u"], args.scales["V"], args.scales["T"] = 1., 0.01, 0.001  # may be changed in case file.
    args.scales["x"], args.shifts["x"] = 4 / args.length, -args.length / 2  # scale to [-2, 2]

    # args.infer_paras = {}  # known pCurv
    args.infer_paras["pCurv"], args.scales["pCurv"] = -10000, 1e-5  # Pa/m2

    args.n_ob = 16
    args.noise_level = 0.00

    # ----------------------------------------------------------------------
    # run
    n_run = 1
    for args.i_run in range(1, 1 + n_run):
        set_seed(args.seed)  # must precede Case(args) (observation sampling) and network init
        dde.config.real.set_float64()  # set_seed must not change precision
        print(args)
        output_dir = main(args)

    # n_run = 1
    # for args.phi in (0.7, 0.8, 0.9, 1.0, 1.1, 1.2, ):
    #     for args.i_run in range(1, 1 + n_run):
    #         output_dir = main(args)

