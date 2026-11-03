# Shared harness (`utils/harness.py`)

numpy + matplotlib only (torch only for checkpoints). Owner: Amritha. Changes to `utils/` go through her.

## Run-folder format
```
<run_dir>/
  metrics.txt              written by main_*.py (unchanged)
  parameters_history.csv   epoch,sL[,lambda,Ea]      e.g. 1.0000e+02,5.6892e-01
  losses_history.csv       epoch,<one column per loss term>
  data/<field>_1D_predicted.npy, <field>_1D_reference.npy
  models/<tag>-<step>.pt   checkpoints (git-ignored, do not commit)
```
Fields: T, Y_O2, Y_H2O, Y_CH4, Y_CO2, Y_N2, u, rho. CSV numbers use %.4e.

## Worked example (Case 2, branch repro/amritha)
```powershell
python utils\harness.py <run_dir> --true sL=0.28021
```
Prints relative L2/L1 per field (cross-checked against metrics.txt) and the parameter error.
Writes eval_summary.json and harness_pics/ (fields, parameter history, losses) into the run folder.
Result on the Case 2 run: L2 matches metrics.txt for all 8 fields (T 0.1766 %, rho 0.2899 %).

## Use in your own script
```python
from utils import harness as H

H.evaluate_fields(pred_dict, ref_dict)      # L2 %, L1 %, max abs per field
H.param_error_pct(inferred, true)           # signed percent error

log = H.ParamHistoryLogger(["pCurv", "Ea"])
log.log(epoch, {"pCurv": p, "Ea": e});  log.save(run_dir + "/parameters_history.csv")

H.save_checkpoint(run_dir, "model", step, model, optimizer)        # models/<tag>-<step>.pt
H.load_checkpoint(H.latest_checkpoint(run_dir, "model"), model, optimizer)

H.evaluate_run(run_dir, true_params={"pCurv": ..., "Ea": ...})     # everything at once
```

## Notes
- Percent errors are signed: (inferred - true) / |true| * 100, same sign as metrics.txt.
- The CSV keeps 5 significant digits, so parameter errors from the CSV can differ from
  metrics.txt in the 3rd-4th digit (s_L: -0.1570 % vs -0.1564 %). Quote metrics.txt.
- Headline accuracy = relative L2. MAPE and R2 in metrics.txt mislead where the reference is
  near zero or constant (CO2, H2O, N2).
- Plot x axis is the grid index (the saved data/*.npy have no x coordinate).
- Checkpoint helpers were not run on a real model yet.