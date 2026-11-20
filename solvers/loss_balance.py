"""Gradient-statistics loss balancing for the Case 3 Adam phase (learning-rate annealing, Wang, Teng and Perdikaris,
SIAM J. Sci. Comput. 43(5), A3055, 2021, Algorithm 1).

The loss is  L = sum_i w_i L_i  with the 8 PDE residual terms (equations) first, then the boundary and observation terms
(``data`` terms). The PDE weights stay fixed (1). Every ``period`` Adam steps each data weight is moved towards

        w_hat_i = max |grad_theta L_pde|  /  mean |grad_theta L_i|          (ref='max', the paper)
        w_hat_i = mean |grad_theta L_pde| /  mean |grad_theta L_i|          (ref='mean')

(theta = network weights, absolute values over all weights) by an exponential moving average
        w_i <- alpha * w_i + (1 - alpha) * w_hat_i,           clipped to [wmin, wmax].
The list ``weights`` is updated IN PLACE: DeepXDE's PyTorch backend reads ``model.loss_weights`` at every step, and
``train_hybrid`` hands the same list to the L-BFGS compile, so L-BFGS runs with the final (frozen) weights, which keeps its
objective fixed. The weights at every update are written to ``history_path``.

Cost: one extra backward pass per loss term every ``period`` steps (about 20 terms for Case 3).
"""
import csv

import deepxde as dde
import numpy as np
import torch


def _flat_grad(loss, params):
    g = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    return torch.cat([(x if x is not None else torch.zeros_like(p)).reshape(-1) for x, p in zip(g, params)])


class GradientBalancer(dde.callbacks.Callback):
    adam_only = True  # train_hybrid drops callbacks with this flag for the L-BFGS phase (the objective must stay fixed there)

    def __init__(self, weights, n_eq, period=100, alpha=0.9, wmin=1.0, wmax=1e4, history_path=None, ref="max"):
        super().__init__()
        self.weights, self.n_eq = weights, n_eq
        self.period, self.alpha, self.wmin, self.wmax = period, alpha, wmin, wmax
        self.history_path = history_path
        self.ref = ref  # 'max': max|grad L_pde| as in the paper; 'mean': mean|grad L_pde| (milder; the max saturates when the data are fitted)
        if ref not in ("max", "mean"):
            raise ValueError(ref)
        self.history = []
        if history_path:
            with open(history_path, "w", newline="") as f:
                csv.writer(f).writerow(["step"] + [f"w{i}" for i in range(len(weights))])

    def estimate(self):
        """Unmoved target weights w_hat_i for the data terms, from the current training points (no update)."""
        ts = self.model.train_state
        _, losses = self.model.outputs_losses_train(ts.X_train, ts.y_train, ts.train_aux_vars)
        w = torch.as_tensor(self.weights, dtype=losses.dtype)
        unweighted = losses / w
        params = [p for p in self.model.net.parameters() if p.requires_grad]
        gp = _flat_grad(unweighted[:self.n_eq].sum(), params).abs()
        g_pde = (gp.max() if self.ref == "max" else gp.mean()).item()
        hats = []
        for i in range(self.n_eq, len(self.weights)):
            gi = _flat_grad(unweighted[i], params).abs().mean().item()
            hats.append(g_pde / (gi + 1e-30))
        return np.array(hats), g_pde

    def update(self):
        hats, _ = self.estimate()
        for j, h in enumerate(hats):
            i = self.n_eq + j
            self.weights[i] = float(np.clip(self.alpha * self.weights[i] + (1 - self.alpha) * h, self.wmin, self.wmax))
        step = self.model.train_state.step
        self.history.append((step, list(self.weights)))
        if self.history_path:
            with open(self.history_path, "a", newline="") as f:
                csv.writer(f).writerow([step] + [f"{w:.6g}" for w in self.weights])

    def on_epoch_end(self):
        if self.model.train_state.step % self.period == 0:
            self.update()
