"""Gauss-Newton Laplace baseline for the inferred parameters (a comparison for the warm-started ensemble, Module 3).

Idea. At the trained solution the loss is L = sum_i w_i mean(e_i^2) over the PDE-residual terms and the observation terms. Stack
the scaled residuals r = [ sqrt(w_i / n_i) e_i ] so that L = ||r||^2. Take the unknowns phi = (inferred parameters, and optionally
the weights and biases of the network's last layer). The Gauss-Newton Hessian is H = J^T J with J = dr/dphi, and the Laplace
posterior is N(phi*, s^2 H^{-1}) with s^2 = ||r||^2 / (m - p) (m residual entries, p unknowns): the usual nonlinear least-squares
covariance. The marginal covariance of the parameters is the corresponding block of s^2 H^{-1}.

  mode "params"      phi = inferred parameters only (classical least-squares covariance; the fallback of the plan)
  mode "last_layer"  phi = parameters + last-layer weights and biases (the features of the other layers are frozen): a
                     "last-layer Laplace" in the sense of Kristiadi et al. (ICML 2020), adapted to inverse problems because
                     the quantity of interest is the parameter block

Our adaptation: the residual terms are weighted and are not all noise, so s^2 is a single pooled scale and the result is a baseline
to be calibrated, not a calibrated posterior. J is computed by central finite differences of the residual vector (float64),
2 p residual evaluations. Parameters are restored on return; the network is not trained here.
"""
import deepxde as dde
import numpy as np
import torch
from deepxde.gradients import clear as _clear_grad


def residual_vector(model):
    """Scaled residual vector r (numpy, shape (m,)) at the current weights and the model's training points."""
    ts = model.train_state
    data, net = model.data, model.net
    net.train(False)
    net.auxiliary_vars = None if ts.train_aux_vars is None else torch.as_tensor(ts.train_aux_vars)
    inputs = torch.as_tensor(ts.X_train)
    inputs.requires_grad_()
    outputs = net(inputs)
    targets = None if ts.y_train is None else torch.as_tensor(ts.y_train)
    aux = [net] if dde.config.autodiff == "forward" else None
    # a single callable is applied to every term by DeepXDE; it returns the error vector instead of its mean square
    errs = data.losses_train(targets, outputs, lambda t, e: e, inputs, model, aux=aux)
    errs = errs if isinstance(errs, (list, tuple)) else [errs]
    w = [1.0] * len(errs) if model.loss_weights is None else [float(x) for x in model.loss_weights]
    parts = [(np.sqrt(wi / max(e.numel(), 1)) * e.detach().reshape(-1)).cpu().numpy() for wi, e in zip(w, errs)]
    _clear_grad()
    return np.concatenate(parts)


def _unknowns(net, ext_vars, mode):
    if mode == "params":
        return list(ext_vars)
    if mode == "last_layer":
        last = net.linears[-1]
        last = last[-1] if isinstance(last, torch.nn.Sequential) else last  # a FeatureDropout wrapper may be installed
        # all parameters of the layer: Case 3's layers are weight-normalised (weight_s, weight_v, bias; no plain ``weight``)
        return list(ext_vars) + [p for p in last.parameters() if p.requires_grad]
    raise ValueError("mode must be 'params' or 'last_layer'")


def jacobian(model, ext_vars, mode="params", rel_step=1e-6, abs_step=1e-8):
    """J = dr/dphi by central differences; columns ordered as in ``_unknowns`` (parameters first)."""
    tensors = _unknowns(model.net, ext_vars, mode)
    flat0 = torch.cat([t.detach().reshape(-1) for t in tensors]).clone()
    sizes = [t.numel() for t in tensors]

    def set_flat(v):
        i = 0
        with torch.no_grad():
            for t, n in zip(tensors, sizes):
                t.copy_(v[i:i + n].reshape(t.shape))
                i += n

    cols = []
    try:
        for k in range(len(flat0)):
            h = max(abs(float(flat0[k])) * rel_step, abs_step)
            v = flat0.clone()
            v[k] += h
            set_flat(v)
            rp = residual_vector(model)
            v[k] -= 2 * h
            set_flat(v)
            rm = residual_vector(model)
            cols.append((rp - rm) / (2 * h))
    finally:
        set_flat(flat0)
    return np.stack(cols, axis=1)


def laplace(model, ext_vars, mode="params", ridge=1e-10):
    """Return dict(cov (p_par x p_par, in the model's scaled units), sd, s2, m, p, n_unknowns).

    ``ridge`` (relative to trace(H) / p) is added to the diagonal of H before inversion; the result is the marginal covariance of the
    inferred parameters (the first len(ext_vars) unknowns)."""
    r = residual_vector(model)
    J = jacobian(model, ext_vars, mode)
    m, p = J.shape
    H = J.T @ J
    H = H + ridge * np.trace(H) / p * np.eye(p)
    s2 = float(r @ r) / max(m - p, 1)
    cov_full = s2 * np.linalg.inv(H)
    k = len(ext_vars)
    cov = cov_full[:k, :k]
    cov = 0.5 * (cov + cov.T)
    return {"cov": cov, "sd": np.sqrt(np.clip(np.diag(cov), 0.0, None)), "s2": s2, "m": m, "p": p, "mode": mode,
            "loss": float(r @ r)}
