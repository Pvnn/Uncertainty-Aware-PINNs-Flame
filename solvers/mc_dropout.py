"""MC-dropout baseline for parameter inference (a comparison for the warm-started ensemble, Module 3).

Network: dropout on the last hidden layer's features, with ONE mask per forward pass shared by all collocation and observation
points (shape (1, H)). One mask therefore defines one smooth sub-network, and the PDE derivatives with respect to x are
unaffected by it (the mask does not depend on x). The layer is installed by wrapping ``net.linears[-1]`` (no change to
``utils/networks.py``); in eval mode the layer is the identity. Train with ``fast_pinn.py --dropout p``.

Parameters: the inferred parameters (Lambda, E_a, ...) are ordinary trainable variables, not network outputs, so a stochastic
forward pass alone gives no spread for them. The estimator used here (our adaptation, to be described as such in the paper): for
each of T masks, freeze the network weights, fix the mask, and re-optimise ONLY the inferred parameters on the same loss and
training points (L-BFGS, starting from the trained values). The T results are the MC-dropout samples; their mean and standard
deviation (or quantiles) form the interval. Cost: T x a few hundred loss evaluations, no network retraining.
"""
import deepxde as dde
import numpy as np
import torch


class FeatureDropout(torch.nn.Module):
    def __init__(self, p, features):
        super().__init__()
        if not 0.0 <= p < 1.0:
            raise ValueError("p must be in [0, 1)")
        self.p, self.features = float(p), int(features)
        self._fixed = None
        self.enabled = True  # False: identity even in training mode (used to give L-BFGS a deterministic objective)

    def fix(self, seed):
        """Use one reproducible mask until ``release()`` is called."""
        g = torch.Generator(device="cpu").manual_seed(int(seed))  # the mask is drawn on the CPU (the default device may be CUDA)
        self._fixed = (torch.rand(1, self.features, generator=g, dtype=torch.float64, device="cpu") >= self.p).to(torch.float64) / (1.0 - self.p)

    def release(self):
        self._fixed = None

    def forward(self, x):
        if not self.training or not self.enabled or self.p == 0.0:
            return x
        mask = self._fixed
        if mask is None:
            mask = (torch.rand(1, self.features, dtype=x.dtype, device=x.device) >= self.p).to(x.dtype) / (1.0 - self.p)
        return x * mask.to(device=x.device, dtype=x.dtype)


class DropoutPause(dde.callbacks.Callback):
    """L-BFGS needs a fixed objective, so dropout is switched off for its whole run (random masks would make every function
    evaluation different). Dropout is active in the Adam phase and, afterwards, for the MC samples (``parameter_samples``)."""
    lbfgs_only = True  # train_hybrid hands this callback to the L-BFGS phase only

    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def on_train_begin(self):
        self.layer.enabled = False

    def on_train_end(self):
        self.layer.enabled = True


def install_dropout(net, p):
    """Wrap the output layer of ``net`` so that its input features pass through ``FeatureDropout(p)``. Returns the layer."""
    if p <= 0.0:
        return None
    last = net.linears[-1]
    layer = FeatureDropout(p, last.in_features if hasattr(last, "in_features") else last.weight.shape[1])
    net.linears[-1] = torch.nn.Sequential(layer, last)
    return layer


def _dropout_layer(net):
    for m in net.modules():
        if isinstance(m, FeatureDropout):
            return m
    raise ValueError("the network has no FeatureDropout layer (train with --dropout p)")


def parameter_samples(model, ext_vars, n_samples=30, seed=0, max_iter=100, lr=1.0, return_info=False):
    """T parameter vectors, one per dropout mask (see module docstring).

    ``model``: a trained ``dde.Model`` (its ``train_state`` holds the training points); ``ext_vars``: the trainable parameter
    tensors (scaled units, as stored in the model). The parameters are restored to their trained values before returning.
    Returns an array of shape (n_ok, len(ext_vars)) in the model's (scaled) units; the caller converts to physical units.

    L-BFGS with the strong-Wolfe line search can step to parameter values at which the residual is not finite (found on Case 1: 2 of 4
    masks). A mask is then retried from the trained values with the step length reduced 10 and 100 times; a mask that still fails is
    dropped and counted (``return_info=True`` returns ``(samples, {"failed": n, "retried": n})``). All masks failing raises."""
    net = model.net
    layer = _dropout_layer(net)
    ts = model.train_state
    saved = [v.detach().clone() for v in ext_vars]
    layer.enabled = True
    frozen = [p for p in net.parameters() if p.requires_grad]
    for p in frozen:
        p.requires_grad_(False)
    out, failed, retried = [], 0, 0

    def closure_for(opt):
        def closure():
            opt.zero_grad()
            loss = model.outputs_losses_train(ts.X_train, ts.y_train, ts.train_aux_vars)[1].sum()
            loss.backward()
            return loss
        return closure

    try:
        net.train(True)
        for t in range(n_samples):
            layer.fix(seed * 100003 + t)
            ok = False
            for k, lr_try in enumerate((lr, lr * 0.1, lr * 0.01)):
                with torch.no_grad():
                    for v, s in zip(ext_vars, saved):
                        v.copy_(s)
                opt = torch.optim.LBFGS(ext_vars, lr=lr_try, max_iter=max_iter, line_search_fn="strong_wolfe")
                try:
                    opt.step(closure_for(opt))
                except Exception:  # a non-finite loss can raise inside the line search
                    pass
                vals = [float(v.detach()) for v in ext_vars]
                if np.all(np.isfinite(vals)):
                    final = float(model.outputs_losses_train(ts.X_train, ts.y_train, ts.train_aux_vars)[1].sum().detach())  # PDE terms need autograd
                    if np.isfinite(final):
                        ok = True
                        retried += int(k > 0)
                        break
            if ok:
                out.append(vals)
            else:
                failed += 1
    finally:
        layer.release()
        for p in frozen:
            p.requires_grad_(True)
        with torch.no_grad():
            for v, s in zip(ext_vars, saved):
                v.copy_(s)
    if not out:
        raise RuntimeError("every dropout mask failed to give finite parameters")
    arr = np.array(out)
    return (arr, {"failed": failed, "retried": retried}) if return_info else arr
