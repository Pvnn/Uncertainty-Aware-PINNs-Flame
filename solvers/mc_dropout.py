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
import numpy as np
import torch


class FeatureDropout(torch.nn.Module):
    def __init__(self, p, features):
        super().__init__()
        if not 0.0 <= p < 1.0:
            raise ValueError("p must be in [0, 1)")
        self.p, self.features = float(p), int(features)
        self._fixed = None

    def fix(self, seed):
        """Use one reproducible mask until ``release()`` is called."""
        g = torch.Generator().manual_seed(int(seed))
        self._fixed = (torch.rand(1, self.features, generator=g, dtype=torch.float64) >= self.p).to(torch.float64) / (1.0 - self.p)

    def release(self):
        self._fixed = None

    def forward(self, x):
        if not self.training or self.p == 0.0:
            return x
        mask = self._fixed
        if mask is None:
            mask = (torch.rand(1, self.features, dtype=x.dtype, device=x.device) >= self.p).to(x.dtype) / (1.0 - self.p)
        return x * mask.to(device=x.device, dtype=x.dtype)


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


def parameter_samples(model, ext_vars, n_samples=30, seed=0, max_iter=100, lr=1.0):
    """T parameter vectors, one per dropout mask (see module docstring).

    ``model``: a trained ``dde.Model`` (its ``train_state`` holds the training points); ``ext_vars``: the trainable parameter
    tensors (scaled units, as stored in the model). The parameters are restored to their trained values before returning.
    Returns an array of shape (n_samples, len(ext_vars)) in the model's (scaled) units; the caller converts to physical units.
    """
    net = model.net
    layer = _dropout_layer(net)
    ts = model.train_state
    saved = [v.detach().clone() for v in ext_vars]
    frozen = [p for p in net.parameters() if p.requires_grad]
    for p in frozen:
        p.requires_grad_(False)
    out = []
    try:
        net.train(True)
        for t in range(n_samples):
            layer.fix(seed * 100003 + t)
            with torch.no_grad():
                for v, s in zip(ext_vars, saved):
                    v.copy_(s)
            opt = torch.optim.LBFGS(ext_vars, lr=lr, max_iter=max_iter, line_search_fn="strong_wolfe")

            def closure():
                opt.zero_grad()
                loss = model.outputs_losses_train(ts.X_train, ts.y_train, ts.train_aux_vars)[1].sum()
                loss.backward()
                return loss

            opt.step(closure)
            out.append([float(v.detach()) for v in ext_vars])
    finally:
        layer.release()
        for p in frozen:
            p.requires_grad_(True)
        with torch.no_grad():
            for v, s in zip(ext_vars, saved):
                v.copy_(s)
    return np.array(out)
