"""Module 2.1: vectorized autodiff for the Case 3 (counterflow) PDE residuals.

Replaces the 23 separate ``dde.grad.jacobian`` / ``dde.grad.hessian`` calls in
``counterflow_prem/src/configs/case_ctf_pre.py::Case.ode`` (each one a separate reverse-mode backward
pass with ``create_graph=True``) by forward-mode ``torch.func.jvp``.

Why forward mode (the task text suggested vjp/vmap):
    The network input x is one-dimensional and every collocation point depends only on its own x.
    One jvp with a tangent of ones therefore returns d/dx of *every* output at *every* point in a single
    sweep, whereas reverse mode needs one backward pass per output column.

Two engines, same residuals (to rounding), same interface as ``Case.ode(x, uVTYs)``:

    VectorizedCtfOde (v0)    nested jvp over the whole bundle [network outputs, rho, mu, lam, Xs, W, D'km].
                             Simple, but the expensive property functions (mu, lam, D'km) end up inside two
                             stacked forward sweeps although they only ever need a first derivative.

    VectorizedCtfOdeV1 (v1)  double sweep only over the cheap part [network outputs, Xs, W] (gives all first and
                             second derivatives needed), then ONE single-level jvp through the expensive
                             properties f(T, Ys) = [rho, mu, lam, D'km] with tangent (T_x, Ys_x).
                             d(js)/dx is assembled by the product rule from rho_x, W_x, D'km_x, Xs_x, Xs_xx.

The thermochemistry that needs no derivative (cps, cp, wdot, wTdot) is evaluated once on primal values.
"""
import time

import torch


class _CtfOdeBase:
    """Shared plumbing: holds case/net/gas, assembles residuals from derivative pieces."""

    def __init__(self, case, net):
        self.case = case
        self.net = net
        self.args = case.args
        self.gas1d = case.args.gas1d
        self.n_spe = case.args.gas.n_species
        assert self.n_spe == 5, "column layout assumes the 5-species 1S_CH4_MP1 mechanism"

    def _assemble(self, t_ode0, x, u, V, T, Ys, rho, mu, lam, u_x, V_x, T_x, Ys_x, rho_x, mu_x, lam_x,
                  V_xx, T_xx, js, js_x):
        case, args, g, n_spe = self.case, self.args, self.gas1d, self.n_spe
        scale_u, scale_V, scale_T = args.scales["u"], args.scales["V"], args.scales["T"]
        scale_Ys = torch.tensor(args.scales["Ys"], dtype=x.dtype)
        scale_x = args.scales["x"]

        cps = g.cal_cps(T)
        cp = g.cal_cp(T, Ys)
        wdot = g.cal_omega_dot_mass(T, Ys)
        wTdot = g.cal_omegaT_dot(T, Ys)
        j_cp_sum = torch.sum(js * cps, dim=-1, keepdim=True)

        pCurv = case.pCurv_infe_s / args.scales["pCurv"] if "pCurv" in args.infer_paras else case.pCurv_refe

        continuity = (rho * u_x + u * rho_x) + 2 * rho * V
        momentum_r = rho * u * V_x + rho * V ** 2 + pCurv - (mu * V_xx + mu_x * V_x)
        energy = rho * u * cp * T_x - (lam * T_xx + lam_x * T_x) + j_cp_sum * T_x - wTdot
        species = rho * u * Ys_x + js_x - wdot

        continuity *= scale_u / scale_x
        momentum_r *= scale_u * scale_V / scale_x
        energy *= scale_u * scale_T / scale_x / 1000
        species *= scale_u * scale_Ys / scale_x
        res = [continuity, momentum_r, energy] + [species[:, k: k + 1] for k in range(n_spe)]
        if getattr(args, "profiler", None) is not None:
            args.profiler.record_ode_eval(time.perf_counter() - t_ode0)
        return res


class VectorizedCtfOde(_CtfOdeBase):
    """v0: nested jvp over the whole bundle.

    ``uVTYs`` (the network output DeepXDE passes in) is ignored; the network is re-evaluated inside the jvp,
    because the derivatives need the network as a function of x (~1% of step time in the Case 3 profile).
    Columns of base(): 0 u | 1 V | 2 T | 3:8 Ys | 8 rho | 9 mu | 10 lam | 11:16 Xs | 16 W | 17:22 D'km
    """

    def __init__(self, case, net):
        super().__init__(case, net)
        self._nb = 8 + 3 + self.n_spe + 1 + self.n_spe

    def _base(self, xx):
        g = self.gas1d
        uVTYs = self.net(xx)
        T, Ys = uVTYs[:, 2:3], uVTYs[:, 3:]
        return torch.cat([uVTYs,
                          g.cal_rho(T, Ys), g.cal_mu(T, Ys), g.cal_lam(T, Ys),
                          g.cal_Xs(Ys), g.cal_W(Ys), g.cal_Dkms_apo(T, Ys)], dim=1)

    def __call__(self, x, uVTYs=None):
        t_ode0 = time.perf_counter()
        g, nb = self.gas1d, self._nb
        ones = torch.ones_like(x)

        def h(xx):
            p, t = torch.func.jvp(self._base, (xx,), (ones,))
            rho, W, Dkm, Ys = p[:, 8:9], p[:, 16:17], p[:, 17:], p[:, 3:8]
            js = -rho * (g.Ws / W) * Dkm * t[:, 11:16]  # t[:, 11:16] = Xs_x
            js = js - Ys * torch.sum(js, dim=-1, keepdim=True)
            return torch.cat([p, t, js], dim=1)

        out, dout = torch.func.jvp(h, (x,), (ones,))
        p, t, js = out[:, :nb], out[:, nb:2 * nb], out[:, 2 * nb:]
        V_xx, T_xx, js_x = dout[:, nb + 1:nb + 2], dout[:, nb + 2:nb + 3], dout[:, 2 * nb:]
        return self._assemble(
            t_ode0, x,
            u=p[:, 0:1], V=p[:, 1:2], T=p[:, 2:3], Ys=p[:, 3:8], rho=p[:, 8:9], mu=p[:, 9:10], lam=p[:, 10:11],
            u_x=t[:, 0:1], V_x=t[:, 1:2], T_x=t[:, 2:3], Ys_x=t[:, 3:8],
            rho_x=t[:, 8:9], mu_x=t[:, 9:10], lam_x=t[:, 10:11],
            V_xx=V_xx, T_xx=T_xx, js=js, js_x=js_x)


class VectorizedCtfOdeV1(_CtfOdeBase):
    """v1: double sweep on the cheap part only, single sweep through the expensive properties.

    Cheap bundle a(x) columns: 0 u | 1 V | 2 T | 3:8 Ys | 8:13 Xs | 13 W        (NA = 14)
    Stage A: inner jvp -> first derivatives t of a;  outer jvp -> second derivatives tt of a.
    Stage B: f(T, Ys) = [rho, mu, lam, D'km(5)];  one jvp with tangent (T_x, Ys_x) -> props and props_x.
    Stage C: product rule for js_x:
        q   = -rho (Ws/W) D'km Xs_x                      js = q - Ys sum_k(q)
        q_x = -[rho_x (Ws/W) D'km Xs_x - rho Ws W_x/W^2 D'km Xs_x + rho (Ws/W) D'km_x Xs_x
                + rho (Ws/W) D'km Xs_xx]
        js_x = q_x - Ys_x sum(q) - Ys sum(q_x)
    """
    NA = 14

    def _cheap(self, xx):
        uVTYs = self.net(xx)
        Ys = uVTYs[:, 3:]
        g = self.gas1d
        return torch.cat([uVTYs, g.cal_Xs(Ys), g.cal_W(Ys)], dim=1)

    def _props(self, T, Ys):
        g = self.gas1d
        return torch.cat([g.cal_rho(T, Ys), g.cal_mu(T, Ys), g.cal_lam(T, Ys), g.cal_Dkms_apo(T, Ys)], dim=1)

    def __call__(self, x, uVTYs=None):
        t_ode0 = time.perf_counter()
        g, NA = self.gas1d, self.NA
        ones = torch.ones_like(x)

        # ---- Stage A: values, first and second derivatives of the cheap bundle
        def hA(xx):
            p, t = torch.func.jvp(self._cheap, (xx,), (ones,))
            return torch.cat([p, t], dim=1)

        outA, doutA = torch.func.jvp(hA, (x,), (ones,))
        p, t, tt = outA[:, :NA], outA[:, NA:], doutA[:, NA:]
        u, V, T, Ys, Xs, W = p[:, 0:1], p[:, 1:2], p[:, 2:3], p[:, 3:8], p[:, 8:13], p[:, 13:14]
        u_x, V_x, T_x, Ys_x, Xs_x, W_x = t[:, 0:1], t[:, 1:2], t[:, 2:3], t[:, 3:8], t[:, 8:13], t[:, 13:14]
        V_xx, T_xx, Xs_xx = tt[:, 1:2], tt[:, 2:3], tt[:, 8:13]

        # ---- Stage B: expensive properties, one single-level jvp along the flame-coordinate direction
        props, props_x = torch.func.jvp(self._props, (T, Ys), (T_x, Ys_x))
        rho, mu, lam, Dkm = props[:, 0:1], props[:, 1:2], props[:, 2:3], props[:, 3:8]
        rho_x, mu_x, lam_x, Dkm_x = props_x[:, 0:1], props_x[:, 1:2], props_x[:, 2:3], props_x[:, 3:8]

        # ---- Stage C: diffusion flux and its x-derivative by the product rule
        c = g.Ws / W                                    # (n, 5)
        c_x = -g.Ws * W_x / W ** 2                      # d(Ws/W)/dx
        q = -rho * c * Dkm * Xs_x
        q_x = -(rho_x * c * Dkm * Xs_x + rho * c_x * Dkm * Xs_x + rho * c * Dkm_x * Xs_x
                + rho * c * Dkm * Xs_xx)
        S, S_x = torch.sum(q, dim=-1, keepdim=True), torch.sum(q_x, dim=-1, keepdim=True)
        js = q - Ys * S
        js_x = q_x - Ys_x * S - Ys * S_x

        return self._assemble(t_ode0, x, u, V, T, Ys, rho, mu, lam, u_x, V_x, T_x, Ys_x, rho_x, mu_x, lam_x,
                              V_xx, T_xx, js, js_x)


def make_ode(case, net, engine="v1"):
    """Return a plain two-argument ``ode(x, outputs)`` function for ``dde.data.PDE``.

    DeepXDE decides how to call the PDE function from its argument count (``get_num_args``), and binds it when
    the data object is constructed, so this must be passed to ``dde.data.PDE(...)`` instead of ``case.ode``;
    assigning to ``case.ode`` after the data object exists has no effect.

    engine: "orig" (the original 23-call ``case.ode``), "v0" or "v1".
    """
    if engine == "orig":
        return case.ode
    eng = {"v0": VectorizedCtfOde, "v1": VectorizedCtfOdeV1}[engine](case, net)

    def ode(x, outputs):
        return eng(x, outputs)

    return ode
