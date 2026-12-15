"""Navier-Stokes residuals with a per-point Reynolds number.

With s = Re/50 the momentum equations are multiplied by c = min(s, 1) and the
network predicts p~ = c * p:

    Re <= 50:   s (u.grad) u + grad p~ - (1/50) lap u = 0,
    Re >= 50:     (u.grad) u + grad p  - (1/Re) lap u = 0,      div u = 0.

At s = 1 both forms are exactly the objective of ``physics.py`` (Re = 50).
Below it the viscous term keeps a fixed coefficient, so residuals of different
Re have the same scale and p~ stays O(0.1) down to the Stokes limit; above it
the usual convective scaling is kept.
"""
import torch
from domain import FD_STEP
from common import RE0


def losses(model, context, dom, s_dom, bnd, vals, component, s_bnd):
    """Return (pde, bc) mean-squared losses of one body; one network call.

    ``component`` is the one-hot (N,3) mask of the output fixed by each boundary row.
    """
    h, n = FD_STEP, len(dom)
    shifts = dom.new_tensor([[0, 0], [h, 0], [-h, 0], [0, h], [0, -h]])
    stencil = (dom.unsqueeze(0) + shifts.unsqueeze(1)).reshape(-1, 2)
    pts = torch.cat([stencil, bnd])
    s = None if s_dom is None else torch.cat([s_dom.repeat(5), s_bnd])
    out = model.query(pts, context, s)
    f, xp, xm, yp, ym = out[:5 * n].view(5, n, 3)
    fx, fy = (xp - xm) / (2 * h), (yp - ym) / (2 * h)
    lap = ((xp - 2 * f + xm) + (yp - 2 * f + ym)) / h ** 2
    u, v = f[:, 0], f[:, 1]
    if s_dom is None:
        scale = ratio = 1.0
    else:
        scale = s_dom.clamp(max=1.0)      # the momentum equations are multiplied by min(s, 1)
        ratio = scale / s_dom             # 1 for Re <= 50, 50/Re above
    eq1 = scale * (u * fx[:, 0] + v * fy[:, 0]) + fx[:, 2] - lap[:, 0] * ratio / RE0
    eq2 = scale * (u * fx[:, 1] + v * fy[:, 1]) + fy[:, 2] - lap[:, 1] * ratio / RE0
    eq3 = fx[:, 0] + fy[:, 1]
    pde = eq1.square().mean() + eq2.square().mean() + eq3.square().mean()
    # one-hot selection of the constrained component (deterministic on CUDA)
    selected = (out[5 * n:] * component).sum(1)
    bc = (selected - vals).square().mean()
    return pde, bc
