"""Finite-difference Navier-Stokes objective, fixed Re=50."""
import torch
from domain import FD_STEP, REYNOLDS

def pde_loss(model, domain_pts, block_pts):
    h = FD_STEP
    f = model(domain_pts, block_pts)
    dx, dy = domain_pts.new_tensor([h, 0]), domain_pts.new_tensor([0, h])
    # Evaluate the network at exact offsets; no neighbor search or interpolation.
    xp, xm = model(domain_pts + dx, block_pts), model(domain_pts - dx, block_pts)
    yp, ym = model(domain_pts + dy, block_pts), model(domain_pts - dy, block_pts)
    fx, fy = (xp - xm) / (2 * h), (yp - ym) / (2 * h)
    lap = ((xp - 2 * f + xm) + (yp - 2 * f + ym)) / h**2
    u, v = f[:, 0], f[:, 1]
    eq1 = u * fx[:, 0] + v * fy[:, 0] + fx[:, 2] - lap[:, 0] / REYNOLDS
    eq2 = u * fx[:, 1] + v * fy[:, 1] + fy[:, 2] - lap[:, 1] / REYNOLDS
    eq3 = fx[:, 0] + fy[:, 1]
    return eq1.square().mean() + eq2.square().mean() + eq3.square().mean()

def boundary_loss(model, block_pts, boundary_pts, boundary_vals, boundary_inds, boundary_weight):
    pred = model(boundary_pts, block_pts)
    inds = torch.as_tensor(boundary_inds, dtype=torch.long, device=pred.device)
    selected = pred.gather(1, inds.reshape(-1, 1)).reshape(-1)
    return (boundary_weight.reshape(-1) * (selected - boundary_vals.reshape(-1)).square()).mean()

def physics_loss_ns(model, domain_pts, block_pts, boundary_pts, boundary_vals, boundary_inds, boundary_weight):
    return (pde_loss(model, domain_pts, block_pts),
            boundary_loss(model, block_pts, boundary_pts, boundary_vals, boundary_inds, boundary_weight))
