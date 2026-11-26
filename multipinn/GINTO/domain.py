"""Channel [-5,13] x [-2.5,2.5], original coordinates and inlet profile."""
from dataclasses import dataclass
import numpy as np
import torch
from multipinn.geometry.domain_nd import Hypercube
from multipinn.generation.sampler import sample

X_IN, X_OUT, Y_MIN, Y_MAX = -5.0, 13.0, -2.5, 2.5
FD_STEP, REYNOLDS = 1e-2, 50.0

@dataclass(frozen=True)
class PointCounts:
    domain: int = 100_000
    inlet: int = 5_000
    outlet: int = 5_000
    walls: int = 5_000
    obstacle: int = 1_000

def fluid_mask(points, obstacle):
    return ((points[:, 0] > X_IN) & (points[:, 0] < X_OUT)
            & (points[:, 1] > Y_MIN) & (points[:, 1] < Y_MAX)
            & ~obstacle.inside(points))

def stencil_mask(points, obstacle):
    """Keep centers whose four shifted evaluation positions are also fluid."""
    ok = fluid_mask(points, obstacle)
    for shift in ((FD_STEP, 0), (-FD_STEP, 0), (0, FD_STEP), (0, -FD_STEP)):
        ok &= fluid_mask(points + np.asarray(shift, dtype=points.dtype), obstacle)
    return ok

def get_domain(obstacle, device, counts=PointCounts()):
    rect = Hypercube([X_IN, Y_MIN], [X_OUT, Y_MAX])
    interior, remaining = [], counts.domain
    while remaining:
        candidates = rect.random_points(max(remaining, 32), random='Hammersley')
        # Reject invalid centers and draw replacements until the count is met.
        accepted = candidates[stencil_mask(candidates, obstacle)][:remaining]
        interior.append(accepted)
        remaining -= len(accepted)
    def vertical(x, n):
        t = sample(n, 1, 'Hammersley')[:, 0]
        return np.column_stack([np.full(n, x), Y_MIN + (Y_MAX - Y_MIN) * t])
    walls = []
    for y, n in ((Y_MIN, counts.walls // 2), (Y_MAX, counts.walls - counts.walls // 2)):
        if n:
            t = sample(n, 1, 'Hammersley')[:, 0]
            walls.append(np.column_stack([X_IN + (X_OUT - X_IN) * t, np.full(n, y)]))
    inlet, outlet = vertical(X_IN, counts.inlet), vertical(X_OUT, counts.outlet)
    wall = np.concatenate(walls)
    block = obstacle.random_boundary_points(counts.obstacle, random='Hammersley')
    pts = np.concatenate([inlet, inlet, wall, wall, block, block, outlet])
    vals = np.concatenate([1 - 0.16 * inlet[:, 1] ** 2,
                           np.zeros(counts.inlet + 2 * counts.walls + 2 * counts.obstacle + counts.outlet)])
    inds = np.repeat([0, 1, 0, 1, 0, 1, 2],
                     [counts.inlet, counts.inlet, counts.walls, counts.walls,
                      counts.obstacle, counts.obstacle, counts.outlet])
    def tensor(values):
        return torch.as_tensor(values, dtype=torch.float32, device=device).detach()
    return (tensor(np.concatenate(interior)), tensor(block), tensor(pts), tensor(vals),
            torch.as_tensor(inds, dtype=torch.long, device=device), tensor(np.ones(len(vals))))
