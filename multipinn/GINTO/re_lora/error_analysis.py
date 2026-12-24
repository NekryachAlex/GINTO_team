"""Structure of the error of trained networks (inference only).

    python GINTO/re_lora/error_analysis.py lora_r4 scratch_input base

1. Velocity error by distance to the obstacle, training bodies against unseen ones.
2. Pressure error split into a constant shift, a linear trend along the channel
   and the rest; the pressure recovered from the predicted velocities by a
   least-squares integration of the momentum equation; and the network pressure
   whose level and slope along the channel are taken from the recovered one.
"""
import argparse
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
import torch

import common
from common import RE0, TRAIN_IDS, TEST_IDS
from bodies import list_bodies, load_vertices
from domain import FD_STEP, X_OUT
from evaluate_re import predict
from fem_reference import GRID_STEP, load_reference, segment_distance
import points
from train_re import load_run

BANDS = ((0.0, 0.25), (0.25, 0.5), (0.5, 1.0), (1.0, 99.0))


@torch.no_grad()
def pressure_gradient(model, context, grid, re):
    """grad p from the predicted velocity: -(u.grad)u + lap(u)/Re, network derivatives as in the loss."""
    h = FD_STEP
    shifts = grid.new_tensor([[0, 0], [h, 0], [-h, 0], [0, h], [0, -h]])
    f, xp, xm, yp, ym = (predict(model, context, grid + shift, re)[:, :2] for shift in shifts)
    fx, fy = (xp - xm) / (2 * h), (yp - ym) / (2 * h)
    lap = (xp + xm + yp + ym - 4 * f) / h ** 2
    convection = f[:, :1] * fx + f[:, 1:2] * fy
    return (-convection + lap / re).double().cpu().numpy()


def integrate_gradient(grid, gradient):
    """Least-squares pressure on the grid nodes from its gradient; p = 0 at the outlet."""
    index = {(round(x / GRID_STEP), round(y / GRID_STEP)): i for i, (x, y) in enumerate(grid)}
    rows, cols, vals, rhs = [], [], [], []
    for (ix, iy), i in index.items():
        for axis, neighbour in ((0, (ix + 1, iy)), (1, (ix, iy + 1))):
            j = index.get(neighbour)
            if j is not None:        # p_j - p_i = mean gradient * step
                rows += [len(rhs)] * 2
                cols += [j, i]
                vals += [1.0, -1.0]
                rhs.append(0.5 * (gradient[i, axis] + gradient[j, axis]) * GRID_STEP)
    last = round((X_OUT - GRID_STEP) / GRID_STEP)
    for (ix, iy), i in index.items():
        if ix == last:               # one step from the outlet, where p = 0
            rows.append(len(rhs))
            cols.append(i)
            vals.append(1.0)
            rhs.append(-gradient[i, 0] * GRID_STEP)
    system = coo_matrix((vals, (rows, cols)), shape=(len(rhs), len(grid))).tocsr()
    return spsolve((system.T @ system).tocsc(), system.T @ np.array(rhs))


def relative(error, reference):
    return 100 * np.linalg.norm(error) / np.linalg.norm(reference)


@torch.no_grad()
def analyse(name, device, reynolds):
    model, config = load_run(name, device)
    obstacles = points.obstacles(device, TRAIN_IDS + TEST_IDS)
    band = {split: np.zeros((len(reynolds), len(BANDS), 3)) for split in ('train', 'test')}
    pressure = {split: np.zeros((len(reynolds), 6)) for split in ('train', 'test')}
    for body_id in TRAIN_IDS + TEST_IDS:
        split = 'train' if body_id in TRAIN_IDS else 'test'
        grid, reference, ref_re = load_reference(body_id, config['range'])
        distance = segment_distance(grid.astype(np.float64), load_vertices(list_bodies()[body_id - 1]))
        context = model.geometry(obstacles[body_id])
        points_t = torch.as_tensor(grid, device=device)
        for k, re in enumerate(reynolds):
            truth = reference[ref_re.index(float(re))].astype(np.float64)
            pred = predict(model, context, points_t, re).double().cpu().numpy()
            velocity_error = ((pred[:, :2] - truth[:, :2]) ** 2).sum(1)
            for b, (low, high) in enumerate(BANDS):
                inside = (distance >= low) & (distance < high)
                band[split][k, b] += [velocity_error[inside].sum() / velocity_error.sum(), inside.mean(),
                                      np.sqrt(velocity_error[inside].mean())]
            error = pred[:, 2] - truth[:, 2]
            ones_x = np.column_stack([np.ones(len(grid)), grid[:, 0]])
            no_trend = error - ones_x @ np.linalg.lstsq(ones_x, error, rcond=None)[0]
            far = distance >= 1.0
            recovered = integrate_gradient(grid, pressure_gradient(model, context, points_t, re))
            # network pressure with its level and slope along the channel taken from the recovered one
            gap = pred[:, 2] - recovered
            levelled = pred[:, 2] - ones_x @ np.linalg.lstsq(ones_x, gap, rcond=None)[0]
            pressure[split][k] += [relative(error, truth[:, 2]), relative(error - error.mean(), truth[:, 2]),
                                   relative(no_trend, truth[:, 2]), relative(error[far], truth[far, 2]),
                                   relative(recovered - truth[:, 2], truth[:, 2]),
                                   relative(levelled - truth[:, 2], truth[:, 2])]
    for split, count in (('train', len(TRAIN_IDS)), ('test', len(TEST_IDS))):
        band[split] /= count
        pressure[split] /= count
    return band, pressure


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument('names', nargs='+')
    parser.add_argument('--re', type=int, nargs='+', default=[10, 20, 30, 40, 50])
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    for name in args.names:
        band, pressure = analyse(name, torch.device(args.device), args.re)
        print(f'\n== {name}: velocity error by distance to the obstacle '
              f'(share of squared error % / share of points % / RMS error)')
        print('split  Re   ' + '   '.join(f'd {low:g}-{high:g}'.ljust(18) for low, high in BANDS))
        for split in ('train', 'test'):
            for k, re in enumerate(args.re):
                print(f'{split:5s} {re:3d}   ' + '   '.join(
                    f'{100 * s:4.0f} /{100 * n:4.1f} / {r:.4f}' for s, n, r in band[split][k]))
        print(f'== {name}: pressure, relative L2 error %')
        print('split  Re    total   no shift   no shift+trend   far field (d>1)   recovered from velocity   network, level from recovered')
        for split in ('train', 'test'):
            for k, re in enumerate(args.re):
                print(f'{split:5s} {re:3d}  ' + '   '.join(f'{v:8.1f}' for v in pressure[split][k]))


if __name__ == '__main__':
    main()
