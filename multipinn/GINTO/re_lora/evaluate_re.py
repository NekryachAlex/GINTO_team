"""Errors against the FEM reference and physics residuals of finished runs.

    python GINTO/re_lora/evaluate_re.py lora_r4 scratch_input      # writes runs/<name>/metrics.csv

For every body (1-12 train, 13-15 unseen) and every Reynolds number of the
reference: relative L2 errors of u, v, p on the uniform 0.05 grid, and the PDE
and boundary residuals on the fixed validation points. A network without Re
input is evaluated as is at every Re. ``--range`` evaluates a run on the
reference of the other Reynolds range (written to ``metrics_<range>.csv``).
"""
import argparse
import csv
import torch
from torch.nn import functional as F

import common
from common import RANGES, RE0, RUNS, TRAIN_IDS, TEST_IDS
from fem_reference import load_reference
from physics_re import losses
import points
from train_re import load_run

FIELDS = ['body', 'split', 're', 'err_u', 'err_v', 'err_p', 'pde', 'bc']


@torch.no_grad()
def predict(model, context, grid, re, chunk=200_000):
    """Physical u, v, p at grid points for one Reynolds number."""
    s = torch.full((len(grid),), re / RE0, device=grid.device)
    out = torch.cat([model.query(g, context, t) for g, t in zip(grid.split(chunk), s.split(chunk))])
    out[:, 2] /= min(re / RE0, 1.0)  # p = p~ / min(s, 1)
    return out


@torch.no_grad()
def evaluate(name, device, allow_unfinished=False, re_range=None):
    """``re_range``: the reference to compare with; default: the range the run was trained on."""
    model, config = load_run(name, device, allow_unfinished)
    re_range = re_range or config['range']
    obstacles = points.obstacles(device, TRAIN_IDS + TEST_IDS)
    val, _ = points.load('val', device, TRAIN_IDS + TEST_IDS)
    rows = []
    for body_id in TRAIN_IDS + TEST_IDS:
        grid, fields, reynolds = load_reference(body_id, re_range)
        grid = torch.as_tensor(grid, device=device)
        fields = torch.as_tensor(fields, device=device)
        context = model.geometry(obstacles[body_id])
        v = val[body_id]
        component = F.one_hot(v['ind'], 3).float()
        for index, re in enumerate(reynolds):
            diff = predict(model, context, grid, re) - fields[index]
            err = (diff.norm(dim=0) / fields[index].norm(dim=0)).tolist()
            s_dom = torch.full_like(v['s_dom'], re / RE0)
            s_bnd = torch.full_like(v['s_bnd'], re / RE0)
            pde, bc = losses(model, context, v['dom'], s_dom, v['bnd'], v['val'], component, s_bnd)
            rows.append(dict(body=body_id, split='train' if body_id in TRAIN_IDS else 'test', re=re,
                             err_u=err[0], err_v=err[1], err_p=err[2], pde=pde.item(), bc=bc.item()))
    file = 'metrics.csv' if re_range == config['range'] else f'metrics_{re_range}.csv'
    with (RUNS / name / file).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def table(rows):
    """Mean over bodies for each split and Re."""
    lines = ['split   Re   err_u   err_v   err_p     pde       bc']
    for split in ('train', 'test'):
        for re in sorted({r['re'] for r in rows}):
            sel = [r for r in rows if r['split'] == split and r['re'] == re]
            mean = {k: sum(r[k] for r in sel) / len(sel) for k in FIELDS[3:]}
            lines.append(f"{split:5s} {re:4.0f}  {mean['err_u']:.4f}  {mean['err_v']:.4f}  "
                         f"{mean['err_p']:.4f}  {mean['pde']:.2e}  {mean['bc']:.2e}")
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument('names', nargs='+')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--allow-unfinished', action='store_true')
    parser.add_argument('--range', choices=list(RANGES), default=None,
                        help='reference of this Reynolds range instead of the one the run was trained on')
    args = parser.parse_args()
    for name in args.names:
        print(f'== {name}')
        print(table(evaluate(name, torch.device(args.device), args.allow_unfinished, args.range)), flush=True)


if __name__ == '__main__':
    main()
