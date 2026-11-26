"""Predict fields and physics residuals on the selected bodies."""
import argparse
import csv
from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from bodies import list_bodies, train_bodies, test_bodies, load_polygon
from domain import PointCounts, get_domain, fluid_mask, X_IN, X_OUT, Y_MIN, Y_MAX
from model import PINTO_2D
from physics import pde_loss, boundary_loss

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--split', choices=['test', 'train', 'all'], default='test')
    parser.add_argument('--output', type=Path, default=ROOT / 'evaluation')
    parser.add_argument('--chunk-size', type=int, default=4096)
    args = parser.parse_args()

    device = torch.device('cuda:0')
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model = PINTO_2D().to(device)
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    paths = {'train': train_bodies, 'test': test_bodies, 'all': list_bodies}[args.split]()
    args.output.mkdir(parents=True, exist_ok=True)
    np.random.seed(256)
    rows = []
    with torch.inference_mode():
        for path in paths:
            shape_id = int(path.stem.split('_')[1])
            obstacle = load_polygon(path)
            pts, block, boundary, vals, inds, weights = get_domain(obstacle, device, PointCounts(domain=4096))
            pde = sum(float(pde_loss(model, part, block)) * len(part) / len(pts)
                      for part in pts.split(args.chunk_size))
            bc = 0.0
            for start in range(0, len(boundary), args.chunk_size):
                end = start + args.chunk_size
                bc += float(boundary_loss(model, block, boundary[start:end], vals[start:end], inds[start:end], weights[start:end])) * len(boundary[start:end]) / len(boundary)
            rows.append(dict(shape_id=shape_id, pde_mse=pde, bc_mse=bc))

            xx, yy = np.meshgrid(np.linspace(X_IN, X_OUT, 181), np.linspace(Y_MIN, Y_MAX, 51))
            grid = np.column_stack([xx.ravel(), yy.ravel()]).astype(np.float32)
            grid = grid[fluid_mask(grid, obstacle)]
            query = torch.as_tensor(grid, device=device)
            prediction = torch.cat([model(part, block) for part in query.split(args.chunk_size)]).cpu().numpy()
            np.savetxt(args.output / f'polygon_{shape_id}_fields.csv',
                       np.column_stack([grid, prediction]), delimiter=',', header='x,y,u,v,p', comments='')

    with (args.output / 'metrics.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['shape_id', 'pde_mse', 'bc_mse'])
        writer.writeheader()
        writer.writerows(rows)
    print(f'Saved fields and residuals to {args.output}')

if __name__ == '__main__':
    main()
