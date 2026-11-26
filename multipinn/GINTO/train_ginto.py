"""Train GINTO on one CUDA GPU, bodies 1..12, extended channel, Re=50."""
import argparse
import csv
from dataclasses import asdict
from pathlib import Path
import random
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from bodies import train_bodies, load_polygon
from domain import PointCounts, get_domain
from model import PINTO_2D
from physics import pde_loss, boundary_loss

def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=int, default=100_000)
    parser.add_argument('--output', type=Path, default=ROOT / 'results')
    parser.add_argument('--chunk-size', type=int, default=4096)
    parser.add_argument('--save-every', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=256)
    for name, value in asdict(PointCounts()).items():
        parser.add_argument('--n-' + name, type=int, default=value)
    return parser.parse_args()

def train(args):
    device = torch.device('cuda:0')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    model = PINTO_2D().to(device)

    pool = train_bodies()
    counts = PointCounts(**{name: getattr(args, 'n_' + name) for name in asdict(PointCounts())})
    domains = []
    for shape_id, path in enumerate(pool, start=1):
        np.random.seed(args.seed + shape_id)
        domains.append(get_domain(load_polygon(path), device, counts))

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, betas=(0.99, 0.999))
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.9999)
    args.output.mkdir(parents=True, exist_ok=True)

    with (args.output / 'history.csv').open('w', newline='') as history:
        writer = csv.writer(history)
        writer.writerow(['epoch', 'pde', 'bc', 'total', 'lr'])
        for epoch in range(1, args.epochs + 1):
            optimizer.zero_grad(set_to_none=True)
            totals = torch.zeros(2, device=device)
            for pts, block, boundary, vals, inds, weights in domains:
                # Visit ALL domain points each epoch, one query chunk at a time.
                # Every chunk uses the complete obstacle surface as context.
                for part in pts.split(args.chunk_size):
                    weight = len(part) / len(pts) / len(pool)
                    loss = pde_loss(model, part, block)
                    (loss * weight).backward()
                    totals[0] += loss.detach() * weight
                for start in range(0, len(boundary), args.chunk_size):
                    end = start + args.chunk_size
                    weight = len(boundary[start:end]) / len(boundary) / len(pool)
                    loss = boundary_loss(model, block, boundary[start:end], vals[start:end], inds[start:end], weights[start:end])
                    (loss * weight).backward()
                    totals[1] += loss.detach() * weight
            # Accumulate over every chunk and all 12 bodies, then update once.
            optimizer.step()
            scheduler.step()

            pde, bc = totals.tolist()
            writer.writerow([epoch, pde, bc, pde + bc, optimizer.param_groups[0]['lr']])
            history.flush()
            if epoch == 1 or epoch % 100 == 0 or epoch == args.epochs:
                print(f'epoch={epoch} pde={pde:.6g} bc={bc:.6g}', flush=True)
            if epoch % args.save_every == 0 or epoch == args.epochs:
                checkpoint = dict(state_dict=model.state_dict(), optimizer=optimizer.state_dict(),
                                  scheduler=scheduler.state_dict(), epoch=epoch, seed=args.seed)
                torch.save(checkpoint, args.output / f'mod_{epoch}.pth')
                torch.save(checkpoint, args.output / 'last.pth')

if __name__ == '__main__':
    train(arguments())
