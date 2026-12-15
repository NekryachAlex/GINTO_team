"""Fixed collocation sets: generated once, loaded by every run.

    python GINTO/re_lora/points.py            # build the files, print their sha256

One file per Reynolds range (``re1-50.npz``, ``re10-150.npz``). For each of the
15 bodies it holds the interior points, the obstacle points, the boundary
points with their targets, and one Reynolds number per point (s = Re/50,
stratified uniform over the range). The coordinates come from the repository
generator ``domain.get_domain`` with the repository seeding (``seed + body id``)
and are identical in both files; only the Reynolds numbers differ.
``val.npz`` holds independent points for residual checks.

The sha256 of each set is pinned below and verified on every load.
"""
from dataclasses import asdict
import hashlib
import json
import numpy as np
import torch

import common
from common import POINTS, RANGES, RE0, SEED
from bodies import list_bodies, load_polygon
from domain import PointCounts, get_domain

TRAIN_COUNTS = PointCounts(domain=50_000, inlet=2_500, outlet=2_500, walls=2_500, obstacle=500)
VAL_COUNTS = PointCounts(domain=8_192, inlet=512, outlet=512, walls=512, obstacle=500)
VAL_SEED = SEED + 10_000
# sha256 of the arrays produced with requirements-team.txt
EXPECTED = {'re1-50': '2781af5316caf73cffd783a9de0f6d4aa8970b5e8c8ef5977b65e60e6068cb6a',
            're10-150': '6f004cdf1e842e7d7ca9507ed804388b35ee93e1a0c06b89b8e41b361d51924c',
            'val': '631c403b1221445e58faa7c6be05177fcabd424b82b67bdb77c29c967b273557'}


def stratified_s(n, rng, re_range):
    """n values of s = Re/50, one per equal-width stratum of the Re range, in random order."""
    low, high = re_range.low / RE0, re_range.high / RE0
    u = (rng.permutation(n) + rng.random(n)) / n
    return (low + (high - low) * u).astype(np.float32)


def build(seed, counts, re_range):
    data = {}
    for body_id, path in enumerate(list_bodies(), start=1):
        np.random.seed(seed + body_id)
        dom, obs, bnd, vals, inds, _ = get_domain(load_polygon(path), 'cpu', counts)
        rng = np.random.default_rng([seed, body_id])
        arrays = dict(dom=dom.numpy(), obs=obs.numpy(), bnd=bnd.numpy(), val=vals.numpy(),
                      ind=inds.numpy(), s_dom=stratified_s(len(dom), rng, re_range),
                      s_bnd=stratified_s(len(bnd), rng, re_range))
        data.update({f'b{body_id}_{key}': value for key, value in arrays.items()})
    return data


def digest(data):
    sha = hashlib.sha256()
    for key in sorted(data):
        sha.update(key.encode())
        sha.update(np.ascontiguousarray(data[key]).tobytes())
    return sha.hexdigest()


def load(name, device, body_ids):
    """{body_id: dict of tensors} and the sha256 of the set; fails if it is not the pinned one."""
    with np.load(POINTS / f'{name}.npz') as handle:
        data = {key: handle[key] for key in handle.files}
    found = digest(data)
    assert found == EXPECTED[name], f'{name}.npz differs from the pinned collocation set'
    bodies = {}
    for body_id in body_ids:
        body = {key: torch.as_tensor(data[f'b{body_id}_{key}'], device=device)
                for key in ('dom', 'obs', 'bnd', 'val', 'ind', 's_dom', 's_bnd')}
        body['ind'] = body['ind'].long()
        bodies[body_id] = body
    return bodies, found


def obstacles(device, body_ids):
    """Obstacle point clouds (the geometry input of the network), the same in every set."""
    bodies, _ = load('re1-50', device, body_ids)
    return {body_id: body['obs'] for body_id, body in bodies.items()}


def main():
    POINTS.mkdir(parents=True, exist_ok=True)
    manifest, coordinates = {}, {}
    sets = [(name, SEED, TRAIN_COUNTS, re_range) for name, re_range in RANGES.items()]
    sets.append(('val', VAL_SEED, VAL_COUNTS, RANGES['re1-50']))      # its Reynolds numbers are not used
    for name, seed, counts, re_range in sets:
        data = build(seed, counts, re_range)
        np.savez(POINTS / f'{name}.npz', **data)
        manifest[name] = dict(sha256=digest(data), seed=seed, counts=asdict(counts), bodies=15)
        coordinates[name] = digest({k: v for k, v in data.items() if '_s_' not in k})
        print(name, manifest[name]['sha256'], 'ok' if manifest[name]['sha256'] == EXPECTED[name] else 'CHANGED')
    assert len({coordinates[name] for name in RANGES}) == 1, 'the ranges must share the coordinates'
    (POINTS / 'manifest.json').write_text(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
