"""Errors against an external reference: COMSOL solutions at the nodes of its own mesh.

The data are not part of the repository. The folder must hold ``manifest.csv``
(columns body, Re, field_file) and one CSV per case with x, y, u, v, p at the
mesh nodes; the bodies and the boundary conditions are those of this study.

    python -I GINTO/re_lora/comsol.py --data DIR --fem re150_lora_r8_e10k re150_scratch_input

``--fem`` also compares our FEM reference with COMSOL at the same nodes (the
FEM is solved once per body and cached). Two norms are reported: over the nodes
as they are (dense near the obstacle), and over the area of the flow domain
(each node weighted by the area of the adjacent triangles), which corresponds
to the uniform grid used elsewhere in the study.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))      # the script folder is not on the path under -I

import argparse
import csv
from multiprocessing import Pool
import numpy as np

import common
from common import RESULTS, RUNS, TRAIN_IDS

OUT = RESULTS / 'comsol'
GROUPS = (('Re 10–40', range(10, 41, 10)), ('Re=50', (50,)), ('Re 60–100', range(60, 101, 10)),
          ('Re 110–150', range(110, 151, 10)))


def manifest(root):
    with (root / 'manifest.csv').open() as handle:
        return [dict(body=int(r['body']), re=float(r['Re']), file=root / r['field_file'],
                     split='train' if int(r['body']) in TRAIN_IDS else 'test')
                for r in csv.DictReader(handle)]


def load_field(path):
    """x, y, u, v, p at the mesh nodes."""
    return np.loadtxt(path, delimiter=',', skiprows=1)


def node_areas(nodes, body_id):
    """Area that belongs to each node (Delaunay triangles outside the obstacle, a third per vertex)."""
    from matplotlib.path import Path as MplPath
    from scipy.spatial import Delaunay
    from bodies import list_bodies, load_vertices
    triangles = Delaunay(nodes).simplices
    corners = nodes[triangles]
    inside = MplPath(load_vertices(list_bodies()[body_id - 1])).contains_points(corners.mean(1))
    triangles, corners = triangles[~inside], corners[~inside]
    a, b = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    area = 0.5 * np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
    return np.bincount(triangles.ravel(), np.repeat(area / 3, 3), minlength=len(nodes))


def errors(prediction, truth, areas):
    """Relative L2 errors of u, v, p: over the nodes, and over the area of the flow domain."""
    difference = (prediction - truth) ** 2
    by_node = np.sqrt(difference.sum(0) / (truth ** 2).sum(0))
    by_area = np.sqrt((areas[:, None] * difference).sum(0) / (areas[:, None] * truth ** 2).sum(0))
    return dict(zip(('err_u', 'err_v', 'err_p', 'area_u', 'area_v', 'area_p'), [*by_node, *by_area]))


def fem_at_nodes(body_id):
    """Our FEM at the COMSOL nodes of a body (written by --fem): {Re: fields}."""
    with np.load(OUT / f'fem_body_{body_id}.npz') as data:
        return {float(re): fields for re, fields in zip(data['reynolds'], data['fields'])}


def evaluate_run(name, jobs, device, truth='comsol'):
    """``truth``: 'comsol' or 'fem' (our FEM evaluated at the same nodes)."""
    import torch
    from evaluate_re import predict
    import points
    from train_re import load_run
    model, _ = load_run(name, device)
    obstacles = points.obstacles(device, sorted({j['body'] for j in jobs}))
    rows, context, current = [], None, None
    with torch.no_grad():
        for job in jobs:
            field = load_field(job['file'])
            if job['body'] != current:
                current, context = job['body'], model.geometry(obstacles[job['body']])
                areas = node_areas(field[:, :2], job['body'])
            nodes = torch.as_tensor(field[:, :2], dtype=torch.float32, device=device)
            target = field[:, 2:] if truth == 'comsol' else fem_at_nodes(job['body'])[job['re']].astype(np.float64)
            rows.append(dict(body=job['body'], split=job['split'], re=job['re'],
                             **errors(predict(model, context, nodes, job['re']).double().cpu().numpy(), target, areas)))
    return rows


def fem_body(args):
    """Our FEM at the COMSOL nodes of one body, all its Reynolds numbers (solved once, then cached)."""
    body_id, jobs = args
    nodes = load_field(jobs[0]['file'])[:, :2]
    if not (OUT / f'fem_body_{body_id}.npz').exists():
        from fem_reference import WAKE_END, solve_body
        result = solve_body(body_id, [j['re'] for j in jobs], wake_end=WAKE_END['re10-150'], at=nodes)
        OUT.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(OUT / f'fem_body_{body_id}.npz', nodes=nodes, fields=result['fields'],
                            reynolds=result['reynolds'])
    fem, areas, rows = fem_at_nodes(body_id), node_areas(nodes, body_id), []
    for job in jobs:
        comsol = load_field(job['file'])
        assert np.array_equal(comsol[:, :2], nodes), 'the nodes of one body must not depend on Re'
        rows.append(dict(body=body_id, split=job['split'], re=job['re'],
                         **errors(fem[job['re']].astype(np.float64), comsol[:, 2:], areas)))
    return rows


def write(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def cell(rows, split, reynolds, norm):
    sel = [r for r in rows if r['split'] == split and r['re'] in reynolds]
    return ' / '.join(f"{100 * np.mean([r[f'{norm}_{f}'] for r in sel]):.1f}" for f in 'uvp')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument('names', nargs='*', help='finished runs to compare with COMSOL')
    parser.add_argument('--data', type=Path, required=True, help='folder with manifest.csv')
    parser.add_argument('--fem', action='store_true', help='also compare our FEM reference with COMSOL')
    parser.add_argument('--truth', choices=['comsol', 'fem'], default='comsol',
                        help="'fem': errors of the runs against our FEM at the COMSOL nodes (needs --fem once)")
    parser.add_argument('--workers', type=int, default=5)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    jobs = sorted(manifest(args.data), key=lambda j: (j['body'], j['re']))
    results = {}
    if args.fem:
        from fem_reference import limit_memory
        by_body = [(b, [j for j in jobs if j['body'] == b]) for b in sorted({j['body'] for j in jobs})]
        with Pool(args.workers, initializer=limit_memory, initargs=(14,)) as pool:
            rows = [row for part in pool.map(fem_body, by_body, chunksize=1) for row in part]
        write(rows, OUT / 'fem_vs_comsol.csv')
        results['Наш FEM против COMSOL'] = rows
    for name in args.names:
        rows = evaluate_run(name, jobs, args.device, args.truth)
        write(rows, RUNS / name / ('metrics_comsol.csv' if args.truth == 'comsol' else 'metrics_fem_at_comsol_nodes.csv'))
        results[name] = rows
    head = '| Вариант | ' + ' | '.join(g for g, _ in GROUPS) + ' |\n|---|' + '---|' * len(GROUPS)
    against = 'COMSOL' if args.truth == 'comsol' else 'нашего FEM'
    reynolds = sorted({j['re'] for j in jobs})
    lines = []
    for norm, how in (('err', 'по узлам сетки COMSOL'), ('area', 'по площади области')):
        for split, where in (('test', 'новые тела 13–15'), ('train', 'обучающие тела 1–12')):
            lines.append(f'\n### Относительно {against}, норма {how}, {where}: u / v / p в %\n\n{head}')
            for name, rows in results.items():
                label = name if args.truth == 'comsol' or name.startswith('Наш') else name
                lines.append(f'| {label} | ' + ' | '.join(cell(rows, split, list(g), norm) for _, g in GROUPS) + ' |')
        lines.append(f'\n### По числам Рейнольдса, норма {how}, новые тела: u / v / p в %\n\n| Вариант | '
                     + ' | '.join(f'{int(re)}' for re in reynolds) + ' |\n|---|' + '---:|' * len(reynolds))
        for name, rows in results.items():
            lines.append(f'| {name} | ' + ' | '.join(cell(rows, 'test', [re], norm) for re in reynolds) + ' |')
    text = '\n'.join(lines)
    (RESULTS / ('tables_comsol.md' if args.truth == 'comsol' else 'tables_fem_at_comsol_nodes.md')).write_text(text + '\n')
    print(text)


if __name__ == '__main__':
    main()
