"""FEM reference solutions for evaluation only (never used in training).

Steady incompressible Navier-Stokes, Taylor-Hood P2-P1 elements (scikit-fem),
Newton iterations with continuation in Re. Boundary conditions of the PINN
problem: inlet u = 1 - 0.16 y^2, no-slip walls and obstacle, do-nothing outlet
(which gives p = 0 for a developed outflow).

    python GINTO/re_lora/fem_reference.py --range re1-50     # all 15 bodies, ~4 GB per process
    python GINTO/re_lora/fem_reference.py --range re10-150
    python GINTO/re_lora/fem_reference.py --validate         # benchmark and mesh convergence
    python GINTO/re_lora/fem_reference.py --check-high-re    # mesh and outlet position up to Re=150

The fields are stored on a uniform grid of step 0.05 inside the fluid.
"""
import argparse
import json
from multiprocessing import Pool
import os
import numpy as np
from matplotlib.path import Path as MplPath
from scipy.sparse import bmat, csc_matrix
from scipy.sparse.linalg import splu
import triangle

import common
from common import RANGES, REFERENCE
from bodies import list_bodies, load_vertices
from domain import X_IN, X_OUT, Y_MIN, Y_MAX

GRID_STEP = 0.05


# ---- mesh -----------------------------------------------------------------
def segment_distance(points, vertices):
    """Distance from each point to a closed polyline."""
    a, b = vertices, np.roll(vertices, -1, axis=0)
    ab = b - a
    t = ((points[:, None] - a) * ab).sum(-1) / (ab * ab).sum(-1)
    nearest = a + np.clip(t, 0, 1)[..., None] * ab
    return np.linalg.norm(points[:, None] - nearest, axis=-1).min(1)


def interior_point(vertices):
    """A point well inside a (possibly non-convex) polygon."""
    low, high = vertices.min(0), vertices.max(0)
    xx, yy = np.meshgrid(np.linspace(low[0], high[0], 60), np.linspace(low[1], high[1], 60))
    candidates = np.column_stack([xx.ravel(), yy.ravel()])
    candidates = candidates[MplPath(vertices).contains_points(candidates)]
    return candidates[segment_distance(candidates, vertices).argmax()]


def channel_mesh(obstacle, box, size, passes=6):
    """Triangulate box minus obstacle; ``size(centroids)`` is the target edge length."""
    (x0, y0), (x1, y1) = box
    corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    n = len(obstacle)
    segments = [[i, (i + 1) % 4] for i in range(4)] + [[4 + i, 4 + (i + 1) % n] for i in range(n)]
    mesh = triangle.triangulate(dict(vertices=np.vstack([corners, obstacle]), segments=segments,
                                     holes=[interior_point(obstacle)]), 'pq30')
    for _ in range(passes):
        centroids = mesh['vertices'][mesh['triangles']].mean(1)
        mesh['triangle_max_area'] = (0.433 * size(centroids) ** 2)[:, None]
        mesh = triangle.triangulate(mesh, 'prq30a')
    return mesh['vertices'], mesh['triangles']


def ginto_size(obstacle, refine=1.0, wake_end=8.0):
    """Fine at the obstacle, graded outwards, moderately fine in the wake up to x = wake_end."""
    def size(points):
        d = segment_distance(points, obstacle)
        h = np.minimum(0.14, 0.012 + 0.2 * d)
        wake = (points[:, 0] > -1.5) & (points[:, 0] < wake_end) & (np.abs(points[:, 1]) < 1.5)
        return np.where(wake, np.minimum(h, 0.07), h) * refine
    return size


# ---- solver ---------------------------------------------------------------
class NavierStokes:
    """(u.grad)u + grad p - nu lap u = 0, div u = 0 on a mesh with one inlet and one outlet."""

    def __init__(self, nodes, triangles, inlet, x_in, x_out):
        from skfem import MeshTri, Basis, ElementVector, ElementTriP2, ElementTriP1, BilinearForm, asm
        from skfem.helpers import grad, ddot, div
        self.mesh = MeshTri(np.ascontiguousarray(nodes.T), np.ascontiguousarray(triangles.T))
        self.ub = Basis(self.mesh, ElementVector(ElementTriP2()), intorder=4)
        self.pb = self.ub.with_element(ElementTriP1())
        self.sb = self.ub.with_element(ElementTriP2())
        ub, pb = self.ub, self.pb
        self.A = asm(BilinearForm(lambda u, v, w: ddot(grad(u), grad(v))), ub)
        self.B = asm(BilinearForm(lambda u, q, w: -div(u) * q), ub, pb)
        self.nu_dofs, self.np_dofs = ub.N, pb.N
        self.ux = np.concatenate([ub.nodal_dofs[0], ub.facet_dofs[0]])
        self.uy = np.concatenate([ub.nodal_dofs[1], ub.facet_dofs[1]])
        # velocity is prescribed on every boundary facet except the outlet
        walls = self.mesh.facets_satisfying(lambda x: x[0] < x_out - 1e-9, boundaries_only=True)
        self.dirichlet = ub.get_dofs(walls).all()
        self.free = np.setdiff1d(np.arange(ub.N + pb.N), self.dirichlet)
        self._finder = None
        self.start = np.zeros(ub.N + pb.N)
        on_inlet = np.isclose(ub.doflocs[0, self.ux], x_in)
        self.start[self.ux[on_inlet]] = inlet(ub.doflocs[1, self.ux[on_inlet]])

    def _assemble(self, x, nu, convection=True):
        """Jacobian and residual of the discrete equations at x."""
        from skfem import BilinearForm, LinearForm, asm
        from skfem.helpers import grad, dot, mul
        u = x[:self.nu_dofs]
        N = nu * self.A
        r_u = N @ u + self.B.T @ x[self.nu_dofs:]
        if convection:
            wind = self.ub.interpolate(u)
            N = N + asm(BilinearForm(lambda du, v, w: dot(mul(grad(du), w['u0']), v)
                                     + dot(mul(grad(w['u0']), du), v)), self.ub, u0=wind)
            r_u = r_u + asm(LinearForm(lambda v, w: dot(mul(grad(w['u0']), w['u0']), v)), self.ub, u0=wind)
        return bmat([[N, self.B.T], [self.B, None]], format='csc'), np.concatenate([r_u, self.B @ u])

    def _newton_step(self, x, nu, convection=True):
        K, residual = self._assemble(x, nu, convection)
        delta = np.zeros_like(x)
        delta[self.free] = splu(csc_matrix(K[self.free][:, self.free])).solve(-residual[self.free])
        return x + delta, np.abs(delta[:self.nu_dofs]).max()

    def solve(self, nu, guess=None, tol=1e-10, max_iter=30):
        """Newton from ``guess`` (Stokes solution if None). Returns x, the residual vector, iterations."""
        x = self._newton_step(self.start, nu, convection=False)[0] if guess is None else guess
        for iteration in range(1, max_iter + 1):
            x, change = self._newton_step(x, nu)
            if change < tol:
                return x, self._assemble(x, nu)[1], iteration
        raise RuntimeError(f'Newton did not converge for nu={nu}')

    def shape_functions(self, pts):
        """Cells containing the points and the P1 / P2 shape functions there.

        Point location uses matplotlib's trapezoid map (scikit-fem falls back to an
        all-pairs search on graded meshes, which needs tens of GB).
        """
        from matplotlib.tri import Triangulation
        nodes, cells_of = self.mesh.p, self.mesh.t
        if self._finder is None:
            self._finder = Triangulation(nodes[0], nodes[1], cells_of.T).get_trifinder()
        cells = self._finder(pts[:, 0], pts[:, 1])
        lost = cells < 0                     # on the boundary within round-off: nearest cell
        if lost.any():
            centers = nodes[:, cells_of].mean(1).T
            cells[lost] = [np.argmin(((centers - q) ** 2).sum(1)) for q in pts[lost]]
        a, b, c = (nodes[:, cells_of[i, cells]] for i in range(3))
        det = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
        l1 = ((pts[:, 0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (pts[:, 1] - a[1])) / det
        l2 = ((b[0] - a[0]) * (pts[:, 1] - a[1]) - (pts[:, 0] - a[0]) * (b[1] - a[1])) / det
        l0 = 1 - l1 - l2
        linear = np.array([l0, l1, l2])
        quadratic = np.array([l0 * (2 * l0 - 1), l1 * (2 * l1 - 1), l2 * (2 * l2 - 1),
                              4 * l0 * l1, 4 * l1 * l2, 4 * l0 * l2])
        return cells, linear, quadratic, int(lost.sum())

    def fields(self, x, pts):
        """u, v, p at points (M,2)."""
        cells, linear, quadratic, _ = self.shape_functions(pts)
        u = x[:self.nu_dofs]
        columns = []
        for i in range(2):
            scalar = np.zeros(self.sb.N)
            scalar[self.sb.nodal_dofs[0]] = u[self.ub.nodal_dofs[i]]
            scalar[self.sb.facet_dofs[0]] = u[self.ub.facet_dofs[i]]
            columns.append((quadratic * scalar[self.sb.element_dofs[:, cells]]).sum(0))
        columns.append((linear * x[self.nu_dofs:][self.pb.element_dofs[:, cells]]).sum(0))
        return np.column_stack(columns)

    def interpolation_error(self, pts):
        """Self-check: a quadratic velocity and a linear pressure must be reproduced exactly."""
        fu = lambda x, y: x * x + x * y - 2 * y * y + 3 * x - 1
        fp = lambda x, y: 0.3 * x - 0.7 * y + 2
        x = np.zeros(self.nu_dofs + self.np_dofs)
        for dofs in (self.ux, self.uy):
            x[dofs] = fu(*self.ub.doflocs[:, dofs])
        x[self.nu_dofs:] = fp(*self.pb.doflocs)
        out = self.fields(x, pts)
        exact = np.column_stack([fu(*pts.T), fu(*pts.T), fp(*pts.T)])
        return float(np.abs(out - exact).max())

    def force_on(self, residual, on_body):
        """Force of the fluid on the body whose velocity dofs satisfy ``on_body(x, y)``."""
        force = []
        for dofs in (self.ux, self.uy):
            mask = on_body(*self.ub.doflocs[:, dofs])
            force.append(-residual[dofs[mask]].sum())
        return np.array(force)


# ---- GINTO channel ----------------------------------------------------------
def eval_grid(obstacle_polygon):
    from domain import fluid_mask
    nx, ny = round((X_OUT - X_IN) / GRID_STEP) + 1, round((Y_MAX - Y_MIN) / GRID_STEP) + 1
    xx, yy = np.meshgrid(np.linspace(X_IN, X_OUT, nx), np.linspace(Y_MIN, Y_MAX, ny))
    grid = np.column_stack([xx.ravel(), yy.ravel()]).astype(np.float32)
    return grid[fluid_mask(grid, obstacle_polygon)]


def solve_body(body_id, reynolds, refine=1.0, wake_end=8.0, x_out=X_OUT, at=None):
    """``x_out`` > 13 moves the outlet downstream (the fields are still returned on the standard grid).
    ``at``: points (M,2) where the fields are returned instead of the standard grid."""
    from bodies import load_polygon
    path = list_bodies()[body_id - 1]
    obstacle = load_vertices(path).astype(np.float64)
    nodes, triangles = channel_mesh(obstacle, ((X_IN, Y_MIN), (x_out, Y_MAX)),
                                    ginto_size(obstacle, refine, wake_end))
    problem = NavierStokes(nodes, triangles, lambda y: 1 - 0.16 * y ** 2, X_IN, x_out)
    grid = eval_grid(load_polygon(path)) if at is None else np.asarray(at)
    check = problem.interpolation_error(grid.astype(np.float64))
    assert check < 1e-9, f'interpolation self-check failed: {check}'
    near_body = lambda x, y: (np.abs(x) < 2) & (np.abs(y) < 2)
    x, fields, info = None, [], []
    for re in sorted(reynolds):
        if x is not None:                       # pressure scales like 1/Re
            x = np.concatenate([x[:problem.nu_dofs], x[problem.nu_dofs:] * previous / re])
        x, residual, iterations = problem.solve(1.0 / re, x)
        previous = re
        fields.append(problem.fields(x, grid.astype(np.float64)))
        drag, lift = problem.force_on(residual, near_body)
        info.append(dict(re=re, newton=iterations, drag=float(drag), lift=float(lift)))
    return dict(body=body_id, grid=grid, fields=np.array(fields, dtype=np.float32),
                reynolds=np.array(sorted(reynolds), dtype=np.float32),
                triangles=len(triangles), info=info)


def limit_memory(gigabytes):
    """Cap the heap of this process (the direct solver needs ~4 GB per body)."""
    import resource
    resource.setrlimit(resource.RLIMIT_DATA, (int(gigabytes * 2 ** 30),) * 2)


# Downstream end of the refined wake region: the wake is longer in the wider range.
WAKE_END = {'re1-50': 8.0, 're10-150': X_OUT}


def write_body(job):
    body_id, name = job
    result = solve_body(body_id, RANGES[name].reference, wake_end=WAKE_END[name])
    np.savez_compressed(REFERENCE / name / f'body_{body_id}.npz', grid=result['grid'],
                        fields=result['fields'], reynolds=result['reynolds'])
    return dict(body=body_id, triangles=result['triangles'], points=len(result['grid']), info=result['info'])


def load_reference(body_id, name):
    """Reference of one body for a Reynolds range: grid (M,2), fields (n_re, M, 3) = u, v, p, Re list."""
    with np.load(REFERENCE / name / f'body_{body_id}.npz') as data:
        return data['grid'], data['fields'], [float(r) for r in data['reynolds']]


def reattachment(grid, field, x_rear):
    """Length of the reversed-flow zone along y = 0.05 behind x_rear (0 if there is none)."""
    line = np.isclose(grid[:, 1], 0.05) & (grid[:, 0] > x_rear)
    x, u = grid[line, 0], field[line, 0]
    crossing = np.where((u[:-1] < 0) & (u[1:] >= 0))[0]
    if len(crossing) == 0:
        return 0.0 if (u >= 0).all() else float('nan')
    i = crossing[0]
    return float(x[i] - u[i] * (x[i + 1] - x[i]) / (u[i + 1] - u[i]) - x_rear)


def check_high_re(body_id=13):
    """Is the steady reference sound up to Re=150? Mesh refinement and outlet position."""
    reynolds = RANGES['re10-150'].reference
    x_rear = load_vertices(list_bodies()[body_id - 1])[:, 0].max()
    base = solve_body(body_id, reynolds, wake_end=X_OUT)
    report = dict(body=body_id, reynolds=list(reynolds), triangles=base['triangles'],
                  newton=[i['newton'] for i in base['info']], drag_coefficient=[2 * i['drag'] for i in base['info']],
                  reversed_flow_length=[reattachment(base['grid'], f, x_rear) for f in base['fields']])
    print(json.dumps(report), flush=True)
    upstream = base['grid'][:, 0] < 10.0
    for label, other in (('finer mesh (x0.7)', dict(refine=0.7, wake_end=X_OUT)),
                         ('outlet at x=26', dict(wake_end=26.0, x_out=26.0))):
        fields = solve_body(body_id, reynolds, **other)['fields']
        if 'x_out' in other:     # p = 0 is imposed elsewhere: compare the pressure up to a constant
            fields[:, :, 2] -= (fields[:, :, 2] - base['fields'][:, :, 2]).mean(1, keepdims=True)
        change = np.linalg.norm(base['fields'] - fields, axis=1) / np.linalg.norm(fields, axis=1)
        part = (np.linalg.norm((base['fields'] - fields)[:, upstream], axis=1)
                / np.linalg.norm(fields[:, upstream], axis=1))
        report[label] = {f'Re={re}': dict(all=[round(100 * float(c), 3) for c in row],
                                          x_below_10=[round(100 * float(c), 3) for c in row2])
                         for re, row, row2 in zip(reynolds, change, part)}
        print(label, json.dumps(report[label]), flush=True)
    REFERENCE.mkdir(parents=True, exist_ok=True)
    (REFERENCE / 'check_high_re.json').write_text(json.dumps(report, indent=1))


# ---- checks -----------------------------------------------------------------
def validate():
    """1) DFG 2D-1 cylinder benchmark (Schaefer & Turek 1996), 2) mesh convergence."""
    report = {}
    theta = np.linspace(0, 2 * np.pi, 160, endpoint=False)
    cylinder = np.column_stack([0.2 + 0.05 * np.cos(theta), 0.2 + 0.05 * np.sin(theta)])

    def size(points):
        return np.minimum(0.02, 0.002 + 0.15 * segment_distance(points, cylinder))
    nodes, triangles = channel_mesh(cylinder, ((0, 0), (2.2, 0.41)), size)
    problem = NavierStokes(nodes, triangles, lambda y: 4 * 0.3 * y * (0.41 - y) / 0.41 ** 2, 0.0, 2.2)
    x, residual, _ = problem.solve(1e-3)
    drag, lift = problem.force_on(residual, lambda xx, yy: np.hypot(xx - 0.2, yy - 0.2) < 0.06)
    p = problem.fields(x, np.array([[0.15, 0.2], [0.25, 0.2]]))[:, 2]
    report['dfg_2d1'] = dict(triangles=len(triangles), cd=2 * drag / (0.2 ** 2 * 0.1),
                             cl=2 * lift / (0.2 ** 2 * 0.1), dp=p[0] - p[1],
                             reference=dict(cd=5.5795, cl=0.0106, dp=0.1175))
    print(json.dumps(report['dfg_2d1'], indent=1), flush=True)

    reynolds = RANGES['re1-50'].reference
    coarse, fine = solve_body(13, reynolds), solve_body(13, reynolds, refine=0.7)   # ~2x triangles
    change = np.linalg.norm(coarse['fields'] - fine['fields'], axis=1) / np.linalg.norm(fine['fields'], axis=1)
    report['mesh_convergence_body_13'] = dict(
        triangles=[coarse['triangles'], fine['triangles']],
        relative_l2_change={f'Re={int(re)}': dict(zip('uvp', map(float, row)))
                            for re, row in zip(coarse['reynolds'], change)})
    print(json.dumps(report['mesh_convergence_body_13'], indent=1), flush=True)
    REFERENCE.mkdir(parents=True, exist_ok=True)
    (REFERENCE / 'validation.json').write_text(json.dumps(report, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument('--validate', action='store_true')
    parser.add_argument('--check-high-re', action='store_true', help='mesh and outlet checks up to Re=150')
    parser.add_argument('--range', choices=list(RANGES), default='re1-50', help='Reynolds range of the reference')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--memory-gb', type=float, default=12, help="heap cap per process")
    args = parser.parse_args()
    if args.validate:
        limit_memory(2 * args.memory_gb)
        return validate()
    if args.check_high_re:
        limit_memory(2 * args.memory_gb)
        return check_high_re()
    folder = REFERENCE / args.range
    folder.mkdir(parents=True, exist_ok=True)
    with Pool(args.workers, initializer=limit_memory, initargs=(args.memory_gb,)) as pool:
        summary = pool.map(write_body, [(body_id, args.range) for body_id in range(1, 16)], chunksize=1)
    (folder / 'summary.json').write_text(json.dumps(summary, indent=1))
    for row in summary:
        print(row['body'], row['triangles'], row['points'],
              ' '.join(f"Re{i['re']}:it{i['newton']},Cd{2 * i['drag']:.3f}" for i in row['info']))


if __name__ == '__main__':
    main()
