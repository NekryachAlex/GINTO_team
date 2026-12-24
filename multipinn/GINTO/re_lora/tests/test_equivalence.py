"""The Re-conditioned wrapper must reproduce the original network and loss at Re=50."""
import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: F401  (sets sys.path)
from bodies import train_bodies, load_polygon
from domain import PointCounts, get_domain
from model import PINTO_2D
from physics import pde_loss, boundary_loss
from model_re import GINTORe, count_parameters
from physics_re import losses


def test_equivalence(device='cuda:0'):
    torch.manual_seed(0)
    np.random.seed(0)
    counts = PointCounts(domain=3000, inlet=200, outlet=200, walls=200, obstacle=300)
    dom, obs, bnd, vals, inds, w = get_domain(load_polygon(train_bodies()[0]), device, counts)
    original = PINTO_2D().to(device)
    for kwargs in (dict(), dict(cond='gate', lora='gated', anchored=True),
                   dict(cond='gate', lora='gated', anchored=False),
                   dict(cond='gate', lora='gated', pressure_step=True),
                   dict(cond='input'), dict(cond='input', lora='static', geo_lora=True)):
        model = GINTORe(**kwargs).to(device)
        model.base.load_state_dict(original.state_dict())
        s_dom = torch.ones(len(dom), device=device) if kwargs else None
        s_bnd = torch.ones(len(bnd), device=device) if kwargs else None
        ref_out = original(dom, obs)
        out = model(dom, obs, s_dom)
        ref_pde, ref_bc = pde_loss(original, dom, obs), boundary_loss(original, obs, bnd, vals, inds, w)
        pde, bc = losses(model, model.geometry(obs), dom, s_dom, bnd, vals,
                          torch.nn.functional.one_hot(inds, 3).float(), s_bnd)
        d_out = (out - ref_out).abs().max().item()
        print(kwargs, 'params', count_parameters(model), f'max|dout|={d_out:.2e}',
              f'pde {pde.item():.6g} vs {ref_pde.item():.6g}', f'bc {bc.item():.6g} vs {ref_bc.item():.6g}')
        assert d_out < 1e-5
        assert abs(pde.item() - ref_pde.item()) < 2e-3 * ref_pde.item()
        assert abs(bc.item() - ref_bc.item()) < 1e-5 * ref_bc.item()
    # the adapter must change the output away from s=1 once B is non-zero
    model = GINTORe(cond='gate', lora='gated').to(device)
    for a in model.adapters.values():
        torch.nn.init.normal_(a.B, std=0.1)
    s = torch.full((len(dom),), 0.4, device=device)
    assert (model(dom, obs, s) - model(dom, obs, torch.ones_like(s))).abs().max() > 1e-3
    assert (model(dom, obs, torch.ones_like(s)) - model.base(dom, obs)).abs().max() < 1e-5
    print('ok')


if __name__ == '__main__':
    test_equivalence()
