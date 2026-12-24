"""GINTO with the Reynolds number as an extra input.

The base network is the unchanged ``PINTO_2D`` (its checkpoints load as is).
``s = Re / 50`` is given per query point. Two ways to make the output depend on it:

* ``gate``  - Re-gated LoRA: every adapted linear layer of the query stream gets
              W(s) = W0 + scale * B diag(g(s)) A, where g is a small MLP of s.
              With ``anchored=True`` g(1) = 0, so at Re=50 the network is exactly
              the base one.
* ``input`` - s is a third input coordinate: 15 encoded features of s are added
              to the 30 coordinate features of the first query layer.

A static (Re-independent) LoRA is the same adapter with g = 1.
The geometry stream (obstacle encoder, key and value projections) is evaluated
once per body and has no Re-dependent parts.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F

from model import PINTO_2D, MultiFeatureEncoding

GROUPS = ('enc', 'attn', 'ff', 'proj')


def s_features(s):
    """Smooth features of s = Re/50 in (0, 1]; all vanish at s = 1."""
    d = 1.0 - s
    return torch.stack([d, d * d, torch.log(s)], dim=-1)


class GateNet(nn.Module):
    """s -> one gate vector of size ``rank`` for every adapted layer."""

    def __init__(self, names, rank, anchored, hidden=32):
        super().__init__()
        self.names, self.rank, self.anchored = list(names), rank, anchored
        self.trunk = nn.Sequential(nn.Linear(3, hidden), nn.Tanh(),
                                   nn.Linear(hidden, hidden), nn.Tanh())
        self.head = nn.Linear(hidden, rank * len(self.names))
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, s):
        gates = 1.0 + self.head(self.trunk(s_features(s)))
        if self.anchored:
            # First-order form around Re=50: the adapter is switched off at s=1.
            gates = (1.0 - s).unsqueeze(-1) * gates
        return dict(zip(self.names, gates.split(self.rank, dim=-1)))


class PressureStep(nn.Module):
    """One explicit degree of freedom for the pressure drop across the obstacle.

    Adds a(s) * sigmoid(-x / width) to p~: a smooth step that is a(s) upstream of the
    body and 0 downstream. The level of the pressure is otherwise the slowest
    quantity to converge (it is fixed only through the outlet condition).
    """

    def __init__(self, anchored, hidden=32, width=0.5):
        super().__init__()
        self.anchored, self.width = anchored, width
        self.net = nn.Sequential(nn.Linear(3, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.net[2].weight)
        nn.init.zeros_(self.net[2].bias)

    def forward(self, pts, s):
        amplitude = self.net(s_features(s)).squeeze(-1)
        if self.anchored:
            amplitude = (1.0 - s) * amplitude
        return amplitude * torch.sigmoid(-pts[:, 0] / self.width)


class LoRA(nn.Module):
    """Low-rank update of one linear layer; ``gate`` scales each rank per sample."""

    def __init__(self, n_in, n_out, rank, alpha=2.0):
        super().__init__()
        self.A = nn.Parameter(torch.empty(rank, n_in))
        self.B = nn.Parameter(torch.zeros(n_out, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scale = alpha / math.sqrt(rank)

    def add_to(self, y, x, gate=None):
        """y + scale * B (gate * A x); the scale is applied in the small rank space."""
        z = F.linear(x, self.A)
        if gate is None:
            return torch.addmm(y, z, self.B.t(), alpha=self.scale)
        return torch.addmm(y, z * gate, self.B.t(), alpha=self.scale)


class GINTORe(nn.Module):
    def __init__(self, cond='none', lora='none', rank=4, groups=GROUPS,
                 anchored=True, geo_lora=False, pressure_step=False):
        """cond: 'none' | 'gate' | 'input';  lora: 'none' | 'static' | 'gated'."""
        super().__init__()
        assert cond in ('none', 'gate', 'input') and lora in ('none', 'static', 'gated')
        assert (cond == 'gate') == (lora == 'gated')
        self.base = PINTO_2D()
        self.cond, self.lora_kind = cond, lora
        m = self.base.pos_encoder.fc[1].out_features
        self.m = m
        self.heads = self.base.cross_attn_blocks[0].attn.num_heads

        if cond == 'input':
            self.s_encoding = MultiFeatureEncoding()
            self.s_linear = nn.Linear(self.s_encoding.num_features, m, bias=False)
            nn.init.zeros_(self.s_linear.weight)   # starts as the base network

        self.adapters = nn.ModuleDict()
        if lora != 'none':
            for name, n_in, n_out in self._query_layers():
                if name.split('.')[0] in groups:
                    self.adapters[name.replace('.', '_')] = LoRA(n_in, n_out, rank)
            if geo_lora:   # static adapters of the geometry stream
                self.adapters['geo_enc'] = LoRA(30, m, rank)
                for i in range(len(self.base.cross_attn_blocks)):
                    self.adapters[f'geo_k_{i}'] = LoRA(m, m, rank)
                    self.adapters[f'geo_v_{i}'] = LoRA(m, m, rank)
        if lora == 'gated':
            names = [n for n in self.adapters if not n.startswith('geo_')]
            self.gates = GateNet(names, rank, anchored)
        if pressure_step:
            assert cond != 'none', 'the pressure step depends on Re'
            self.pressure_step = PressureStep(anchored)

    def _query_layers(self):
        m = self.m
        yield 'enc.fc', 30, m
        for i in range(len(self.base.cross_attn_blocks)):
            yield f'attn.q.{i}', m, m
            yield f'attn.out.{i}', m, m
            yield f'ff.a.{i}', m, m
            yield f'ff.b.{i}', m, m
        yield 'proj.a', m, m // 2
        yield 'proj.b', m // 2, 3

    # ---- which parameters are trained -------------------------------------
    def set_trainable(self, what):
        """'all' - everything; 'new' - only parameters added to the base network."""
        assert what in ('all', 'new')
        for name, p in self.named_parameters():
            p.requires_grad_(what == 'all' or not name.startswith('base.'))
        return [p for p in self.parameters() if p.requires_grad]

    # ---- forward ----------------------------------------------------------
    def _linear(self, name, layer_or_wb, x, gates):
        if isinstance(layer_or_wb, tuple):
            y = F.linear(x, *layer_or_wb)
        else:
            y = layer_or_wb(x)
        key = name.replace('.', '_')
        if key in self.adapters:
            y = self.adapters[key].add_to(y, x, None if gates is None else gates.get(key))
        return y

    @staticmethod
    def _stack(projs):
        return torch.cat([p.weight for p in projs]), torch.cat([p.bias for p in projs])

    def geometry(self, obstacle_pts):
        """Encode the obstacle once: per block the summaries used by all queries."""
        enc = self.base.boundary_pos_encoder
        feats = enc.fc[0](obstacle_pts)
        pre = self._linear('geo.enc', enc.fc[1], feats, None)
        b = torch.sin(pre)
        n, context = len(b), []
        for i, block in enumerate(self.base.cross_attn_blocks):
            k = self._linear(f'geo.k.{i}', self._stack(block.attn.k_projs), b, None)
            v = self._linear(f'geo.v.{i}', self._stack(block.attn.v_projs), b, None)
            k = (k ** 2).view(n, self.heads, -1).transpose(0, 1)       # (H, n, d)
            v = v.view(n, self.heads, -1).transpose(0, 1)
            # Heads as blocks of plain matrices: one matmul per query batch.
            kv = torch.block_diag(*(k.transpose(1, 2) @ v))             # (m, m)
            ksum = torch.block_diag(*k.sum(1).unsqueeze(-1))            # (m, H)
            context.append((kv, ksum))
        return context

    def query(self, pts, context, s=None):
        """pts (N,2), s (N,) = Re/50 per point -> (N,3): u, v and p~ = min(s,1)*p."""
        gates = None
        if self.cond == 'gate':
            gates = self.gates(s)
        enc = self.base.pos_encoder
        pre = self._linear('enc.fc', enc.fc[1], enc.fc[0](pts), gates)
        if self.cond == 'input':
            pre = pre + self.s_linear(self.s_encoding(s.unsqueeze(-1)))
        h = torch.sin(pre)
        n = len(h)
        for i, (block, (kv, ksum)) in enumerate(zip(self.base.cross_attn_blocks, context)):
            q = self._linear(f'attn.q.{i}', self._stack(block.attn.q_projs), h, gates)
            q = q ** 2
            z = 1 / (q @ ksum + 1e-6)                                   # (n, H)
            attn = ((q @ kv).view(n, self.heads, -1) * z.unsqueeze(-1)).reshape(n, self.m)
            h = h + self._linear(f'attn.out.{i}', block.attn.out_proj, attn, gates)
            f = F.gelu(self._linear(f'ff.a.{i}', block.ff[0], h, gates))
            h = h + self._linear(f'ff.b.{i}', block.ff[2], f, gates)
        f = F.gelu(self._linear('proj.a', self.base.projector[0], h, gates))
        out = self._linear('proj.b', self.base.projector[2], f, gates)
        if hasattr(self, 'pressure_step'):
            out = torch.cat([out[:, :2], out[:, 2:] + self.pressure_step(pts, s).unsqueeze(-1)], dim=1)
        return out

    def forward(self, pts, obstacle_pts, s=None):
        return self.query(pts, self.geometry(obstacle_pts), s)


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
