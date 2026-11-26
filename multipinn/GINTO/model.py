"""Original GINTO architecture (unchanged), upstream dc199251."""
from typing import Callable
import torch
from torch import nn

class Shift(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift

    def forward(self, x):
        return x - self.shift


class SquareShift(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift

    def forward(self, x):
        return (x - self.shift) ** 2


class SigmoidShift(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift

    def forward(self, x):
        return torch.sigmoid(x - self.shift)


class ScaledTrig(nn.Module):
    def __init__(self, trig_func: Callable, scale: float):
        super().__init__()
        self.trig_func = trig_func
        self.scale = scale

    def forward(self, x):
        return self.trig_func(torch.pi * x * self.scale)


class MultiFeatureEncoding(nn.Module):
    def __init__(self, functions: nn.ModuleList = None):
        super().__init__()

        self.functions = (
            functions
            if functions
            else nn.ModuleList(
                [
                    nn.Identity(),
                    SquareShift(0),
                    SquareShift(1.5),
                    SquareShift(4.5),
                    SigmoidShift(0),
                    SigmoidShift(1.5),
                    SigmoidShift(4.5),
                    Shift(1.5),
                    Shift(4.5),
                    ScaledTrig(torch.sin, 1),
                    ScaledTrig(torch.cos, 1),
                    ScaledTrig(torch.sin, 1 / 4),
                    ScaledTrig(torch.cos, 1 / 4),
                    ScaledTrig(torch.sin, 1 / 2),
                    ScaledTrig(torch.cos, 1 / 2),
                ]
            )
        )

    @property
    def num_features(self):
        return len(self.functions)

    def forward(self, x):
        results = [f(x) for f in self.functions]
        return torch.hstack(results)


class PosEncoding(nn.Module):
    def __init__(self, out_dim):
        super().__init__()
        self.fc = nn.Sequential(MultiFeatureEncoding(), nn.Linear(30, out_dim))

    def forward(self, x):
        return torch.sin(self.fc(x))


class LinearAttention(nn.Module):
    def __init__(self, d_model, num_heads=8, kernel_fn='relu'):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        assert d_model % num_heads == 0
        self.head_dim = d_model // num_heads

        # для каждой головы своя матрица d_model -> head_dim
        self.q_projs = nn.ModuleList([nn.Linear(d_model, self.head_dim) for _ in range(num_heads)])
        self.k_projs = nn.ModuleList([nn.Linear(d_model, self.head_dim) for _ in range(num_heads)])
        self.v_projs = nn.ModuleList([nn.Linear(d_model, self.head_dim) for _ in range(num_heads)])

        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, q, kv):
        B, T_q, _ = q.shape

        q_heads = torch.stack([p(q) for p in self.q_projs], dim=1)
        k_heads = torch.stack([p(kv) for p in self.k_projs], dim=1)
        v_heads = torch.stack([p(kv) for p in self.v_projs], dim=1)

        q_heads = q_heads ** 2
        k_heads = k_heads ** 2

        kv_sum = torch.einsum('bhnd,bhne->bhde', k_heads, v_heads)
        z = 1 / (torch.einsum('bhnd,bhd->bhn', q_heads, k_heads.sum(dim=2)) + 1e-6)
        attn_output = torch.einsum('bhnd,bhde,bhn->bhne', q_heads, kv_sum, z)

        # собрать обратно в (B, T_q, d_model)
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, T_q, self.d_model)
        return self.out_proj(attn_output)


class CrossAttentionBlockLinear(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.attn = LinearAttention(d_model, num_heads)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model)
        )

    def forward(self, q, kv):
        attn_output = self.attn(q, kv)
        x = q + attn_output
        x = x + self.ff(x)
        return x


class PINTO_2D(nn.Module):
    def __init__(self, m=128, num_heads=4, num_layers=3):
        super().__init__()
        self.pos_encoder = PosEncoding(out_dim=m)
        self.boundary_pos_encoder = PosEncoding(out_dim=m)
        self.cross_attn_blocks = nn.ModuleList([CrossAttentionBlockLinear(m, num_heads) for _ in range(num_layers)])
        self.projector = nn.Sequential(
            nn.Linear(m,m//2),
            nn.GELU(),
            nn.Linear(m//2,3)
        )

    def forward(self, query_pts, boundary_pts):
        q_enc = self.pos_encoder(query_pts).unsqueeze(0)
        b_pos_enc = self.boundary_pos_encoder(boundary_pts).unsqueeze(0)
        h = q_enc
        for block in self.cross_attn_blocks:
            h = block(h, b_pos_enc)
        out = self.projector(h)
        return out.squeeze(0)

