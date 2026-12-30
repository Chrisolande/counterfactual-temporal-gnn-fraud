from __future__ import annotations

import torch
from torch import nn


class GradReverseFunction(torch.autograd.Function):
    """Gradient Reversal Layer (GRL) for single-step minimax adversarial debiasing."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, scale: float) -> torch.Tensor:
        ctx.scale = float(scale)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.scale * grad_output, None


def grad_reverse(x: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    return GradReverseFunction.apply(x, scale)


class ConfounderAdversary(nn.Module):
    """Train-only 3-layer MLP confounder adversary (CausalGraphX, arXiv:2607.14416 §3.2.2).

    Predicts spurious metadata confounders (Location, Type) from latent embeddings `z`
    through a Gradient Reversal Layer so the encoder learns confounder-invariant features.
    Discarded completely at inference (0 FLOPs, 0 bytes overhead).
    """

    def __init__(self, in_dim: int, cat_dims: list[int], dropout: float = 0.2):
        super().__init__()
        mid_dim = max(32, in_dim // 2)
        bottleneck_dim = max(32, mid_dim // 2)
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, mid_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mid_dim, bottleneck_dim),
            nn.GELU(),
        )
        self.heads = nn.ModuleList([nn.Linear(bottleneck_dim, num_classes) for num_classes in cat_dims])

    def forward(self, z: torch.Tensor, grl_scale: float = 0.1) -> list[torch.Tensor]:
        z_rev = grad_reverse(z, grl_scale)
        h = self.trunk(z_rev)
        return [head(h) for head in self.heads]
