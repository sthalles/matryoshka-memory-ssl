"""Matryoshka multi-Scale projection head for non-parametric FIFO Memory Banks.

Slices each Representation prefix `x[..., :s]` for every Scale `s` and projects it
with an independent MLP onto an L2-normalized Embedding space (zero trainable prototype
matrices). Fully compatible with DINOv3's meta-device + NaN-fill initialization and FSDP2.
"""

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import trunc_normal_


def _build_mlp(
    nlayers: int,
    in_dim: int,
    bottleneck_dim: int,
    hidden_dim: int = 2048,
    use_bn: bool = False,
    bias: bool = True,
) -> nn.Module:
    nlayers = max(int(nlayers), 1)
    if nlayers == 1:
        return nn.Linear(in_dim, bottleneck_dim, bias=bias)
    layers: list[nn.Module] = [nn.Linear(in_dim, hidden_dim, bias=bias)]
    if use_bn:
        layers.append(nn.BatchNorm1d(hidden_dim))
    layers.append(nn.GELU())
    for _ in range(nlayers - 2):
        layers.append(nn.Linear(hidden_dim, hidden_dim, bias=bias))
        if use_bn:
            layers.append(nn.BatchNorm1d(hidden_dim))
        layers.append(nn.GELU())
    layers.append(nn.Linear(hidden_dim, bottleneck_dim, bias=bias))
    return nn.Sequential(*layers)


class ScaleProjectionHead(nn.Module):
    """Single-Scale projection MLP outputting L2-normalized Embeddings."""

    def __init__(
        self,
        in_dim: int,
        bottleneck_dim: int = 256,
        hidden_dim: int = 2048,
        nlayers: int = 3,
        use_bn: bool = False,
        mlp_bias: bool = True,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.bottleneck_dim = int(bottleneck_dim)
        self.mlp = _build_mlp(
            nlayers=nlayers,
            in_dim=in_dim,
            bottleneck_dim=bottleneck_dim,
            hidden_dim=hidden_dim,
            use_bn=use_bn,
            bias=mlp_bias,
        )

    def init_weights(self) -> None:
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.mlp(x)
        eps = 1e-6 if x.dtype in (torch.float16, torch.bfloat16) else 1e-12
        return F.normalize(x, dim=-1, p=2, eps=eps)


class MatryoshkaProjectionHead(nn.Module):
    """Independent per-Scale projection MLPs over nested Representation prefixes."""

    def __init__(
        self,
        scales: Sequence[int],
        bottleneck_dim: int = 256,
        hidden_dim: int = 2048,
        nlayers: int = 3,
        use_bn: bool = False,
        mlp_bias: bool = True,
    ):
        super().__init__()
        self.scales = [int(s) for s in scales]
        if not self.scales:
            raise ValueError("scales must contain at least one Scale dimension.")
        self.bottleneck_dim = int(bottleneck_dim)
        self.heads = nn.ModuleList(
            [
                ScaleProjectionHead(
                    in_dim=scale,
                    bottleneck_dim=bottleneck_dim,
                    hidden_dim=hidden_dim,
                    nlayers=nlayers,
                    use_bn=use_bn,
                    mlp_bias=mlp_bias,
                )
                for scale in self.scales
            ]
        )

    def init_weights(self) -> None:
        for head in self.heads:
            head.init_weights()

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        return [head(x[..., :scale]) for scale, head in zip(self.scales, self.heads)]
