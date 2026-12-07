import torch.nn as nn
from torch.nn.init import trunc_normal_


class ProjectionHead(nn.Module):
    def __init__(
        self,
        in_dim,
        use_bn=False,
        nlayers=3,
        hidden_dim=2048,
        bottleneck_dim=256,
        mlp_bias=True,
    ):
        super().__init__()
        nlayers = max(nlayers, 1)
        self.mlp = _build_mlp(
            nlayers,
            in_dim,
            bottleneck_dim,
            hidden_dim=hidden_dim,
            use_bn=use_bn,
            bias=mlp_bias,
        )
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.mlp(x)
        x = nn.functional.normalize(x, dim=-1, eps=1e-6)
        return x


class MatryoshkaProjectionHead(nn.Module):
    """Independent per-Scale projection heads over nested Representation prefixes."""

    def __init__(
        self,
        scales,
        use_bn=False,
        nlayers=3,
        hidden_dim=2048,
        bottleneck_dim=256,
        mlp_bias=True,
    ):
        super().__init__()
        self.scales = list(scales)
        self.heads = nn.ModuleList(
            [
                ProjectionHead(
                    in_dim=scale,
                    use_bn=use_bn,
                    nlayers=nlayers,
                    hidden_dim=hidden_dim,
                    bottleneck_dim=bottleneck_dim,
                    mlp_bias=mlp_bias,
                )
                for scale in self.scales
            ]
        )

    def forward(self, x):
        return [head(x[:, :scale]) for scale, head in zip(self.scales, self.heads)]


def _build_mlp(
    nlayers, in_dim, bottleneck_dim, hidden_dim=None, use_bn=False, bias=True
):
    if nlayers == 1:
        return nn.Linear(in_dim, bottleneck_dim, bias=bias)
    else:
        layers = [nn.Linear(in_dim, hidden_dim, bias=bias)]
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
