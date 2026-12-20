# Adapted directly from valeoai/Franca (Apache License 2.0):
#   - franca/layers/mrl_dino_head.py (MRLDINOHead)
#   - franca/loss/mrl_dino_loss.py (MRLDINOLoss)
#
# Preserves Franca's exact nested Matryoshka parametric projection head and
# per-scale Sinkhorn-Knopp optimal-transport clustering loss for controlled
# equal-compute comparisons against non-parametric Memory-Bank SSL.

from typing import List, Optional

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import trunc_normal_
from torch.nn.utils.parametrizations import weight_norm


def _build_mlp(nlayers, in_dim, bottleneck_dim, hidden_dim=None, use_bn=False, bias=True):
    if nlayers == 1:
        return nn.Linear(in_dim, bottleneck_dim, bias=bias)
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
    if use_bn:
        layers.append(nn.BatchNorm1d(bottleneck_dim))
    layers.append(nn.GELU())
    return nn.Sequential(*layers)


class MRLDINOHead(nn.Module):
    """Franca's Nested Matryoshka Clustering Head (copied from valeoai/Franca).

    Attaches an independent linear projection, 3-layer MLP, and weight-normalized
    parametric prototype codebook of size `int(out_dim * (dim / nesting_list[-1]))`
    to each nested Representation Scale prefix `x[..., :dim]`.
    """

    def __init__(
        self,
        in_dim,
        out_dim,
        use_bn=False,
        nlayers=3,
        hidden_dim=2048,
        bottleneck_dim=384,
        mlp_bias=True,
        nesting_list=None,
    ):
        super().__init__()
        nlayers = max(nlayers, 1)
        self.nesting_list = [in_dim // 2, in_dim] if nesting_list is None else list(nesting_list)
        if any(dim <= 0 or dim > in_dim for dim in self.nesting_list):
            raise ValueError(f"Invalid nesting_list {self.nesting_list} for in_dim={in_dim}")

        self.matryoshka_projections = nn.ModuleList(
            [nn.Linear(dim, dim, bias=mlp_bias) for dim in self.nesting_list]
        )
        self.mlps = nn.ModuleList(
            [
                _build_mlp(
                    nlayers,
                    dim,
                    bottleneck_dim,
                    hidden_dim=hidden_dim,
                    use_bn=use_bn,
                    bias=mlp_bias,
                )
                for dim in self.nesting_list
            ]
        )
        self.prototype_counts = [
            int(out_dim * (dim / self.nesting_list[-1])) for dim in self.nesting_list
        ]
        raw_last_layers = [
            nn.Linear(bottleneck_dim, n_proto, bias=False)
            for n_proto in self.prototype_counts
        ]
        # Initialize raw Linear weights before applying weight_norm (so trunc_normal_
        # mutates the actual parameter tensor rather than weight_norm's computed property).
        self.apply(self._init_weights)
        for layer in raw_last_layers:
            self._init_weights(layer)
        self.last_layers = nn.ModuleList([weight_norm(layer) for layer in raw_last_layers])
        for layer in self.last_layers:
            layer.parametrizations.weight.original0.data.fill_(1.0)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        outputs = []
        for i, dim in enumerate(self.nesting_list):
            h = self.matryoshka_projections[i](x[..., :dim])
            h = self.mlps[i](h)
            h = F.normalize(h, dim=-1, p=2)
            out = self.last_layers[i](h)
            outputs.append(out)
        return tuple(outputs)


class MRLDINOLoss(nn.Module):
    """Franca's independent per-scale Sinkhorn-Knopp Matryoshka loss (from valeoai/Franca)."""

    def __init__(
        self,
        student_temp=0.1,
        sinkhorn_iterations=3,
        relative_importance: Optional[List[float]] = None,
    ):
        super().__init__()
        self.student_temp = student_temp
        self.sinkhorn_iterations = sinkhorn_iterations
        self.relative_importance = relative_importance

    @torch.no_grad()
    def sinkhorn_knopp_teacher(self, teacher_output_tuple, teacher_temp):
        """Run Sinkhorn-Knopp optimal transport independently per nested scale."""
        results = []
        world_size = dist.get_world_size() if dist.is_initialized() else 1
        for t_out in teacher_output_tuple:
            t_out = t_out.float()
            # Numerical stability shift before exp (exact Sinkhorn invariance)
            t_scaled = (t_out / teacher_temp)
            t_scaled = t_scaled - t_scaled.max(dim=-1, keepdim=True).values
            Q = torch.exp(t_scaled).t()  # (K, 2*B)
            B = Q.shape[1] * world_size
            K = Q.shape[0]

            # Normalize matrix so entries sum to 1 globally
            sum_Q = Q.sum()
            if dist.is_initialized():
                dist.all_reduce(sum_Q)
            Q /= sum_Q.clamp_min(1e-12)

            for _ in range(self.sinkhorn_iterations):
                sum_of_rows = torch.sum(Q, dim=1, keepdim=True)
                if dist.is_initialized():
                    dist.all_reduce(sum_of_rows)
                Q /= sum_of_rows.clamp_min(1e-12)
                Q /= K
                Q /= torch.sum(Q, dim=0, keepdim=True).clamp_min(1e-12)
                Q /= B

            Q *= B
            results.append(Q.t())  # (2*B, K), rows sum to 1
        return tuple(results)

    def forward(self, student_output_tuple, teacher_output_tuple, teacher_temp, n_student_crops, n_teacher_crops=2):
        """Compute cross-view cross-entropy independently at every nested scale and return (mean_loss, per_scale_losses)."""
        teacher_probs_tuple = self.sinkhorn_knopp_teacher(teacher_output_tuple, teacher_temp)
        per_scale_losses = []
        weights = self.relative_importance or [1.0] * len(student_output_tuple)

        for s_out, t_probs in zip(student_output_tuple, teacher_probs_tuple):
            student_views = s_out.float().chunk(n_student_crops)
            teacher_views = t_probs.float().chunk(n_teacher_crops)
            scale_loss = s_out.new_tensor(0.0, dtype=torch.float32)
            n_terms = 0
            for t_idx, t_p in enumerate(teacher_views):
                for s_idx, s_v in enumerate(student_views):
                    if s_idx == t_idx:
                        continue
                    lsm = F.log_softmax(s_v / self.student_temp, dim=-1)
                    scale_loss = scale_loss + torch.sum(-t_p * lsm, dim=-1).mean()
                    n_terms += 1
            per_scale_losses.append(scale_loss / max(1, n_terms))

        total = sum(w * l for w, l in zip(weights, per_scale_losses)) / sum(weights)
        return total, per_scale_losses
