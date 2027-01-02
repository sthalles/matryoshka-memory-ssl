"""Compact Multi-Scale Patch Memory Bank and Coarse-to-Fine Patch Routing.

Designed specifically to leverage non-parametric FIFO Memory Banks for dense
masked patch modeling without large parametric prototype codebooks:
1. Compact per-Scale FIFO Patch Memory Banks (e.g., K_patch = [1024..8192]).
2. Per-image patch curation (`random` or teacher `[CLS]`-`attn_salient`) where
   all Scales enqueue the EXACT SAME `(image, patch_idx)` in FIFO lockstep.
3. Collapse-free Within-Memory stochastic Memory Blocks per Scale.
4. Coarse-to-Fine Patch Memory Routing: coarse Scale l teacher patches retrieve
   top-R coarse part neighbors and map those exact FIFO slots into Scale l+1
   via `map_slots_between_banks`.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from cross_memory import map_slots_between_banks
from memory_bank import MemoryBank


def resolve_patch_enqueue_sizes(
    scales,
    patch_memory_sizes,
    enqueue_global_batch,
    world_size=1,
    patch_enqueue_sizes=None,
    target_lifespan=64,
    cross_mode="none",
):
    """Resolve per-Scale global and per-rank Patch Memory Bank enqueue counts.

    When `patch_enqueue_sizes` is omitted and `cross_mode == "none"` with
    `target_lifespan > 0`, sets `enq_s = K_patch_s // target_lifespan` so every
    Patch Memory Bank shares the exact same FIFO slot lifespan across Scales.
    """
    n_scales = len(scales)
    mems = list(patch_memory_sizes)
    if len(mems) == 1:
        mems = mems * n_scales
    if len(mems) != n_scales:
        raise ValueError(
            f"--patch_memory_sizes length ({len(mems)}) must be 1 or match --scales ({n_scales})."
        )
    if world_size < 1:
        raise ValueError(f"world_size must be >= 1, got {world_size}")

    if patch_enqueue_sizes is not None:
        enqs = [int(x) for x in patch_enqueue_sizes]
        if len(enqs) == 1:
            enqs = enqs * n_scales
        if len(enqs) != n_scales:
            raise ValueError(
                f"--patch_enqueue_sizes length ({len(enqs)}) must be 1 or match --scales ({n_scales})."
            )
    elif cross_mode == "routed" or not target_lifespan or int(target_lifespan) <= 0:
        enqs = [int(enqueue_global_batch)] * n_scales
    else:
        lifespan = int(target_lifespan)
        enqs = []
        for scale, k in zip(scales, mems):
            if k % lifespan != 0:
                raise ValueError(
                    f"Patch Memory Bank size {k} for Scale {scale} must be divisible by "
                    f"--patch_memory_lifespan {lifespan}."
                )
            enqs.append(k // lifespan)

    if cross_mode == "routed" and len(set(enqs)) > 1:
        raise ValueError(
            f"Patch Routing (--patch_cross_memory_mode routed) requires identical per-Scale "
            f"enqueue sizes for FIFO lockstep; got {enqs}."
        )

    local_enqs = []
    for scale, k, enq in zip(scales, mems, enqs):
        if enq <= 0 or enq > enqueue_global_batch:
            raise ValueError(
                f"Patch enqueue size {enq} for Scale {scale} must be in [1, {enqueue_global_batch}]."
            )
        if enq % world_size != 0:
            raise ValueError(
                f"Patch enqueue size {enq} for Scale {scale} must be divisible by world_size={world_size}."
            )
        if k <= 0 or k % enq != 0:
            raise ValueError(
                f"Patch Memory Bank size {k} for Scale {scale} must be a positive multiple "
                f"of patch enqueue size {enq}."
            )
        local_enqs.append(enq // world_size)

    return enqs, local_enqs


def resolve_patch_memory_configs(
    scales,
    patch_memory_sizes,
    patch_partition_sizes,
    enqueue_global_batch,
    patch_enqueue_sizes=None,
):
    """Validate and broadcast per-Scale Patch Memory Bank and Block sizes."""
    n_scales = len(scales)
    mems = list(patch_memory_sizes)
    parts = list(patch_partition_sizes)
    if len(mems) == 1:
        mems = mems * n_scales
    if len(parts) == 1:
        parts = parts * n_scales
    if len(mems) != n_scales:
        raise ValueError(
            f"--patch_memory_sizes length ({len(mems)}) must be 1 or match --scales ({n_scales})."
        )
    if len(parts) != n_scales:
        raise ValueError(
            f"--patch_partition_sizes length ({len(parts)}) must be 1 or match --scales ({n_scales})."
        )
    if patch_enqueue_sizes is None:
        enqs = [int(enqueue_global_batch)] * n_scales
    else:
        enqs = [int(x) for x in patch_enqueue_sizes]
        if len(enqs) == 1:
            enqs = enqs * n_scales
        if len(enqs) != n_scales:
            raise ValueError(
                f"--patch_enqueue_sizes length ({len(enqs)}) must be 1 or match --scales ({n_scales})."
            )
    for scale, k, nb, enq in zip(scales, mems, parts, enqs):
        if k <= 0 or enq <= 0 or k % enq != 0:
            raise ValueError(
                f"Patch Memory Bank size {k} for Scale {scale} must be a positive multiple "
                f"of global patch enqueue count {enq}."
            )
        if nb <= 0 or k % nb != 0:
            raise ValueError(
                f"Patch Memory Block size {nb} for Scale {scale} must evenly divide "
                f"Patch Memory Bank size {k}."
            )
    return mems, parts


@torch.no_grad()
def select_patch_indices_for_enqueue(
    batch_size,
    num_patches,
    patches_per_image=1,
    mode="random",
    cls_attn=None,
    salient_top_frac=0.25,
    device=None,
):
    """Select `patches_per_image` patch indices per image for lockstep multi-Scale enqueue.

    Args:
        batch_size: number of images on this rank (e.g., second teacher global view).
        num_patches: total spatial patch tokens per image (e.g., 196 for 224/16).
        patches_per_image: how many patches per image to enqueue into each Patch Memory Bank.
        mode: 'random' (uniform without replacement) or 'attn_salient' (sample from the
            top `salient_top_frac` highest-[CLS]-attention patches weighted by attention,
            curating a foreground object-part dictionary while keeping diversity).
        cls_attn: optional (B, num_patches) non-negative teacher [CLS]->patch attention weights.
        salient_top_frac: fraction of top-attended patches to sample from in 'attn_salient' mode.
        device: target torch.device.
    Returns:
        LongTensor of shape (batch_size, patches_per_image).
    """
    if patches_per_image < 1 or patches_per_image > num_patches:
        raise ValueError(f"patches_per_image={patches_per_image} out of range [1, {num_patches}]")

    if mode == "random":
        scores = torch.rand(batch_size, num_patches, device=device)
        return torch.topk(scores, k=patches_per_image, dim=1, largest=True).indices

    if mode == "attn_salient":
        if cls_attn is None:
            raise ValueError("cls_attn tensor is required when patch_enqueue_mode='attn_salient'")
        attn = cls_attn.detach().float().clamp_min(1e-8)
        top_k = max(patches_per_image, int(round(num_patches * salient_top_frac)))
        top_k = min(top_k, num_patches)
        top_vals, top_idx = torch.topk(attn, k=top_k, dim=1, largest=True)
        probs = top_vals / top_vals.sum(dim=1, keepdim=True).clamp_min(1e-8)
        chosen_local = torch.multinomial(probs, num_samples=patches_per_image, replacement=False)
        return torch.gather(top_idx, dim=1, index=chosen_local)

    raise ValueError(f"Unknown patch_enqueue_mode: {mode}")


class PatchMemoryCriterion(nn.Module):
    """Within-Memory stochastic blocks + optional Coarse-to-Fine Patch Memory Routing.

    Operates on aligned masked patch logits `s_logits_list[l], t_logits_list[l]`
    of shape `(M, K_patch_l)` where row m is masked patch token m on this rank.
    """

    def __init__(
        self,
        memory_sizes,
        partition_sizes,
        cross_mode="none",
        routed_topk=256,
    ):
        super().__init__()
        self.memory_sizes = list(memory_sizes)
        self.partition_sizes = list(partition_sizes)
        self.cross_mode = cross_mode
        if cross_mode not in ("none", "routed"):
            raise ValueError(f"Unsupported patch cross_mode: {cross_mode}")

        n_transitions = max(0, len(self.memory_sizes) - 1)
        if isinstance(routed_topk, int):
            self.routed_topks = [int(routed_topk)] * n_transitions
        else:
            topks = [int(x) for x in routed_topk]
            if len(topks) == 1:
                self.routed_topks = topks * n_transitions
            elif len(topks) == n_transitions:
                self.routed_topks = topks
            else:
                raise ValueError(
                    f"--patch_routed_topk length ({len(topks)}) must be 1 or len(scales)-1 ({n_transitions})."
                )

        if self.cross_mode == "routed":
            for s_idx, topk in enumerate(self.routed_topks, start=1):
                if topk < 2 or topk > self.memory_sizes[s_idx - 1]:
                    raise ValueError(
                        f"patch_routed_topk={topk} at Scale index {s_idx} must be in "
                        f"[2, {self.memory_sizes[s_idx - 1]}]."
                    )

    @staticmethod
    def _ce_from_logits(student_logits, teacher_logits):
        """Teacher-to-student cross-entropy in fp32 for aligned (M, B_dim) logits."""
        t_probs = F.softmax(teacher_logits.float(), dim=-1)
        s_log_probs = F.log_softmax(student_logits.float(), dim=-1)
        return torch.sum(-t_probs * s_log_probs, dim=-1).mean()

    def within_memory_loss(self, s_logits, t_logits, block_size):
        """Stochastic Memory Block cross-entropy over one Scale's Patch Memory Bank."""
        k_size = s_logits.shape[1]
        n_blocks = k_size // block_size
        perm = torch.randperm(k_size, device=s_logits.device)
        s_perm = s_logits[:, perm].view(s_logits.shape[0], n_blocks, block_size)
        t_perm = t_logits[:, perm].view(t_logits.shape[0], n_blocks, block_size)
        t_probs = F.softmax(t_perm.float(), dim=-1)
        s_log_probs = F.log_softmax(s_perm.float(), dim=-1)
        return torch.sum(-t_probs * s_log_probs, dim=-1).mean()

    def forward(self, s_logits_list, t_logits_list, ptrs_before):
        """Compute (within_loss, within_per_scale, routed_loss, routed_per_scale)."""
        within_per_scale = []
        for s_logits, t_logits, nb in zip(s_logits_list, t_logits_list, self.partition_sizes):
            within_per_scale.append(self.within_memory_loss(s_logits, t_logits, nb))
        within_loss = sum(within_per_scale) / len(within_per_scale)

        zero = s_logits_list[0].new_tensor(0.0, dtype=torch.float32)
        if self.cross_mode == "none" or len(s_logits_list) < 2:
            return within_loss, within_per_scale, zero, [zero for _ in s_logits_list]

        routed_per_scale = [zero]
        for s_idx in range(1, len(s_logits_list)):
            k_coarse = self.memory_sizes[s_idx - 1]
            k_fine = self.memory_sizes[s_idx]
            ptr_coarse = ptrs_before[s_idx - 1]
            ptr_fine = ptrs_before[s_idx]
            topk = self.routed_topks[s_idx - 1]

            with torch.no_grad():
                coarse_slots = torch.topk(
                    t_logits_list[s_idx - 1].detach().float(),
                    k=topk,
                    dim=-1,
                    largest=True,
                    sorted=False,
                ).indices  # (M, topk)
                fine_slots = map_slots_between_banks(
                    coarse_slots, ptr_coarse, k_coarse, ptr_fine, k_fine
                )

            s_routed = torch.gather(s_logits_list[s_idx], dim=1, index=fine_slots)
            t_routed = torch.gather(t_logits_list[s_idx], dim=1, index=fine_slots)
            routed_per_scale.append(self._ce_from_logits(s_routed, t_routed))

        routed_loss = sum(routed_per_scale[1:]) / max(1, len(routed_per_scale) - 1)
        return within_loss, within_per_scale, routed_loss, routed_per_scale


def build_patch_memory_banks(memory_sizes, out_dim=256):
    """Build per-Scale compact FIFO Patch Memory Banks reusing `MemoryBank`."""
    return nn.ModuleList(
        [MemoryBank(ncrops=2, K=mem_size, out_dim=out_dim) for mem_size in memory_sizes]
    )
