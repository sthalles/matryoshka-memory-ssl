"""Pure FIFO Multi-Scale Memory Banks, Coarse-to-Fine Memory Routing, and Compact Patch Memory.

Implements Matryoshka Memory SSL directly on top of the DINOv3/FSDP2 backbone without
parametric prototype matrices:
1. Per-Scale circular FIFO Memory Banks updated in exact cross-Scale lockstep.
2. Global `[CLS]` Within-Memory Loss over stochastic Memory Blocks + Coarse-to-Fine
   Memory Routing over FIFO-aligned Routed Memory Blocks.
3. Compact Multi-Scale Patch Memory Banks (`K_patch <= 8192`) with lockstep per-image
   patch curation, Within-Memory stochastic Memory Blocks, and optional Patch Routing.
"""

from typing import Sequence

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from dinov3_mrl.distributed import get_process_subgroup


def recency_aligned_slot_ids(ptr_before: int, memory_size: int, recency_offsets: torch.Tensor) -> torch.Tensor:
    """Map recency offsets r in [0, K_shared - 1] (0 = newest) to physical FIFO slot indices."""
    return (ptr_before - 1 - recency_offsets) % memory_size


def map_slots_between_banks(
    slot_ids_src: torch.Tensor,
    ptr_src: int,
    k_src: int,
    ptr_dst: int,
    k_dst: int,
) -> torch.Tensor:
    """Map physical slot indices from src Memory Bank to dst Memory Bank (requires k_src <= k_dst).

    Preserves exact 1-to-1 historical image/patch identity across circular FIFO wrap-arounds.
    """
    if k_src > k_dst:
        raise ValueError(
            f"Cannot map all slots from larger bank (k_src={k_src}) into smaller bank (k_dst={k_dst})."
        )
    recency = (ptr_src - 1 - slot_ids_src) % k_src
    return (ptr_dst - 1 - recency) % k_dst


class FIFOMemoryBank(nn.Module):
    """Pure circular FIFO Memory Bank storing L2-normalized Teacher Embeddings."""

    def __init__(self, K: int, out_dim: int = 256):
        super().__init__()
        self.K = int(K)
        self.out_dim = int(out_dim)
        self.register_buffer("queue", torch.empty(self.out_dim, self.K, dtype=torch.float32))
        # Float buffer so DINOv3's NaN-fill check verifies explicit init_weights() ran.
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.float32))

    @torch.no_grad()
    def init_weights(self) -> None:
        init_q = F.normalize(torch.randn(self.out_dim, self.K, device=self.queue.device, dtype=torch.float32), dim=0)
        self.queue.copy_(init_q)
        self.queue_ptr.zero_()
        if dist.is_initialized():
            group = get_process_subgroup()
            dist.broadcast(self.queue, src=0, group=group)
            dist.broadcast(self.queue_ptr, src=0, group=group)

    @property
    def ptr(self) -> int:
        return int(self.queue_ptr.item()) % self.K

    @staticmethod
    @torch.no_grad()
    def concat_all_gather(tensor: torch.Tensor) -> torch.Tensor:
        if not dist.is_available() or not dist.is_initialized():
            return tensor
        group = get_process_subgroup()
        world_size = dist.get_world_size(group=group)
        gathered = [torch.empty_like(tensor) for _ in range(world_size)]
        dist.all_gather(gathered, tensor.contiguous(), group=group)
        return torch.cat(gathered, dim=0)

    @torch.no_grad()
    def update_queue(self, keys: torch.Tensor) -> None:
        """All-gather Teacher Embeddings across ranks and enqueue them in circular FIFO order."""
        keys = self.concat_all_gather(keys.detach())
        batch_size = keys.shape[0]
        if batch_size == 0:
            return
        if batch_size > self.K:
            keys = keys[-self.K :]
            batch_size = self.K

        keys_norm = F.normalize(keys.float(), dim=1, eps=1e-8).to(self.queue.dtype)
        ptr = self.ptr
        if ptr + batch_size <= self.K:
            self.queue[:, ptr : ptr + batch_size] = keys_norm.T
        else:
            slots = (torch.arange(batch_size, device=self.queue.device) + ptr) % self.K
            self.queue[:, slots] = keys_norm.T
        self.queue_ptr.fill_(float((ptr + batch_size) % self.K))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Cosine similarity logits between Embeddings `x` ([..., D]) and a snapshot of Memory Bank ([D, K])."""
        return x @ self.queue.clone().detach().to(x.dtype)

    @torch.no_grad()
    def effective_rank(self) -> float:
        """Compute RankMe effective rank of this Memory Bank's Embeddings (max = out_dim)."""
        sv = torch.linalg.svdvals(self.queue.float()).clamp_min(1e-12)
        p = sv / sv.sum()
        return float(torch.exp(-(p * torch.log(p)).sum()).item())


def _cross_view_ce_from_probs(
    student_views: Sequence[torch.Tensor],
    teacher_probs: Sequence[torch.Tensor],
    ignore_diagonal: bool = True,
) -> torch.Tensor:
    """Mean cross-view cross-entropy over all (student_view_i, teacher_view_j) pairs."""
    total = student_views[0].new_tensor(0.0, dtype=torch.float32)
    count = 0
    for i, s_logits in enumerate(student_views):
        c_dim = s_logits.shape[-1]
        s_flat = s_logits.float().reshape(-1, c_dim)
        for j, t_prob in enumerate(teacher_probs):
            if ignore_diagonal and i == j:
                continue
            total = total + F.cross_entropy(s_flat, t_prob.reshape(-1, c_dim))
            count += 1
    return total / max(count, 1)


def _validate_broadcast_list(values: Sequence[int], target_len: int, name: str) -> list[int]:
    vals = [int(v) for v in values]
    if len(vals) == 1:
        return vals * target_len
    if len(vals) != target_len:
        raise ValueError(f"{name} length ({len(vals)}) must be 1 or match target length ({target_len}).")
    return vals


def _build_scale_banks(
    scales: Sequence[int],
    memory_sizes: Sequence[int],
    block_sizes: Sequence[int],
    out_dim: int,
    cross_memory_mode: str,
    routed_topk: Sequence[int] | int,
    prefix: str,
) -> tuple[list[int], list[int], list[int], list[int], nn.ModuleList]:
    """Validate per-Scale Memory Bank / Memory Block / routing parameters and build FIFO banks."""
    scale_list = [int(s) for s in scales]
    n_scales = len(scale_list)
    mem_sizes = _validate_broadcast_list(memory_sizes, n_scales, f"{prefix}memory_sizes")
    blk_sizes = _validate_broadcast_list(block_sizes, n_scales, f"{prefix}block_sizes")
    for s, k, nb in zip(scale_list, mem_sizes, blk_sizes):
        if nb <= 0 or k % nb != 0:
            raise ValueError(f"{prefix}Memory Block size {nb} must evenly divide Memory Bank size {k} (Scale {s}).")

    if cross_memory_mode not in ("none", "routed"):
        raise ValueError(f"Unsupported {prefix}cross_memory_mode: {cross_memory_mode!r} (expected 'none' or 'routed').")

    n_transitions = max(0, n_scales - 1)
    topks = (
        [int(routed_topk)] * n_transitions
        if isinstance(routed_topk, int)
        else _validate_broadcast_list(routed_topk, n_transitions, f"{prefix}routed_topk")
    )
    banks = nn.ModuleList([FIFOMemoryBank(K=k, out_dim=out_dim) for k in mem_sizes])
    return scale_list, mem_sizes, blk_sizes, topks, banks


class MultiScaleGlobalMemory(nn.Module):
    """Per-Scale `[CLS]` FIFO Memory Banks with Within-Memory Blocks + Coarse-to-Fine Routing."""

    def __init__(
        self,
        scales: Sequence[int],
        memory_sizes: Sequence[int],
        block_sizes: Sequence[int],
        out_dim: int = 256,
        student_temp: float = 0.1,
        cross_memory_mode: str = "routed",
        routed_topk: Sequence[int] | int = (1024, 512, 256),
        ignore_diagonal: bool = True,
    ):
        super().__init__()
        self.scales, self.memory_sizes, self.block_sizes, self.routed_topks, self.banks = _build_scale_banks(
            scales=scales,
            memory_sizes=memory_sizes,
            block_sizes=block_sizes,
            out_dim=out_dim,
            cross_memory_mode=cross_memory_mode,
            routed_topk=routed_topk,
            prefix="",
        )
        self.cross_memory_mode = cross_memory_mode
        self.student_temp = float(student_temp)
        self.ignore_diagonal = bool(ignore_diagonal)

    @torch.no_grad()
    def init_weights(self) -> None:
        for bank in self.banks:
            bank.init_weights()

    def forward(
        self,
        student_embs_per_scale: Sequence[torch.Tensor],
        teacher_embs_per_scale: Sequence[torch.Tensor],
        *,
        n_student_crops: int,
        n_teacher_crops: int,
        teacher_temp: float,
        update_memory: bool = True,
    ) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor, list[torch.Tensor]]:
        num_scales = len(self.scales)
        device = student_embs_per_scale[0].device
        do_route = self.cross_memory_mode == "routed" and num_scales >= 2

        within_per_scale: list[torch.Tensor] = []
        zero = student_embs_per_scale[0].new_tensor(0.0, dtype=torch.float32)
        cross_per_scale: list[torch.Tensor] = [zero]

        prev_ptr = 0
        prev_k = 0
        prev_route_scores: torch.Tensor | None = None

        for s_idx in range(num_scales):
            bank = self.banks[s_idx]
            ptr_before = bank.ptr
            k_size = self.memory_sizes[s_idx]
            nb = self.block_sizes[s_idx]
            n_blocks = k_size // nb

            s_logits = bank(student_embs_per_scale[s_idx]).float() / self.student_temp
            with torch.no_grad():
                t_logits = bank(teacher_embs_per_scale[s_idx].detach()).float() / float(teacher_temp)
                if update_memory:
                    t_enq = teacher_embs_per_scale[s_idx].detach().chunk(n_teacher_crops)[1]
                    bank.update_queue(t_enq)

            # 1. Within-Memory Loss: stochastic Memory Blocks (compute & free teacher probs immediately)
            perm = torch.randperm(k_size, device=device)
            with torch.no_grad():
                t_probs = [
                    F.softmax(v[:, perm].view(v.shape[0], n_blocks, nb), dim=-1)
                    for v in t_logits.chunk(n_teacher_crops)
                ]
            s_views = [v[:, perm].view(v.shape[0], n_blocks, nb) for v in s_logits.chunk(n_student_crops)]
            within_per_scale.append(
                _cross_view_ce_from_probs(s_views, t_probs, ignore_diagonal=self.ignore_diagonal)
            )
            del s_views, t_probs

            # 2. Coarse-to-Fine Memory Routing from Scale s_idx - 1 -> Scale s_idx
            if do_route and s_idx > 0 and prev_route_scores is not None:
                topk_r = min(self.routed_topks[s_idx - 1], prev_k, k_size)
                with torch.no_grad():
                    if prev_k <= k_size:
                        top_slots_prev = prev_route_scores.topk(topk_r, dim=-1, largest=True, sorted=False).indices
                        routed_slots = map_slots_between_banks(top_slots_prev, prev_ptr, prev_k, ptr_before, k_size)
                    else:
                        recency = torch.arange(k_size, device=device)
                        shared_prev = recency_aligned_slot_ids(prev_ptr, prev_k, recency)
                        shared_curr = recency_aligned_slot_ids(ptr_before, k_size, recency)
                        top_rel = prev_route_scores[:, shared_prev].topk(topk_r, dim=-1, largest=True, sorted=False).indices
                        routed_slots = shared_curr[top_rel]
                    t_routed_probs = [
                        F.softmax(torch.gather(tv, dim=1, index=routed_slots), dim=-1)
                        for tv in t_logits.chunk(n_teacher_crops)
                    ]
                s_routed_views = [
                    torch.gather(sv, dim=1, index=routed_slots)
                    for sv in s_logits.chunk(n_student_crops)
                ]
                cross_per_scale.append(
                    _cross_view_ce_from_probs(s_routed_views, t_routed_probs, ignore_diagonal=self.ignore_diagonal)
                )
                del s_routed_views, t_routed_probs, routed_slots

            # Retain only the coarse averaged teacher scores for the next Scale transition
            if do_route and s_idx < num_scales - 1:
                with torch.no_grad():
                    prev_route_scores = sum(t_logits.chunk(n_teacher_crops)) / float(n_teacher_crops)
                prev_ptr = ptr_before
                prev_k = k_size
            else:
                prev_route_scores = None
            del s_logits, t_logits

        within_loss = sum(within_per_scale) / num_scales
        if not do_route:
            return within_loss, within_per_scale, zero, [zero for _ in range(num_scales)]

        cross_loss = sum(cross_per_scale[1:]) / max(1, num_scales - 1)
        return within_loss, within_per_scale, cross_loss, cross_per_scale


@torch.no_grad()
def select_random_patch_indices(
    batch_size: int,
    num_patches: int,
    patches_per_image: int = 1,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Select `patches_per_image` distinct patch indices per image for lockstep multi-Scale enqueue."""
    if patches_per_image < 1 or patches_per_image > num_patches:
        raise ValueError(f"patches_per_image={patches_per_image} out of range [1, {num_patches}].")
    scores = torch.rand(batch_size, num_patches, device=device)
    return torch.topk(scores, k=patches_per_image, dim=1, largest=True).indices


class MultiScalePatchMemory(nn.Module):
    """Compact per-Scale FIFO Patch Memory Banks with Within-Memory Blocks + optional Patch Routing."""

    def __init__(
        self,
        scales: Sequence[int],
        memory_sizes: Sequence[int],
        block_sizes: Sequence[int],
        out_dim: int = 256,
        student_temp: float = 0.1,
        cross_memory_mode: str = "none",
        routed_topk: Sequence[int] | int = (256, 128, 64),
    ):
        super().__init__()
        self.scales, self.memory_sizes, self.block_sizes, self.routed_topks, self.banks = _build_scale_banks(
            scales=scales,
            memory_sizes=memory_sizes,
            block_sizes=block_sizes,
            out_dim=out_dim,
            cross_memory_mode=cross_memory_mode,
            routed_topk=routed_topk,
            prefix="patch_",
        )
        self.cross_memory_mode = cross_memory_mode
        self.student_temp = float(student_temp)

    @torch.no_grad()
    def init_weights(self) -> None:
        for bank in self.banks:
            bank.init_weights()

    def forward(
        self,
        s_masked_embs_per_scale: Sequence[torch.Tensor],
        t_masked_embs_per_scale: Sequence[torch.Tensor],
        t_enq_embs_per_scale: Sequence[torch.Tensor],
        *,
        teacher_temp: float,
        update_memory: bool = True,
    ) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor, list[torch.Tensor]]:
        num_scales = len(self.scales)
        device = s_masked_embs_per_scale[0].device
        do_route = self.cross_memory_mode == "routed" and num_scales >= 2

        within_per_scale: list[torch.Tensor] = []
        zero = s_masked_embs_per_scale[0].new_tensor(0.0, dtype=torch.float32)
        routed_per_scale: list[torch.Tensor] = [zero]

        prev_ptr = 0
        prev_k = 0
        prev_coarse_slots: torch.Tensor | None = None

        for s_idx in range(num_scales):
            bank = self.banks[s_idx]
            ptr_before = bank.ptr
            k_size = self.memory_sizes[s_idx]
            nb = self.block_sizes[s_idx]
            n_blocks = k_size // nb

            queue_snap = bank.queue.clone().detach()
            s_emb = s_masked_embs_per_scale[s_idx]
            t_emb = t_masked_embs_per_scale[s_idx].detach()
            if update_memory:
                bank.update_queue(t_enq_embs_per_scale[s_idx].detach())

            # 1. Within-Memory Loss: compute block-by-block with fused cross_entropy to avoid
            #    materializing 4x giant [M, K_patch] fp32 copies simultaneously on large batches.
            perm = torch.randperm(k_size, device=device)
            scale_within = zero
            for b in range(n_blocks):
                blk_idx = perm[b * nb : (b + 1) * nb]
                q_blk = queue_snap[:, blk_idx]
                s_blk = (s_emb @ q_blk.to(s_emb.dtype)).float() / self.student_temp
                with torch.no_grad():
                    t_blk = (t_emb @ q_blk.to(t_emb.dtype)).float() / float(teacher_temp)
                    t_prob = F.softmax(t_blk, dim=-1)
                scale_within = scale_within + F.cross_entropy(s_blk, t_prob)
            within_per_scale.append(scale_within / float(n_blocks))

            # 2. Coarse-to-Fine Patch Routing from Scale s_idx - 1 -> Scale s_idx
            if do_route and s_idx > 0 and prev_coarse_slots is not None:
                with torch.no_grad():
                    fine_slots = map_slots_between_banks(prev_coarse_slots, prev_ptr, prev_k, ptr_before, k_size)
                    t_full = (t_emb @ queue_snap.to(t_emb.dtype)).float() / float(teacher_temp)
                    t_prob = F.softmax(torch.gather(t_full, dim=1, index=fine_slots), dim=-1)
                s_full = (s_emb @ queue_snap.to(s_emb.dtype)).float() / self.student_temp
                s_routed = torch.gather(s_full, dim=1, index=fine_slots)
                routed_per_scale.append(F.cross_entropy(s_routed, t_prob))
                del s_full, s_routed, t_prob, fine_slots
            else:
                t_full = None

            # Extract compact coarse top-k slot indices for next Scale transition, then free t_full
            if do_route and s_idx < num_scales - 1:
                topk = min(self.routed_topks[s_idx], k_size, self.memory_sizes[s_idx + 1])
                with torch.no_grad():
                    if t_full is None:
                        t_full = (t_emb @ queue_snap.to(t_emb.dtype)).float() / float(teacher_temp)
                    prev_coarse_slots = torch.topk(t_full, k=topk, dim=-1, largest=True, sorted=False).indices
                prev_ptr = ptr_before
                prev_k = k_size
            else:
                prev_coarse_slots = None
            del t_full, queue_snap

        within_loss = sum(within_per_scale) / num_scales
        if not do_route:
            return within_loss, within_per_scale, zero, [zero for _ in range(num_scales)]

        routed_loss = sum(routed_per_scale[1:]) / max(1, num_scales - 1)
        return within_loss, within_per_scale, routed_loss, routed_per_scale
