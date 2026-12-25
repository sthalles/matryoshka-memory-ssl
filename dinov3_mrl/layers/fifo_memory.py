"""Pure FIFO Multi-Scale Memory Banks, Coarse-to-Fine Memory Routing, and Compact Patch Memory.

Implements our Matryoshka Memory SSL objective directly on top of the DINOv3/FSDP2
backbone without parametric prototype matrices:
1. Per-Scale circular FIFO Memory Banks updated in exact cross-Scale lockstep.
2. Global [CLS] Within-Memory Loss over stochastic Memory Blocks + Coarse-to-Fine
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
        # Ensure identical initial random Memory Bank across all distributed ranks.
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
        new_ptr = (ptr + batch_size) % self.K
        self.queue_ptr.fill_(float(new_ptr))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Cosine similarity logits between Embeddings `x` ([..., D]) and Memory Bank ([D, K])."""
        return x @ self.queue.clone().detach().to(x.dtype)

    @torch.no_grad()
    def effective_rank(self) -> float:
        """Compute RankMe effective rank of this Memory Bank's Embeddings (max = out_dim)."""
        sv = torch.linalg.svdvals(self.queue.float())
        sv = sv.clamp_min(1e-12)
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
        log_p = F.log_softmax(s_logits.float(), dim=-1)
        for j, t_prob in enumerate(teacher_probs):
            if ignore_diagonal and i == j:
                continue
            total = total + torch.sum(-t_prob * log_p, dim=-1).mean()
            count += 1
    return total / max(count, 1)


def _validate_broadcast_list(values: Sequence[int], target_len: int, name: str) -> list[int]:
    vals = [int(v) for v in values]
    if len(vals) == 1:
        return vals * target_len
    if len(vals) != target_len:
        raise ValueError(f"{name} length ({len(vals)}) must be 1 or match target length ({target_len}).")
    return vals


class MultiScaleGlobalMemory(nn.Module):
    """Per-Scale `[CLS]` FIFO Memory Banks with Within-Memory Blocks + Coarse-to-Fine Routing."""

    def __init__(
        self,
        scales: Sequence[int],
        memory_sizes: Sequence[int],
        partition_sizes: Sequence[int],
        out_dim: int = 256,
        student_temp: float = 0.1,
        cross_memory_mode: str = "routed",
        routed_topk: Sequence[int] | int = (1024, 512, 256),
        ignore_diagonal: bool = True,
    ):
        super().__init__()
        self.scales = [int(s) for s in scales]
        n_scales = len(self.scales)
        self.memory_sizes = _validate_broadcast_list(memory_sizes, n_scales, "memory_sizes")
        self.partition_sizes = _validate_broadcast_list(partition_sizes, n_scales, "partition_sizes")
        for s, k, nb in zip(self.scales, self.memory_sizes, self.partition_sizes):
            if nb <= 0 or k % nb != 0:
                raise ValueError(f"Memory Block size {nb} must evenly divide Memory Bank size {k} (Scale {s}).")

        if cross_memory_mode not in ("none", "routed"):
            raise ValueError(f"Unsupported cross_memory_mode: {cross_memory_mode!r} (expected 'none' or 'routed').")
        self.cross_memory_mode = cross_memory_mode
        self.student_temp = float(student_temp)
        self.ignore_diagonal = bool(ignore_diagonal)

        n_transitions = max(0, n_scales - 1)
        if isinstance(routed_topk, int):
            self.routed_topks = [int(routed_topk)] * n_transitions
        else:
            self.routed_topks = _validate_broadcast_list(routed_topk, n_transitions, "routed_topk")

        self.banks = nn.ModuleList([FIFOMemoryBank(K=k, out_dim=out_dim) for k in self.memory_sizes])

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
        """Compute Within-Memory Loss and Coarse-to-Fine Routed Cross-Memory Loss.

        Args:
            student_embs_per_scale: list of S tensors, each `[n_student_crops * B, D]`
                ordered `[global_0, global_1, local_0, ...]`.
            teacher_embs_per_scale: list of S tensors, each `[n_teacher_crops * B, D]`
                ordered `[global_0, global_1]`.
        Returns:
            (within_loss, within_per_scale, cross_loss, cross_per_scale)
        """
        num_scales = len(self.scales)
        device = student_embs_per_scale[0].device

        ptrs_before: list[int] = []
        s_logits_list: list[torch.Tensor] = []
        t_logits_list: list[torch.Tensor] = []
        within_per_scale: list[torch.Tensor] = []

        for s_idx in range(num_scales):
            bank = self.banks[s_idx]
            # Capture FIFO pointer BEFORE enqueue so Routed Memory Blocks align 1-to-1 across Scales.
            ptrs_before.append(bank.ptr)

            s_logits = bank(student_embs_per_scale[s_idx]).float() / self.student_temp
            with torch.no_grad():
                t_logits = bank(teacher_embs_per_scale[s_idx].detach()).float() / float(teacher_temp)
                if update_memory:
                    t_enq = teacher_embs_per_scale[s_idx].detach().chunk(n_teacher_crops)[1]
                    bank.update_queue(t_enq)

            s_logits_list.append(s_logits)
            t_logits_list.append(t_logits)

            # Within-Memory Loss: stochastic Memory Blocks per Scale
            k_size = self.memory_sizes[s_idx]
            nb = self.partition_sizes[s_idx]
            n_blocks = k_size // nb
            perm = torch.randperm(k_size, device=device)

            s_views = [
                v[:, perm].view(v.shape[0], n_blocks, nb) for v in s_logits.chunk(n_student_crops)
            ]
            t_probs = [
                F.softmax(v[:, perm].view(v.shape[0], n_blocks, nb), dim=-1)
                for v in t_logits.chunk(n_teacher_crops)
            ]
            within_per_scale.append(
                _cross_view_ce_from_probs(s_views, t_probs, ignore_diagonal=self.ignore_diagonal)
            )

        within_loss = sum(within_per_scale) / num_scales

        zero = within_loss.new_tensor(0.0, dtype=torch.float32)
        if self.cross_memory_mode == "none" or num_scales < 2:
            return within_loss, within_per_scale, zero, [zero for _ in range(num_scales)]

        # Coarse-to-Fine Memory Routing (Scale s-1 -> Scale s)
        cross_per_scale: list[torch.Tensor] = [zero]
        for s_idx in range(1, num_scales):
            k_prev = self.memory_sizes[s_idx - 1]
            k_curr = self.memory_sizes[s_idx]
            topk_r = min(self.routed_topks[s_idx - 1], k_prev, k_curr)

            with torch.no_grad():
                t_prev_views = t_logits_list[s_idx - 1].detach().chunk(n_teacher_crops)
                route_scores = sum(t_prev_views) / float(n_teacher_crops)  # [B, K_{s-1}]
                if k_prev <= k_curr:
                    top_slots_prev = route_scores.topk(topk_r, dim=-1, largest=True, sorted=False).indices
                    routed_slots = map_slots_between_banks(
                        top_slots_prev, ptrs_before[s_idx - 1], k_prev, ptrs_before[s_idx], k_curr
                    )
                else:
                    recency = torch.arange(k_curr, device=device)
                    shared_prev = recency_aligned_slot_ids(ptrs_before[s_idx - 1], k_prev, recency)
                    shared_curr = recency_aligned_slot_ids(ptrs_before[s_idx], k_curr, recency)
                    top_rel = route_scores[:, shared_prev].topk(topk_r, dim=-1, largest=True, sorted=False).indices
                    routed_slots = shared_curr[top_rel]

            s_routed_views = [
                torch.gather(sv, dim=1, index=routed_slots)
                for sv in s_logits_list[s_idx].chunk(n_student_crops)
            ]
            t_routed_probs = [
                F.softmax(torch.gather(tv, dim=1, index=routed_slots), dim=-1)
                for tv in t_logits_list[s_idx].detach().chunk(n_teacher_crops)
            ]
            cross_per_scale.append(
                _cross_view_ce_from_probs(s_routed_views, t_routed_probs, ignore_diagonal=self.ignore_diagonal)
            )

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
        partition_sizes: Sequence[int],
        out_dim: int = 256,
        student_temp: float = 0.1,
        cross_memory_mode: str = "none",
        routed_topk: Sequence[int] | int = (256, 128, 64),
    ):
        super().__init__()
        self.scales = [int(s) for s in scales]
        n_scales = len(self.scales)
        self.memory_sizes = _validate_broadcast_list(memory_sizes, n_scales, "patch_memory_sizes")
        self.partition_sizes = _validate_broadcast_list(partition_sizes, n_scales, "patch_partition_sizes")
        for s, k, nb in zip(self.scales, self.memory_sizes, self.partition_sizes):
            if nb <= 0 or k % nb != 0:
                raise ValueError(f"Patch Memory Block size {nb} must evenly divide Patch Memory Bank size {k} (Scale {s}).")

        if cross_memory_mode not in ("none", "routed"):
            raise ValueError(f"Unsupported patch cross_memory_mode: {cross_memory_mode!r}.")
        self.cross_memory_mode = cross_memory_mode
        self.student_temp = float(student_temp)

        n_transitions = max(0, n_scales - 1)
        if isinstance(routed_topk, int):
            self.routed_topks = [int(routed_topk)] * n_transitions
        else:
            self.routed_topks = _validate_broadcast_list(routed_topk, n_transitions, "patch_routed_topk")

        self.banks = nn.ModuleList([FIFOMemoryBank(K=k, out_dim=out_dim) for k in self.memory_sizes])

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
        """Compute Patch Within-Memory Loss and optional Coarse-to-Fine Patch Routing Loss."""
        num_scales = len(self.scales)
        device = s_masked_embs_per_scale[0].device

        ptrs_before: list[int] = []
        s_logits_list: list[torch.Tensor] = []
        t_logits_list: list[torch.Tensor] = []
        within_per_scale: list[torch.Tensor] = []

        for s_idx in range(num_scales):
            bank = self.banks[s_idx]
            ptrs_before.append(bank.ptr)

            s_logits = bank(s_masked_embs_per_scale[s_idx]).float() / self.student_temp
            with torch.no_grad():
                t_logits = bank(t_masked_embs_per_scale[s_idx].detach()).float() / float(teacher_temp)
                if update_memory:
                    bank.update_queue(t_enq_embs_per_scale[s_idx].detach())

            s_logits_list.append(s_logits)
            t_logits_list.append(t_logits)

            # Stochastic Memory Blocks per Scale
            k_size = self.memory_sizes[s_idx]
            nb = self.partition_sizes[s_idx]
            n_blocks = k_size // nb
            perm = torch.randperm(k_size, device=device)
            s_perm = s_logits[:, perm].view(s_logits.shape[0], n_blocks, nb)
            t_perm = t_logits[:, perm].view(t_logits.shape[0], n_blocks, nb)
            t_probs = F.softmax(t_perm, dim=-1)
            s_log_probs = F.log_softmax(s_perm, dim=-1)
            within_per_scale.append(torch.sum(-t_probs * s_log_probs, dim=-1).mean())

        within_loss = sum(within_per_scale) / num_scales

        zero = within_loss.new_tensor(0.0, dtype=torch.float32)
        if self.cross_memory_mode == "none" or num_scales < 2:
            return within_loss, within_per_scale, zero, [zero for _ in range(num_scales)]

        # Coarse-to-Fine Patch Routing (Scale s-1 -> Scale s)
        routed_per_scale: list[torch.Tensor] = [zero]
        for s_idx in range(1, num_scales):
            k_coarse = self.memory_sizes[s_idx - 1]
            k_fine = self.memory_sizes[s_idx]
            topk = min(self.routed_topks[s_idx - 1], k_coarse, k_fine)

            with torch.no_grad():
                coarse_slots = torch.topk(
                    t_logits_list[s_idx - 1].detach().float(),
                    k=topk,
                    dim=-1,
                    largest=True,
                    sorted=False,
                ).indices
                fine_slots = map_slots_between_banks(
                    coarse_slots, ptrs_before[s_idx - 1], k_coarse, ptrs_before[s_idx], k_fine
                )

            s_routed = torch.gather(s_logits_list[s_idx], dim=1, index=fine_slots)
            t_routed = torch.gather(t_logits_list[s_idx].detach(), dim=1, index=fine_slots)
            t_probs = F.softmax(t_routed, dim=-1)
            s_log_probs = F.log_softmax(s_routed, dim=-1)
            routed_per_scale.append(torch.sum(-t_probs * s_log_probs, dim=-1).mean())

        routed_loss = sum(routed_per_scale[1:]) / max(1, num_scales - 1)
        return within_loss, within_per_scale, routed_loss, routed_per_scale
