import torch
import torch.nn as nn


def recency_aligned_slot_ids(ptr_before, memory_size, recency_offsets):
    """Map recency offsets r in [0, K_shared - 1] (0 = newest) to physical FIFO slot indices."""
    return (ptr_before - 1 - recency_offsets) % memory_size


def map_slots_between_banks(slot_ids_src, ptr_src, k_src, ptr_dst, k_dst):
    """Map physical slot indices from src Memory Bank to dst Memory Bank (requires k_src <= k_dst).

    Preserves exact 1-to-1 historical image identity across circular FIFO wrap-arounds.
    """
    if k_src > k_dst:
        raise ValueError(
            f"Cannot map all slots from larger bank (k_src={k_src}) into smaller bank (k_dst={k_dst})."
        )
    recency = (ptr_src - 1 - slot_ids_src) % k_src
    return (ptr_dst - 1 - recency) % k_dst


def gather_aligned_blocks(logits, ncrops, slot_ids, block_size):
    """Gather slot-aligned logits and reshape each view into [N_BLOCKS, BS, BLOCK_SIZE]."""
    views = logits.chunk(ncrops)
    out = []
    for view in views:
        selected = view[:, slot_ids]  # [BS, N_BLOCKS * BLOCK_SIZE]
        blocks = torch.stack(selected.split(block_size, dim=1), dim=0)
        out.append(blocks)
    return out


class CrossMemoryCriterion(nn.Module):
    """Cross-view cross-entropy across Scales over FIFO-recency Aligned Memory Blocks.

    Supported modes:
    - "none": disabled (returns 0).
    - "consensus": average teacher probabilities across all Scales over shared K_min
      Aligned Memory Blocks; train every student Scale to match the consensus target.
    - "fine_to_coarse": for every Scale a < S-1, align on K_min(a, S-1) and distill
      teacher@(finest Scale) -> student@(Scale a).
    - "bidirectional": for every ordered pair a != b, align on K_min(a, b) and match
      teacher@(Scale b) -> student@(Scale a).
    - "routed": Coarse-to-Fine Memory Routing. For each finer Scale s > 0, the
      coarser Scale s-1's teacher retrieves each image's top-R coarse neighbors,
      maps those exact historical images into Scale s's Memory Bank via circular
      FIFO alignment, and computes cross-view cross-entropy over those Routed
      Memory Blocks.
    """

    def __init__(self, ncrops, memory_sizes, partition_sizes, mode="consensus", routed_topk=1024):
        super().__init__()
        if mode not in ("none", "consensus", "fine_to_coarse", "bidirectional", "routed"):
            raise ValueError(f"Unsupported cross_memory_mode: {mode}")
        self.ncrops = ncrops
        self.memory_sizes = list(memory_sizes)
        self.partition_sizes = list(partition_sizes)
        self.mode = mode

        num_routed = max(len(self.memory_sizes) - 1, 0)
        if isinstance(routed_topk, int):
            self.routed_topks = [routed_topk] * num_routed
        else:
            topks = list(routed_topk)
            if len(topks) == 1:
                self.routed_topks = topks * num_routed
            elif len(topks) == num_routed:
                self.routed_topks = topks
            else:
                raise ValueError(
                    f"routed_topk length ({len(topks)}) must be 1 or match num_scales - 1 ({num_routed})."
                )

    @staticmethod
    def _cross_entropy_from_probs(student_logits, teacher_probs):
        log_p = torch.log_softmax(student_logits, dim=-1)
        return torch.sum(-teacher_probs * log_p, dim=-1).mean()

    def _cross_view_loss_from_probs(self, student_blocks_list, teacher_probs_list):
        total = 0.0
        count = 0
        for i in range(len(student_blocks_list)):
            for j in range(len(teacher_probs_list)):
                if i == j:
                    continue
                total = total + self._cross_entropy_from_probs(
                    student_blocks_list[i], teacher_probs_list[j]
                )
                count += 1
        return total / count

    def forward(self, student_logits_list, teacher_logits_list, ptrs_before):
        num_scales = len(student_logits_list)
        if self.mode == "none" or num_scales < 2:
            zero = student_logits_list[0].new_tensor(0.0)
            return zero, [zero for _ in range(num_scales)]

        device = student_logits_list[0].device

        if self.mode == "consensus":
            k_shared = min(self.memory_sizes)
            block_size = min(self.partition_sizes)
            n_blocks = k_shared // block_size
            assert n_blocks >= 1, (
                f"Shared block_size ({block_size}) must be <= min memory_size ({k_shared})"
            )

            recency_perm = torch.randperm(k_shared, device=device)[: n_blocks * block_size]

            student_blocks_per_scale = []
            teacher_probs_per_scale = []
            for s_idx in range(num_scales):
                slot_ids = recency_aligned_slot_ids(
                    ptrs_before[s_idx], self.memory_sizes[s_idx], recency_perm
                )
                s_blocks = gather_aligned_blocks(
                    student_logits_list[s_idx], self.ncrops, slot_ids, block_size
                )
                t_blocks = gather_aligned_blocks(
                    teacher_logits_list[s_idx].detach(), 2, slot_ids, block_size
                )
                student_blocks_per_scale.append(s_blocks)
                teacher_probs_per_scale.append(
                    [torch.softmax(tb, dim=-1) for tb in t_blocks]
                )

            # Multi-Scale consensus teacher distribution per global view
            consensus_teacher_probs = [
                sum(teacher_probs_per_scale[s][v] for s in range(num_scales)) / num_scales
                for v in range(2)
            ]

            per_scale_losses = [
                self._cross_view_loss_from_probs(
                    student_blocks_per_scale[s], consensus_teacher_probs
                )
                for s in range(num_scales)
            ]
            total_loss = sum(per_scale_losses) / num_scales
            return total_loss, per_scale_losses

        if self.mode == "fine_to_coarse":
            top_idx = num_scales - 1
            per_scale_losses = [student_logits_list[0].new_tensor(0.0) for _ in range(num_scales)]
            active_losses = []
            for s_idx in range(num_scales - 1):
                k_shared = min(self.memory_sizes[s_idx], self.memory_sizes[top_idx])
                block_size = min(self.partition_sizes[s_idx], self.partition_sizes[top_idx])
                n_blocks = k_shared // block_size
                recency_perm = torch.randperm(k_shared, device=device)[: n_blocks * block_size]

                s_slots = recency_aligned_slot_ids(
                    ptrs_before[s_idx], self.memory_sizes[s_idx], recency_perm
                )
                t_slots = recency_aligned_slot_ids(
                    ptrs_before[top_idx], self.memory_sizes[top_idx], recency_perm
                )
                s_blocks = gather_aligned_blocks(
                    student_logits_list[s_idx], self.ncrops, s_slots, block_size
                )
                t_blocks = gather_aligned_blocks(
                    teacher_logits_list[top_idx].detach(), 2, t_slots, block_size
                )
                t_probs = [torch.softmax(tb, dim=-1) for tb in t_blocks]
                loss_s = self._cross_view_loss_from_probs(s_blocks, t_probs)
                per_scale_losses[s_idx] = loss_s
                active_losses.append(loss_s)

            total_loss = sum(active_losses) / len(active_losses)
            return total_loss, per_scale_losses

        if self.mode == "routed":
            per_scale_losses = [student_logits_list[0].new_tensor(0.0) for _ in range(num_scales)]
            active_losses = []
            for s_idx in range(1, num_scales):
                k_prev = self.memory_sizes[s_idx - 1]
                k_curr = self.memory_sizes[s_idx]
                topk_r = min(self.routed_topks[s_idx - 1], k_prev, k_curr)

                # Symmetric per-image coarse routing using averaged global teacher views
                t_prev_views = teacher_logits_list[s_idx - 1].detach().chunk(2)
                route_scores = 0.5 * (t_prev_views[0] + t_prev_views[1])  # [BS, K_{s-1}]
                if k_prev <= k_curr:
                    _, top_slots_prev = route_scores.topk(topk_r, dim=-1, largest=True, sorted=False)
                    routed_slots = map_slots_between_banks(
                        top_slots_prev, ptrs_before[s_idx - 1], k_prev, ptrs_before[s_idx], k_curr
                    )
                else:
                    # Fallback if coarser bank is larger than finer bank: route within shared recent K_curr
                    recency = torch.arange(k_curr, device=device)
                    shared_prev = recency_aligned_slot_ids(ptrs_before[s_idx - 1], k_prev, recency)
                    shared_curr = recency_aligned_slot_ids(ptrs_before[s_idx], k_curr, recency)
                    _, top_rel = route_scores[:, shared_prev].topk(
                        topk_r, dim=-1, largest=True, sorted=False
                    )
                    routed_slots = shared_curr[top_rel]

                s_views = [
                    torch.gather(sv, dim=1, index=routed_slots)
                    for sv in student_logits_list[s_idx].chunk(self.ncrops)
                ]
                t_probs = [
                    torch.softmax(torch.gather(tv, dim=1, index=routed_slots), dim=-1)
                    for tv in teacher_logits_list[s_idx].detach().chunk(2)
                ]
                loss_s = self._cross_view_loss_from_probs(s_views, t_probs)
                per_scale_losses[s_idx] = loss_s
                active_losses.append(loss_s)

            total_loss = sum(active_losses) / len(active_losses)
            return total_loss, per_scale_losses

        # mode == "bidirectional"
        per_scale_accum = [[] for _ in range(num_scales)]
        for a in range(num_scales):
            for b in range(num_scales):
                if a == b:
                    continue
                k_shared = min(self.memory_sizes[a], self.memory_sizes[b])
                block_size = min(self.partition_sizes[a], self.partition_sizes[b])
                n_blocks = k_shared // block_size
                recency_perm = torch.randperm(k_shared, device=device)[: n_blocks * block_size]

                s_slots = recency_aligned_slot_ids(
                    ptrs_before[a], self.memory_sizes[a], recency_perm
                )
                t_slots = recency_aligned_slot_ids(
                    ptrs_before[b], self.memory_sizes[b], recency_perm
                )
                s_blocks = gather_aligned_blocks(
                    student_logits_list[a], self.ncrops, s_slots, block_size
                )
                t_blocks = gather_aligned_blocks(
                    teacher_logits_list[b].detach(), 2, t_slots, block_size
                )
                t_probs = [torch.softmax(tb, dim=-1) for tb in t_blocks]
                per_scale_accum[a].append(self._cross_view_loss_from_probs(s_blocks, t_probs))

        per_scale_losses = [sum(vals) / len(vals) for vals in per_scale_accum]
        total_loss = sum(per_scale_losses) / num_scales
        return total_loss, per_scale_losses
