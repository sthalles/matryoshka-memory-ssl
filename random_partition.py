import torch
import torch.nn as nn


class RandomPartition(nn.Module):
    """Stochastically partitions a Memory Bank's slots into disjoint Memory Blocks."""

    def __init__(self, ncrops, n_prototypes):
        super().__init__()
        self.ncrops = ncrops
        self.n_prototypes = n_prototypes

    def forward(self, student_output, teacher_output, partition_size):
        student_out = student_output.chunk(self.ncrops)
        teacher_out = teacher_output.detach().chunk(2)

        number_of_partitions = self.n_prototypes // partition_size
        assert number_of_partitions >= 1, (
            f"partition_size ({partition_size}) must be <= memory size ({self.n_prototypes})"
        )

        # Stochastic sampling without replacement into disjoint Memory Blocks
        rand_cluster_indices = torch.randperm(
            self.n_prototypes, device=student_output.device
        )[: number_of_partitions * partition_size]

        split_cluster_ids = torch.stack(
            torch.split(rand_cluster_indices, partition_size)
        )

        probs_list = []
        for log_view in student_out:
            predictions_group = self.get_logits_group(
                log_view, split_cluster_ids, partition_size
            )
            probs_list.append(predictions_group)

        targets_list = []
        for tar_view in teacher_out:
            targets_group = self.get_logits_group(
                tar_view, split_cluster_ids, partition_size
            )
            targets_list.append(targets_group)

        return probs_list, targets_list

    def get_logits_group(self, logits, split_cluster_ids, partition_size):
        logits_group = logits[:, split_cluster_ids.flatten()]
        logits_group = logits_group.split(partition_size, dim=1)
        logits = torch.stack(logits_group, dim=0)  # [N_BLOCKS, BS, BLOCK_SIZE]
        return logits
