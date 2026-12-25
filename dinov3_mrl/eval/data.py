"""Minimal dataset label helpers for DINOv3 multi-Scale evaluation."""

import logging
from functools import lru_cache

import torch

logger = logging.getLogger("dinov3_mrl")


@lru_cache(maxsize=1)
def get_labels(dataset) -> torch.Tensor:
    logger.info("Resolving dataset labels...")
    if hasattr(dataset, "get_targets"):
        labels = dataset.get_targets()
    elif hasattr(dataset, "get_target"):
        labels = [dataset.get_target(i) for i in range(len(dataset))]
    else:
        labels = [dataset[i][1] for i in range(len(dataset))]
    return torch.as_tensor(labels, dtype=torch.long)


def get_num_classes(dataset) -> int:
    labels = get_labels(dataset)
    if labels.ndim > 1:
        return int(labels.shape[1])
    return int(labels.max().item() + 1)
