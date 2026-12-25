"""Standard torchvision ImageFolder wrapper compatible with DINOv3 loaders & eval.

Usage in dataset_str:
    ImageFolder:split=TRAIN:root=/fp/projects01/ec35/data/IN2012
    ImageFolder:split=VAL:root=/fp/projects01/ec35/data/IN2012
"""

import os
from enum import Enum
from typing import Callable, Optional

import numpy as np
from torchvision.datasets import ImageFolder


class _Split(Enum):
    TRAIN = "train"
    VAL = "val"


class ImageFolderSplit(ImageFolder):
    """ImageFolder with split subdirectory resolution, fast get_targets(), and leakage guard."""

    Split = _Split

    def __init__(
        self,
        *,
        split: _Split,
        root: str,
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
        transforms: Optional[Callable] = None,
    ) -> None:
        del transforms
        split_dir = os.path.join(os.path.normpath(root), split.value)
        if not os.path.isdir(split_dir):
            raise FileNotFoundError(f"Expected split directory {split_dir!r} does not exist.")
        super().__init__(root=split_dir, transform=transform, target_transform=target_transform)
        self.split = split

        if split == _Split.TRAIN:
            forbidden = {"val", "validation", "test"}
            leaked = sorted(forbidden & {c.lower() for c in self.classes})
            if leaked:
                raise ValueError(
                    f"Training directory {split_dir!r} contains split folders {leaked} as classes. "
                    "Refusing to load to prevent val/test leakage."
                )

    def get_targets(self) -> np.ndarray:
        return np.asarray(self.targets, dtype=np.int64)

    def get_target(self, index: int) -> int:
        return int(self.targets[index])
