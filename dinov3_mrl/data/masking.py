"""CyclicMask (inverted block masking + random 2D circular shift, from valeoai/Franca)."""

import math
import random

import numpy as np


class BlockMasking:
    """Contiguous block masking with optional 2D circular shift."""

    def __init__(self, input_size: tuple[int, int], roll: bool = True, min_aspect: float = 0.3, max_aspect: float | None = None):
        self.height, self.width = input_size
        self.roll = roll
        max_aspect = max_aspect or 1.0 / min_aspect
        self.log_aspect_ratio = (math.log(min_aspect), math.log(max_aspect))

    def __call__(self, num_masking_patches: int = 0) -> np.ndarray:
        if num_masking_patches <= 0:
            return np.zeros((self.height, self.width), dtype=bool)

        num_masking_patches = min(num_masking_patches, self.height * self.width)
        min_lar = max(self.log_aspect_ratio[0], math.log(num_masking_patches / (self.width**2)))
        max_lar = min(self.log_aspect_ratio[1], math.log(self.height**2 / (num_masking_patches + 1e-5)))
        if min_lar > max_lar:
            min_lar = max_lar

        aspect_ratio = math.exp(random.uniform(min_lar, max_lar))
        h = min(int(math.ceil(math.sqrt(num_masking_patches * aspect_ratio))), self.height)
        w = min(int(math.ceil(math.sqrt(num_masking_patches / aspect_ratio))), self.width)

        top = 0 if h >= self.height else random.randint(0, self.height - h)
        left = 0 if w >= self.width else random.randint(0, self.width - w)

        mask = np.zeros((self.height, self.width), dtype=bool)
        mask[top : top + h, left : left + w] = True
        ids = np.where(mask.flatten())[0][:num_masking_patches]
        flat = np.zeros(self.height * self.width, dtype=bool)
        flat[ids] = True
        mask = flat.reshape((self.height, self.width))

        if self.roll:
            shift_x = random.randint(0, self.height - 1)
            shift_y = random.randint(0, self.width - 1)
            mask = np.roll(mask, (shift_x, shift_y), (0, 1))
        return mask


class InverseBlockMasking(BlockMasking):
    """CyclicMask: masks everything except a contiguous 2D circularly-shifted visible block."""

    def __call__(self, num_masking_patches: int = 0) -> np.ndarray:
        total_patches = self.height * self.width
        if num_masking_patches <= 0:
            return np.zeros((self.height, self.width), dtype=bool)
        if num_masking_patches >= total_patches:
            return np.ones((self.height, self.width), dtype=bool)
        complement_patches = max(1, total_patches - num_masking_patches)
        return ~super().__call__(complement_patches)


class MaskingGenerator:
    """CyclicMask generator matching ADR-0006 and `masking.py` on `main`."""

    def __init__(
        self,
        input_size: int | tuple[int, int],
        min_aspect: float = 0.3,
        max_aspect: float | None = None,
        use_inverse_block: bool = True,
        roll: bool = True,
    ):
        if not isinstance(input_size, tuple):
            input_size = (input_size, input_size)
        self.height, self.width = input_size
        self.num_patches = self.height * self.width
        cls = InverseBlockMasking if use_inverse_block else BlockMasking
        self.block_masker = cls(
            input_size=(self.height, self.width),
            roll=roll,
            min_aspect=min_aspect,
            max_aspect=max_aspect,
        )

    def __call__(self, num_masking_patches: int = 0) -> np.ndarray:
        return self.block_masker(num_masking_patches)
