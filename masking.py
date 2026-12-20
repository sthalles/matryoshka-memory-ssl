# BlockMasking, InverseBlockMasking, and MaskingGenerator adapted directly from
# valeoai/Franca (franca/data/masking.py, Apache License 2.0).
# Implements CyclicMask (inverted block mask + 2D circular shift) and a batch
# mask sampling helper for masked patch-memory SSL.

import math
import random

import numpy as np
import torch


class BlockMasking:
    """Block masking strategy for patch-based masking."""

    def __init__(
        self,
        input_size,
        roll=True,
        min_aspect=0.5,
        max_aspect=None,
    ):
        self.height, self.width = input_size
        self.roll = roll
        max_aspect = max_aspect or 1.0 / min_aspect
        self.log_aspect_ratio = (math.log(min_aspect), math.log(max_aspect))

    def __call__(self, num_masking_patches=0):
        if num_masking_patches == 0:
            return np.zeros((self.height, self.width), dtype=bool)

        num_masking_patches = min(num_masking_patches, self.height * self.width)

        min_lar = max(self.log_aspect_ratio[0], np.log(num_masking_patches / (self.width ** 2)))
        max_lar = min(
            self.log_aspect_ratio[1],
            np.log(self.height ** 2 / (num_masking_patches + 1e-5)),
        )
        if min_lar > max_lar:
            min_lar = max_lar

        aspect_ratio = math.exp(random.uniform(min_lar, max_lar))
        h = int(np.ceil(math.sqrt(num_masking_patches * aspect_ratio)))
        w = int(np.ceil(math.sqrt(num_masking_patches / aspect_ratio)))

        h = min(h, self.height)
        w = min(w, self.width)

        top = 0 if h >= self.height else random.randint(0, self.height - h)
        left = 0 if w >= self.width else random.randint(0, self.width - w)

        mask = np.zeros((self.height, self.width), dtype=bool)
        mask[top : top + h, left : left + w] = True

        ids = np.where(mask.flatten())[0]
        if len(ids) > num_masking_patches:
            ids = ids[:num_masking_patches]

        mask = np.zeros((self.height, self.width), dtype=bool).flatten()
        mask[ids] = True
        mask = mask.reshape((self.height, self.width))

        if self.roll:
            shift_x = random.randint(0, mask.shape[0] - 1)
            shift_y = random.randint(0, mask.shape[1] - 1)
            mask = np.roll(mask, (shift_x, shift_y), (0, 1))

        return mask


class InverseBlockMasking(BlockMasking):
    """Inverse block masking strategy - masks everything except a contiguous rolled block."""

    def __call__(self, num_masking_patches=0):
        total_patches = self.height * self.width
        if num_masking_patches == 0:
            return np.zeros((self.height, self.width), dtype=bool)
        if num_masking_patches >= total_patches:
            return np.ones((self.height, self.width), dtype=bool)
        complement_patches = max(1, total_patches - num_masking_patches)
        mask = super().__call__(complement_patches)
        return ~mask


class MaskingGenerator:
    """Generator for creating CyclicMask / block / random patch masks (from valeoai/Franca)."""

    def __init__(
        self,
        input_size,
        num_masking_patches=None,
        min_num_patches=4,
        max_num_patches=None,
        min_aspect=0.3,
        max_aspect=None,
        use_block_masking=True,
        use_inverse_block=True,
        roll=True,
    ):
        if not isinstance(input_size, tuple):
            input_size = (input_size,) * 2
        self.height, self.width = input_size
        self.num_patches = self.height * self.width
        self.num_masking_patches = num_masking_patches
        self.min_num_patches = min_num_patches
        self.max_num_patches = num_masking_patches if max_num_patches is None else max_num_patches

        max_aspect = max_aspect or 1.0 / min_aspect
        self.log_aspect_ratio = (math.log(min_aspect), math.log(max_aspect))

        self.use_block_masking = use_block_masking
        self.use_inverse_block = use_inverse_block
        if self.use_block_masking:
            cls = InverseBlockMasking if self.use_inverse_block else BlockMasking
            self.block_masker = cls(
                input_size=(self.height, self.width),
                roll=roll,
                min_aspect=min_aspect,
                max_aspect=max_aspect,
            )

    def get_shape(self):
        return self.height, self.width

    def _mask(self, mask, max_mask_patches):
        delta = 0
        for _ in range(10):
            target_area = random.uniform(self.min_num_patches, max_mask_patches)
            aspect_ratio = math.exp(random.uniform(*self.log_aspect_ratio))
            h = int(round(math.sqrt(target_area * aspect_ratio)))
            w = int(round(math.sqrt(target_area / aspect_ratio)))
            if w < self.width and h < self.height:
                top = random.randint(0, self.height - h)
                left = random.randint(0, self.width - w)
                num_masked = mask[top : top + h, left : left + w].sum()
                if 0 < h * w - num_masked <= max_mask_patches:
                    for i in range(top, top + h):
                        for j in range(left, left + w):
                            if mask[i, j] == 0:
                                mask[i, j] = 1
                                delta += 1
                if delta > 0:
                    break
        return delta

    def __call__(self, num_masking_patches=0):
        if self.use_block_masking:
            return self.block_masker(num_masking_patches)

        mask = np.zeros(shape=self.get_shape(), dtype=bool)
        mask_count = 0
        while mask_count < num_masking_patches:
            max_mask_patches = min(num_masking_patches - mask_count, self.max_num_patches)
            delta = self._mask(mask, max_mask_patches)
            if delta == 0:
                break
            mask_count += delta
        return mask


def sample_batch_patch_masks(
    batch_size,
    mask_generator,
    mask_prob=0.5,
    mask_ratio_min=0.1,
    mask_ratio_max=0.5,
    device=None,
):
    """Sample a boolean patch mask tensor of shape (batch_size, H, W).

    Guarantees at least 1 masked image per rank so DDP ranks never have 0 masked
    tokens (preventing collective deadlocks).
    """
    h, w = mask_generator.get_shape()
    n_patches = h * w
    n_masked_imgs = max(1, min(batch_size, int(round(batch_size * mask_prob))))
    ratios = np.linspace(mask_ratio_min, mask_ratio_max, n_masked_imgs + 1)

    masks = []
    for i in range(n_masked_imgs):
        r = random.uniform(ratios[i], ratios[i + 1])
        n_mask = max(1, min(n_patches - 1, int(round(n_patches * r))))
        masks.append(mask_generator(n_mask))
    for _ in range(batch_size - n_masked_imgs):
        masks.append(np.zeros((h, w), dtype=bool))
    random.shuffle(masks)

    mask_tensor = torch.from_numpy(np.stack(masks, axis=0)).bool()
    if device is not None:
        mask_tensor = mask_tensor.to(device, non_blocking=True)
    return mask_tensor
