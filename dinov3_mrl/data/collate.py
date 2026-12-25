"""Batch collation for multi-crop DINOv3 + CyclicMask patch masking."""

import random

import torch


def collate_data_and_cast(
    samples_list,
    mask_ratio_tuple,
    mask_probability: float,
    dtype: torch.dtype,
    n_tokens: int,
    mask_generator,
):
    n_global_crops = len(samples_list[0][0]["global_crops"])
    n_local_crops = len(samples_list[0][0]["local_crops"])

    collated_global_crops = torch.stack(
        [s[0]["global_crops"][i] for i in range(n_global_crops) for s in samples_list]
    )
    collated_local_crops = (
        torch.stack([s[0]["local_crops"][i] for i in range(n_local_crops) for s in samples_list]).to(dtype)
        if n_local_crops > 0
        else None
    )

    B = len(collated_global_crops)
    n_samples_masked = max(1, min(B, int(round(B * mask_probability)))) if mask_probability > 0 else 0
    probs = torch.linspace(mask_ratio_tuple[0], mask_ratio_tuple[1], n_samples_masked + 1)

    masks_list = []
    for i in range(n_samples_masked):
        ratio = random.uniform(float(probs[i]), float(probs[i + 1]))
        num_masked = max(1, min(n_tokens - 1, int(round(n_tokens * ratio))))
        masks_list.append(torch.from_numpy(mask_generator(num_masked)).bool())
    for _ in range(n_samples_masked, B):
        masks_list.append(torch.from_numpy(mask_generator(0)).bool())

    random.shuffle(masks_list)

    collated_masks = torch.stack(masks_list).flatten(1)
    mask_indices_list = collated_masks.flatten().nonzero().flatten()

    return {
        "collated_global_crops": collated_global_crops.to(dtype),
        "collated_local_crops": collated_local_crops,
        "collated_masks": collated_masks,
        "mask_indices_list": mask_indices_list,
    }
