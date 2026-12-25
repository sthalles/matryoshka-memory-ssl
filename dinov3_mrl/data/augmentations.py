# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import logging

import torch
from torchvision.transforms import v2

from dinov3_mrl.data.transforms import (
    IMAGENET_DEFAULT_MEAN,
    IMAGENET_DEFAULT_STD,
    GaussianBlur,
    make_normalize_transform,
)

logger = logging.getLogger("dinov3_mrl")


class DataAugmentationDINO:
    """Multi-crop DINOv3 image augmentation pipeline (2 global + N local crops)."""

    def __init__(
        self,
        global_crops_scale,
        local_crops_scale,
        local_crops_number: int,
        global_crops_size: int = 224,
        local_crops_size: int = 96,
        horizontal_flips: bool = True,
        mean=IMAGENET_DEFAULT_MEAN,
        std=IMAGENET_DEFAULT_STD,
    ):
        self.local_crops_number = int(local_crops_number)

        logger.info(
            "DataAugmentationDINO | global=%d %s | local=%dx%d %s | hflip=%s",
            global_crops_size,
            global_crops_scale,
            self.local_crops_number,
            local_crops_size,
            local_crops_scale,
            horizontal_flips,
        )

        self.geometric_augmentation_global = v2.Compose(
            [
                v2.RandomResizedCrop(
                    global_crops_size,
                    scale=global_crops_scale,
                    interpolation=v2.InterpolationMode.BICUBIC,
                ),
                v2.RandomHorizontalFlip(p=0.5 if horizontal_flips else 0.0),
            ]
        )
        self.geometric_augmentation_local = v2.Compose(
            [
                v2.RandomResizedCrop(
                    local_crops_size,
                    scale=local_crops_scale,
                    interpolation=v2.InterpolationMode.BICUBIC,
                ),
                v2.RandomHorizontalFlip(p=0.5 if horizontal_flips else 0.0),
            ]
        )

        color_jittering = v2.Compose(
            [
                v2.RandomApply(
                    [v2.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1)],
                    p=0.8,
                ),
                v2.RandomGrayscale(p=0.2),
            ]
        )
        normalize = v2.Compose(
            [
                v2.ToImage(),
                v2.ToDtype(torch.float32, scale=True),
                make_normalize_transform(mean=mean, std=std),
            ]
        )

        self.global_transfo1 = v2.Compose([color_jittering, GaussianBlur(p=1.0), normalize])
        self.global_transfo2 = v2.Compose(
            [color_jittering, GaussianBlur(p=0.1), v2.RandomSolarize(threshold=128, p=0.2), normalize]
        )
        self.local_transfo = v2.Compose([color_jittering, GaussianBlur(p=0.5), normalize])

    def __call__(self, image):
        global_crop_1 = self.global_transfo1(self.geometric_augmentation_global(image))
        global_crop_2 = self.global_transfo2(self.geometric_augmentation_global(image))
        local_crops = [
            self.local_transfo(self.geometric_augmentation_local(image))
            for _ in range(self.local_crops_number)
        ]
        return {"global_crops": [global_crop_1, global_crop_2], "local_crops": local_crops}
