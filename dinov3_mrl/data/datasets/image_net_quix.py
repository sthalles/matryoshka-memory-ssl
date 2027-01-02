"""Minimal QuixDataset-backed ImageNet-1K loader for Olivia sharded tar storage."""

import json
import os
import tarfile
import time
from collections import defaultdict
from enum import Enum
from pathlib import Path
from typing import Callable

import numpy as np
from torch.utils.data import Dataset
from torchvision.datasets.vision import StandardTransform


class _Split(Enum):
    TRAIN = "train"
    VAL = "val"


class ImageNetQuix(Dataset):
    """Standard ImageNet-1K train/val wrapper around `quixdata.QuixDataset`."""

    Split = _Split

    def __init__(
        self,
        *,
        split: _Split,
        root: str,
        transform: Callable | None = None,
        target_transform: Callable | None = None,
        transforms: Callable | None = None,
    ) -> None:
        from quixdata import QuixDataset

        self.split = split
        self.root = os.path.normpath(root)
        self.transform = transform
        self.target_transform = target_transform
        self.transforms = transforms if transforms is not None else StandardTransform(transform, target_transform)

        is_train = split == _Split.TRAIN
        self.quix = QuixDataset(
            dataset=os.path.basename(self.root),
            loc=os.path.dirname(self.root),
            train=is_train,
            override_extensions=("jpg", "cls"),
            train_idx_fname="train.idx.json",
            val_idx_fname="val.idx.json",
        )
        self._targets_cache: np.ndarray | None = None
        synset_path = Path(self.root) / "synset_match.json"
        if synset_path.is_file():
            with open(synset_path, encoding="utf-8") as f:
                self.class_to_idx = {str(s): i for i, s in enumerate(json.load(f))}

    def get_targets(self) -> np.ndarray:
        """Resolve int64 ImageNet-1K class IDs without decoding JPEGs."""
        if self._targets_cache is not None:
            return self._targets_cache.copy()

        idx_fname = "train.idx.json" if self.split == _Split.TRAIN else "val.idx.json"
        with open(os.path.join(self.root, idx_fname), encoding="utf-8") as f:
            shard_index = json.load(f)

        records = []
        for shard_idx, shard_name in enumerate(sorted(shard_index.keys())):
            exts = shard_index[shard_name]
            if ".jpg" not in exts or ".cls" not in exts:
                continue
            jpg_map, cls_map = exts[".jpg"], exts[".cls"]
            for name in set(jpg_map).intersection(cls_map):
                records.append((shard_idx, min(jpg_map[name], cls_map[name]), name, shard_name, cls_map[name]))
        records.sort(key=lambda r: (r[0], r[1]))

        synset_path = Path(self.root) / "synset_match.json"
        if synset_path.is_file():
            with open(synset_path, encoding="utf-8") as f:
                synset_to_idx = {str(s): i for i, s in enumerate(json.load(f))}
            mapped = [synset_to_idx.get(r[2].split("_", 1)[0]) for r in records]
            if all(m is not None for m in mapped):
                self._targets_cache = np.asarray(mapped, dtype=np.int64)
                return self._targets_cache.copy()

        targets = np.empty(len(records), dtype=np.int64)
        by_shard: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for entry_idx, (_s_idx, _off, _name, shard_name, cls_off) in enumerate(records):
            by_shard[shard_name].append((cls_off, entry_idx))
        for shard_name, items in by_shard.items():
            items.sort(key=lambda x: x[0])
            with tarfile.open(os.path.join(self.root, shard_name), "r") as tar:
                assert tar.fileobj is not None
                for cls_off, entry_idx in items:
                    tar.fileobj.seek(cls_off)
                    member = tarfile.TarInfo.fromtarfile(tar)
                    extracted = tar.extractfile(member)
                    assert extracted is not None
                    targets[entry_idx] = int(extracted.read().decode("utf-8").strip())

        self._targets_cache = targets
        return self._targets_cache.copy()

    def __len__(self) -> int:
        return len(self.quix)

    def __getitem__(self, index: int):
        last_err: Exception | None = None
        for attempt in range(5):
            try:
                image, target = self.quix[index]
                break
            except (OSError, tarfile.TarError) as err:
                last_err = err
                if attempt == 4:
                    raise
                time.sleep(0.2 * (attempt + 1))
        else:
            assert last_err is not None
            raise last_err
        target = int(target)
        if self.transforms is not None:
            image, target = self.transforms(image, target)
        return image, target
