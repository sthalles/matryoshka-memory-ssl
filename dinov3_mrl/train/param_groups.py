# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import logging
from collections import defaultdict

logger = logging.getLogger("dinov3_mrl")

_NO_WD_TOKENS = ("norm", "gamma", "fourier_w", "cls_token", "mask_token", "storage_tokens")


def get_vit_lr_decay_rate(name: str, lr_decay_rate: float = 1.0, num_layers: int = 12, force_is_backbone: bool = False) -> float:
    """Layer-wise learning-rate decay multiplier for ViT blocks."""
    layer_id = num_layers + 1
    if name.startswith("backbone") or force_is_backbone:
        if any(tok in name for tok in ("pos_embed", "patch_embed", "mask_token", "cls_token", "storage_tokens")):
            layer_id = 0
        elif ".blocks." in name and ".residual." not in name:
            layer_id = int(name[name.find(".blocks.") :].split(".")[2]) + 1
        elif "blocks." in name and "residual." not in name:
            layer_id = int(name[name.find("blocks.") :].split(".")[1]) + 1
    return lr_decay_rate ** (num_layers + 1 - layer_id)


def fuse_params_groups(all_params_groups, keys=("lr_multiplier", "wd_multiplier")):
    fused_params_groups = defaultdict(lambda: {"params": []})
    for d in all_params_groups:
        identifier = "_".join(f"{k}{d[k]}" for k in keys)
        for k in keys:
            fused_params_groups[identifier][k] = d[k]
        fused_params_groups[identifier]["params"].append(d["params"])
    return list(fused_params_groups.values())


def get_params_groups_with_decay_fsdp(model, lr_decay_rate: float = 1.0, patch_embed_lr_mult: float = 1.0):
    """Build parameter groups with layer-wise LR decay and zero WD on biases/norms/tokens."""
    inner = model.module if hasattr(model, "module") else model
    is_backbone = hasattr(inner, "blocks")
    n_blocks = len(inner.blocks) if is_backbone else 0

    all_param_groups = []
    for name, param in model.named_parameters():
        name = remove_fsdp_compile_names(name)
        if not param.requires_grad:
            continue
        decay_rate = get_vit_lr_decay_rate(name, lr_decay_rate, num_layers=n_blocks, force_is_backbone=is_backbone)
        d = {
            "name": name,
            "params": param,
            "lr_multiplier": decay_rate,
            "wd_multiplier": 1.0,
        }
        if name.endswith("bias") or any(tok in name for tok in _NO_WD_TOKENS):
            d["wd_multiplier"] = 0.0
        if "patch_embed" in name:
            d["lr_multiplier"] *= patch_embed_lr_mult

        all_param_groups.append(d)
    return all_param_groups


def remove_fsdp_compile_names(name: str) -> str:
    for prefix in ("_fsdp_wrapped_module.", "_checkpoint_wrapped_module.", "parametrizations.", "module.", "_orig_mod."):
        name = name.replace(prefix, "")
    return name.removesuffix(".original")
