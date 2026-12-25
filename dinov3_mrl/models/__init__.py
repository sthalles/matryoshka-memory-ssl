# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import logging
from pathlib import Path
from typing import Union

import torch
import torch.nn as nn

from . import vision_transformer as vits

logger = logging.getLogger("dinov3_mrl")


def build_model(args, only_teacher: bool = False, img_size: int = 224, device=None):
    if "vit" not in args.arch:
        raise NotImplementedError(f"Unrecognized architecture {args.arch}")
    vit_kwargs = dict(
        img_size=img_size,
        patch_size=args.patch_size,
        in_chans=args.in_chans,
        pos_embed_rope_base=args.pos_embed_rope_base,
        pos_embed_rope_min_period=args.pos_embed_rope_min_period,
        pos_embed_rope_max_period=args.pos_embed_rope_max_period,
        pos_embed_rope_normalize_coords=args.pos_embed_rope_normalize_coords,
        pos_embed_rope_shift_coords=args.pos_embed_rope_shift_coords,
        pos_embed_rope_jitter_coords=args.pos_embed_rope_jitter_coords,
        pos_embed_rope_rescale_coords=args.pos_embed_rope_rescale_coords,
        pos_embed_rope_dtype=args.pos_embed_rope_dtype,
        qkv_bias=args.qkv_bias,
        layerscale_init=args.layerscale,
        norm_layer=args.norm_layer,
        ffn_layer=args.ffn_layer,
        ffn_bias=args.ffn_bias,
        proj_bias=args.proj_bias,
        n_storage_tokens=args.n_storage_tokens,
        mask_k_bias=args.mask_k_bias,
        untie_cls_and_patch_norms=args.untie_cls_and_patch_norms,
        untie_global_and_local_cls_norm=args.untie_global_and_local_cls_norm,
        device=device,
    )
    teacher = vits.__dict__[args.arch](**vit_kwargs)
    if only_teacher:
        return teacher, teacher.embed_dim
    student = vits.__dict__[args.arch](**vit_kwargs, drop_path_rate=args.drop_path_rate)
    return student, teacher, student.embed_dim


def build_model_from_cfg(cfg, only_teacher: bool = False):
    img_size = (
        cfg.crops.global_crops_size
        if isinstance(cfg.crops.global_crops_size, int)
        else max(cfg.crops.global_crops_size)
    )
    return build_model(cfg.student, only_teacher=only_teacher, img_size=img_size, device="meta")


def load_backbone_from_dcp_checkpoint(
    model: nn.Module,
    ckpt_dir: Union[str, Path],
    *,
    no_dist: bool = False,
    reader=None,
    metadata_keys: set[str] | None = None,
) -> None:
    """Load an unsharded teacher backbone directly from a DCP training checkpoint."""
    import torch.distributed.checkpoint as dcp
    import torch.distributed.checkpoint.filesystem as dcpfs

    reader = reader if reader is not None else dcpfs.FileSystemReader(ckpt_dir)
    if metadata_keys is None:
        metadata_keys = set(reader.read_metadata().state_dict_metadata.keys())

    inner_prefix = "model_ema.backbone."
    if not any(k.startswith(f"model.{inner_prefix}") for k in metadata_keys):
        raise RuntimeError(f"Unsupported DCP checkpoint layout in {ckpt_dir}: expected 'model.{inner_prefix}*'.")

    model_sd = model.state_dict()
    missing = [f"model.{inner_prefix}{k}" for k in model_sd if f"model.{inner_prefix}{k}" not in metadata_keys]
    if missing:
        raise RuntimeError(f"DCP checkpoint {ckpt_dir} missing {len(missing)} keys (e.g. {missing[:3]}).")

    load_targets = {f"{inner_prefix}{k}": v.clone() for k, v in model_sd.items()}
    dcp.load(
        {"model": load_targets},
        storage_reader=reader,
        planner=dcp.default_planner.DefaultLoadPlanner(allow_partial_load=True),
        no_dist=no_dist,
    )
    model.load_state_dict({k: load_targets[f"{inner_prefix}{k}"] for k in model_sd}, strict=True)


def build_model_for_eval(config, pretrained_weights: Union[str, Path] | None):
    model, _ = build_model_from_cfg(config, only_teacher=True)
    if pretrained_weights is None or pretrained_weights == "":
        model.to_empty(device="cuda")
        model.init_weights()
    elif Path(pretrained_weights).is_dir():
        import torch.distributed as dist
        import torch.distributed.checkpoint.filesystem as dcpfs

        reader = dcpfs.FileSystemReader(pretrained_weights)
        metadata_keys = set(reader.read_metadata().state_dict_metadata.keys())
        model.to_empty(device="cuda")
        model.init_weights()
        load_backbone_from_dcp_checkpoint(
            model, pretrained_weights, no_dist=not dist.is_initialized(), reader=reader, metadata_keys=metadata_keys
        )
    else:
        from dinov3_mrl.checkpointer import init_model_from_checkpoint_for_evals

        model.to_empty(device="cuda")
        model.init_weights()
        init_model_from_checkpoint_for_evals(model, pretrained_weights, "teacher")
    model.eval()
    return model
