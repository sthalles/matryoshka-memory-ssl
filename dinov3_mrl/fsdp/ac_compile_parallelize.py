# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import logging
from functools import partial
from itertools import pairwise
from typing import Any

import torch
import torch.distributed as dist
from torch import nn

try:
    from torch.distributed._composable.fsdp import MixedPrecisionPolicy, fully_shard
except ImportError:
    pass
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh

# from torch.distributed.fsdp import register_fsdp_forward_method
try:
    from torch.distributed.fsdp._fully_shard._fsdp_state import FSDPState
except ImportError:
    FSDPState = None
from torch.utils.checkpoint import create_selective_checkpoint_contexts

from dinov3_mrl.utils import utils

logger = logging.getLogger("dinov3_mrl")


def get_activation_checkpoint_wrapper(cfg):
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper

    if cfg.train.checkpointing_full:
        _checkpointing_wrapper = checkpoint_wrapper
        logger.info("using selective checkpointing on backbone with full checkpointing policy")
    else:
        _save_list = [
            # mm
            torch.ops.aten.mm.default,
            torch.ops.aten._scaled_mm.default,
            # attentions
            torch.ops.aten._scaled_dot_product_efficient_attention.default,
            torch.ops.aten._scaled_dot_product_flash_attention.default,
            torch.ops._c10d_functional.reduce_scatter_tensor.default,
        ]
        _checkpointing_wrapper = partial(
            checkpoint_wrapper,
            context_fn=partial(create_selective_checkpoint_contexts, _save_list),
            preserve_rng_state=True,
        )
        logger.info("using selective checkpointing on backbone with selective policy")
    return _checkpointing_wrapper


def activation_checkpoint_transformer(cfg, model: nn.Module):
    _checkpointing_wrapper = get_activation_checkpoint_wrapper(cfg)
    for block_id, b in enumerate(model.blocks):
        model.blocks[block_id] = _checkpointing_wrapper(b)


def wrap_compile_block(module: nn.Module, use_cuda_graphs: bool, is_backbone_block: bool) -> nn.Module:
    if use_cuda_graphs and is_backbone_block:
        module.compile(fullgraph=True, dynamic=False, options={"triton.cudagraphs": True})
    else:
        module.compile()
    return module


def compile_transformer(cfg, model: nn.Module):
    assert isinstance(model.blocks, nn.ModuleList)
    for block_id, block in enumerate(model.blocks):
        model.blocks[block_id] = wrap_compile_block(block, cfg.train.cudagraphs, is_backbone_block=True)


_SHARDING_STRATEGY_RESHARD: dict[str, bool] = {
    "SHARD_GRAD_OP": False,
    "FULL_SHARD": True,
}


def should_reshard_after_forward(cfg: Any) -> bool:
    """Map config sharding_strategy to FSDP2 reshard_after_forward policy.

    SHARD_GRAD_OP (ZeRO-2) keeps parameters unsharded between forward and backward
    (reshard_after_forward=False), eliminating concurrent backward AllGather/ReduceScatter
    streams on the shared NCCL/RCCL communicator and halving backward communication.
    """
    strategy = str(cfg.compute_precision.sharding_strategy)
    if strategy not in _SHARDING_STRATEGY_RESHARD:
        raise ValueError(
            f"Unsupported sharding_strategy {strategy!r}; expected one of {sorted(_SHARDING_STRATEGY_RESHARD)}"
        )
    return _SHARDING_STRATEGY_RESHARD[strategy]


def unify_fsdp_comm_context(trained_model: nn.ModuleDict) -> None:
    """Bind all submodels of trained_model (backbone and projection heads) to one FSDPCommContext.

    nn.ModuleDict cannot be passed directly to fully_shard(), so each submodel is its own
    FSDP2 root. Sharing backbone's FSDPCommContext ensures every submodel schedules AllGather
    and ReduceScatter on the same unified CUDA streams rather than racing concurrent streams
    onto a single NCCL/RCCL communicator during backward.
    """
    root_state: FSDPState = trained_model["backbone"]._get_fsdp_state()
    root_state._lazy_init()
    shared_comm_ctx = root_state._comm_ctx
    for k, submod in trained_model.items():
        if k == "backbone":
            continue
        sub_state: FSDPState = submod._get_fsdp_state()
        sub_state._lazy_init()
        for state in sub_state._state_ctx.all_states:
            state._comm_ctx = shared_comm_ctx
            if state._fsdp_param_group is not None:
                state._fsdp_param_group.comm_ctx = shared_comm_ctx


def fsdp_transformer(fsdp_config: dict[str, Any], model: nn.Module, reshard_after_forward: bool = True):
    # Backbone - FSDP every block
    blocks = model.blocks
    assert isinstance(blocks, nn.ModuleList)
    for block_id, block in enumerate(blocks):
        blocks[block_id] = fully_shard(block, **fsdp_config, reshard_after_forward=reshard_after_forward)
    prev_block: FSDPState
    next_block: FSDPState
    for prev_block, next_block in pairwise(blocks):
        prev_block.set_modules_to_forward_prefetch([next_block])
        if reshard_after_forward:
            next_block.set_modules_to_backward_prefetch([prev_block])
    fully_shard(model, **fsdp_config, reshard_after_forward=reshard_after_forward)
    # register_fsdp_forward_method(model, "get_intermediate_layers")


def ac_compile_parallelize(
    trained_model: nn.ModuleDict,
    inference_only_models: list[nn.ModuleDict],
    cfg: Any,
    trained_model_process_group: dist.ProcessGroup | None = None,
    inference_only_models_process_groups: list[dist.ProcessGroup] | None = None,
) -> None:
    """
    Order of the wrappers:
    1/ Activation checkpointing on blocks
    2/ Compile blocks
    3/ FSDP blocks + global model
    """
    assert (
        isinstance(trained_model, nn.ModuleDict) and "backbone" in trained_model
    ), f"{trained_model} does not contain a backbone?"
    logger.info("DISTRIBUTED FSDP -- preparing model for distributed training")
    if utils.has_batchnorms(trained_model):
        raise NotImplementedError

    from dinov3_mrl.models.vision_transformer import DinoVisionTransformer

    # FSDP utils for each architecture type
    ARCH_TYPE_MAP = {
        DinoVisionTransformer: {
            "compile_fn": compile_transformer,
            "fsdp_fn": fsdp_transformer,
            "activation_checkpointing_fn": activation_checkpoint_transformer,
        },
    }

    # 1/ AC on blocks
    if cfg.train.checkpointing:
        ARCH_TYPE_MAP[type(trained_model.backbone)]["activation_checkpointing_fn"](cfg, trained_model["backbone"])
    # 2/ Compile blocks
    all_models = [trained_model] + inference_only_models
    if trained_model_process_group is None and inference_only_models_process_groups is None:
        all_pgs = [None] * len(all_models)
    elif trained_model_process_group is None:
        all_pgs = [None] + inference_only_models_process_groups
    elif inference_only_models_process_groups is None:
        all_pgs = [trained_model_process_group] + [None] * len(inference_only_models_process_groups)
    else:
        all_pgs = [trained_model_process_group] + inference_only_models_process_groups
    if cfg.train.compile:
        for model in all_models:
            for k in model:
                if k == "backbone":
                    ARCH_TYPE_MAP[type(model[k])]["compile_fn"](cfg, model[k])
                else:
                    model[k] = wrap_compile_block(model[k], use_cuda_graphs=False, is_backbone_block=False)
    DTYPE_MAP = {
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
        "fp32": torch.float32,
    }
    mp_policy = MixedPrecisionPolicy(
        param_dtype=DTYPE_MAP[cfg.compute_precision.param_dtype],
        reduce_dtype=DTYPE_MAP[cfg.compute_precision.reduce_dtype],
    )
    trained_reshard = should_reshard_after_forward(cfg)
    for model, pg in zip(all_models, all_pgs):
        is_trained = model is trained_model
        reshard_after_forward = trained_reshard if is_trained else True
        if pg is None:
            world_mesh = init_device_mesh(
                "cuda",
                mesh_shape=(dist.get_world_size(),),
                mesh_dim_names=("dp",),
            )
        else:
            world_mesh = DeviceMesh.from_group(pg, "cuda")
        fsdp_config = {"mesh": world_mesh, "mp_policy": mp_policy}
        for k in model:
            if k == "backbone":
                ARCH_TYPE_MAP[type(model[k])]["fsdp_fn"](
                    fsdp_config, model[k], reshard_after_forward=reshard_after_forward
                )
            else:
                model[k] = fully_shard(model[k], **fsdp_config, reshard_after_forward=reshard_after_forward)

    # 4/ Move to `cuda` device
    for model in all_models:
        model.to_empty(device="cuda")

    # Unify FSDPCommContext across trained submodels (backbone/heads) so all backward
    # collectives serialize on one reduce_scatter_stream instead of racing across roots.
    unify_fsdp_comm_context(trained_model)

    # 5/ FSDP2: Reshard immediately after forward for inference-only models
    for model in inference_only_models:
        for k in model:
            fsdp_state: FSDPState = model[k]._get_fsdp_state()
            if not fsdp_state._fsdp_param_group:
                continue
            mi = fsdp_state._fsdp_param_group.post_forward_mesh_info
            fsdp_state._lazy_init()
            fsdp_state._fsdp_param_group.post_forward_mesh_info = mi
