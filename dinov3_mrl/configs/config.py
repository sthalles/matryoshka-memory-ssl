# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import logging
import math
import os
import pathlib
import sys
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any, List, Optional

from omegaconf import DictConfig, OmegaConf

import dinov3_mrl.distributed as distributed
from dinov3_mrl.logging import cleanup_logging, setup_logging
from dinov3_mrl.utils import fix_random_seeds, get_conda_env, get_sha

logger = logging.getLogger("dinov3_mrl")


@dataclass
class DinoV3SetupArgs:
    config_file: str
    pretrained_weights: str | None = None
    shard_unsharded_model: bool = False
    output_dir: str | None = None
    opts: List[Any] = field(default_factory=lambda: [])

    def __post_init__(self):
        if OmegaConf.is_config(self.opts):
            self.opts = OmegaConf.to_object(self.opts)


def apply_scaling_rules_to_cfg(cfg):
    assert distributed.is_enabled(), "Setup distributed to get global size!"
    world_bs = cfg.train.batch_size_per_gpu * distributed.get_world_size()
    if cfg.optim.scaling_rule == "linear_wrt_256":
        old_lr = cfg.optim.lr
        cfg.optim.lr *= world_bs / 256.0
        logger.info("linear_wrt_256 scaling LR: %.6g -> %.6g (global_bs=%d)", old_lr, cfg.optim.lr, world_bs)
    elif cfg.optim.scaling_rule == "sqrt_wrt_1024":
        old_lr = cfg.optim.lr
        cfg.optim.lr *= 4.0 * math.sqrt(world_bs / 1024.0)
        logger.info("sqrt_wrt_1024 scaling LR: %.6g -> %.6g (global_bs=%d)", old_lr, cfg.optim.lr, world_bs)
    return cfg


def write_config(cfg, output_dir: str, name: str = "config.yaml") -> str:
    output_dir = os.path.abspath(output_dir)
    saved_cfg_path = os.path.join(output_dir, name)
    if distributed.is_main_process():
        logger.info(OmegaConf.to_yaml(cfg))
        os.makedirs(output_dir, exist_ok=True)
        with open(saved_cfg_path, "w", encoding="utf-8") as f:
            OmegaConf.save(config=cfg, f=f)
    return saved_cfg_path


def get_default_config() -> DictConfig:
    p = pathlib.Path(__file__).parent / "ssl_default_config.yaml"
    return OmegaConf.load(p)


def get_cfg_from_args(args: DinoV3SetupArgs, strict: bool = True) -> DictConfig:
    overrides = [*args.opts]
    if args.output_dir is not None:
        overrides.append(f"train.output_dir={os.path.realpath(args.output_dir)}")

    cfg = OmegaConf.load(args.config_file)
    opts_cfg = OmegaConf.from_cli(overrides)
    default_cfg = get_default_config()
    if strict:
        OmegaConf.set_struct(default_cfg, True)
    return OmegaConf.merge(default_cfg, cfg, opts_cfg)


def setup_config(args: DinoV3SetupArgs, strict_cfg: bool = True, save: bool = True) -> DictConfig:
    cfg = get_cfg_from_args(args, strict=strict_cfg)
    logger.info("\n".join(f"{k}: {v}" for k, v in sorted(dict(vars(args)).items())))
    if save and args.output_dir is not None:
        write_config(cfg, args.output_dir)
    if distributed.is_enabled():
        apply_scaling_rules_to_cfg(cfg)
    return cfg


def setup_job(
    output_dir: Optional[str] = None,
    distributed_enabled: bool = True,
    logging_enabled: bool = True,
    seed: Optional[int] = 0,
    restrict_print_to_main_process: bool = True,
    distributed_timeout: timedelta | None = None,
) -> None:
    if output_dir is not None:
        output_dir = os.path.realpath(output_dir)
        os.makedirs(output_dir, exist_ok=True)

    if logging_enabled:
        setup_logging(
            output=output_dir,
            level=logging.INFO,
            log_to_stdout_only_in_main_process=restrict_print_to_main_process,
        )

    if distributed_enabled:
        distributed.enable(
            overwrite=True,
            nccl_async_error_handling=True,
            restrict_print_to_main_process=restrict_print_to_main_process,
            timeout=distributed_timeout,
        )

    if seed is not None:
        rank = distributed.get_rank()
        fix_random_seeds(seed + rank)

    log = logging.getLogger("dinov3_mrl")
    log.info("git:\n  %s\n", get_sha())
    conda_env_name, conda_env_path = get_conda_env()
    log.info("conda env: %s (%s)", conda_env_name, conda_env_path)
    log.info("python path: %s", sys.path)


def exit_job(distributed_enabled: bool = True, logging_enabled: bool = True) -> None:
    if distributed_enabled:
        distributed.disable()
    if logging_enabled:
        cleanup_logging()
