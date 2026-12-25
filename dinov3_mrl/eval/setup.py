"""Checkpoint loading and autocast context setup for DINOv3 Matryoshka evaluation."""

from dataclasses import dataclass
from typing import Tuple, TypedDict

import torch
import torch.backends.cudnn as cudnn

from dinov3_mrl.configs import DinoV3SetupArgs, setup_config
from dinov3_mrl.models import build_model_for_eval


@dataclass
class ModelConfig:
    config_file: str | None = None
    pretrained_weights: str | None = None


class BaseModelContext(TypedDict):
    autocast_dtype: torch.dtype


def get_autocast_dtype(config) -> torch.dtype:
    return torch.bfloat16 if config.compute_precision.param_dtype == "bf16" else torch.float32


def load_model_and_context(model_config: ModelConfig) -> Tuple[torch.nn.Module, BaseModelContext]:
    cudnn.benchmark = True
    assert model_config.config_file is not None, "model.config_file is required."
    setup_args = DinoV3SetupArgs(
        config_file=model_config.config_file,
        pretrained_weights=model_config.pretrained_weights,
        output_dir=None,
    )
    # Never overwrite training config.yaml during eval (prevents multi-rank file truncation).
    config = setup_config(setup_args, strict_cfg=False, save=False)
    model = build_model_for_eval(config, setup_args.pretrained_weights)
    model.cuda()
    model.eval()
    return model, BaseModelContext(autocast_dtype=get_autocast_dtype(config))
