"""CLI parsing and CSV result writers for DINOv3 Matryoshka evaluation."""

import csv
import logging
import os
from typing import Any

import torch
from omegaconf import OmegaConf

import dinov3_mrl.distributed as distributed

logger = logging.getLogger("dinov3_mrl")

CONFIG_FILE_KEY = "config_file"
EVAL_CONFIG_FNAME = "eval_config.yaml"


def write_results(results_dict: dict[str, float], output_dir: str, results_filename: str) -> None:
    if torch.cuda.is_available() and not distributed.is_main_process():
        return
    os.makedirs(output_dir, exist_ok=True)
    results_path = os.path.join(output_dir, results_filename)
    logger.info("Saving results to %s", results_path)
    with open(results_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        for k, v in results_dict.items():
            writer.writerow([k, f"{v:.4f}"])


def args_dict_to_dataclass(eval_args: dict[str, object], config_dataclass, save_config: bool = True) -> tuple[Any, str]:
    if CONFIG_FILE_KEY in eval_args:
        config_file = eval_args.pop(CONFIG_FILE_KEY)
        eval_args_config = OmegaConf.merge(OmegaConf.load(config_file), OmegaConf.create(eval_args))
    else:
        eval_args_config = OmegaConf.create(eval_args)

    structured_config = OmegaConf.merge(OmegaConf.structured(config_dataclass), eval_args_config)
    logger.info("Evaluation Configuration:\n%s", OmegaConf.to_yaml(structured_config))
    output_dir = structured_config.output_dir

    if save_config and distributed.is_main_process():
        os.makedirs(output_dir, exist_ok=True)
        OmegaConf.save(config=structured_config, f=os.path.join(output_dir, EVAL_CONFIG_FNAME))

    return OmegaConf.to_object(structured_config), output_dir


def cli_parser(argv: list[str]) -> dict[str, Any]:
    cli_eval_args_dict = OmegaConf.to_container(OmegaConf.from_cli(argv))
    if "output_dir" not in cli_eval_args_dict:
        cli_eval_args_dict["output_dir"] = cli_eval_args_dict.pop("--output-dir", ".")
    return cli_eval_args_dict
