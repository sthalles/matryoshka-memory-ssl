"""Multi-Scale Matryoshka k-NN evaluation for DINOv3 checkpoints.

Extracts raw unnormalized `[CLS]` Representations once for train & val, then slices
each Matryoshka Scale prefix (`[:s]`) and L2-normalizes independently before exact
cosine k-NN voting (matching `eval_knn.py` on `main` 1-to-1).
"""

import logging
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Tuple

import torch
import torch.backends.cudnn as cudnn
import torch.nn.functional as F
from omegaconf import MISSING

import dinov3_mrl.distributed as distributed
from dinov3_mrl.data import make_dataset
from dinov3_mrl.data.transforms import (
    CROP_DEFAULT_SIZE,
    RESIZE_DEFAULT_SIZE,
    get_target_transform,
    make_classification_eval_transform,
)
from dinov3_mrl.eval.data import get_num_classes
from dinov3_mrl.eval.helpers import args_dict_to_dataclass, cli_parser, write_results
from dinov3_mrl.eval.setup import ModelConfig, load_model_and_context
from dinov3_mrl.eval.utils import extract_features
from dinov3_mrl.run.init import job_context

logger = logging.getLogger("dinov3_mrl")

RESULTS_FILENAME = "results-knn.csv"


@dataclass
class TrainConfig:
    dataset: str = MISSING
    batch_size: int = 256
    num_workers: int = 8
    ks: Tuple[int, ...] = (10, 20, 100, 200)
    temperature: float = 0.07


@dataclass
class EvalConfig:
    test_dataset: str = MISSING
    batch_size: int | None = None
    num_workers: int = 8
    scales: Tuple[int, ...] = (8, 16, 32, 64, 128, 256, 384)


@dataclass
class TransformConfig:
    resize_size: int = RESIZE_DEFAULT_SIZE
    crop_size: int = CROP_DEFAULT_SIZE


@dataclass
class KnnEvalConfig:
    model: ModelConfig
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    transform: TransformConfig = field(default_factory=TransformConfig)
    output_dir: str = ""


@torch.no_grad()
def knn_classifier_single_scale(
    train_reps: torch.Tensor,
    train_labels: torch.Tensor,
    test_reps: torch.Tensor,
    test_labels: torch.Tensor,
    ks: Tuple[int, ...],
    T: float,
    num_classes: int = 1000,
    chunk_size: int = 256,
) -> Dict[int, Tuple[float, float]]:
    """Exact cosine-weighted k-NN on GPU for a single L2-normalized Scale."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_reps_T = train_reps.to(device=device, dtype=torch.float32).T.contiguous()
    train_lbls = train_labels.to(device=device, dtype=torch.long)
    test_lbls = test_labels.to(device=device, dtype=torch.long)

    max_k = max(ks)
    total = test_reps.shape[0]
    top1_hits = {k: 0.0 for k in ks}
    top5_hits = {k: 0.0 for k in ks}

    for idx in range(0, total, chunk_size):
        q = test_reps[idx : idx + chunk_size].to(device=device, dtype=torch.float32)
        targets = test_lbls[idx : idx + chunk_size]
        bs = q.shape[0]

        sim = torch.mm(q, train_reps_T)
        topk_sims, topk_idx = sim.topk(max_k, largest=True, sorted=True)
        topk_labels = train_lbls[topk_idx]
        weights = torch.exp(topk_sims / T)

        for k in ks:
            votes = torch.zeros(bs, num_classes, device=device, dtype=torch.float32)
            votes.scatter_add_(1, topk_labels[:, :k], weights[:, :k])
            _, preds = votes.topk(min(5, num_classes), dim=1, largest=True, sorted=True)
            correct = preds.eq(targets.unsqueeze(1))
            top1_hits[k] += correct[:, 0].float().sum().item()
            top5_hits[k] += correct[:, : min(5, num_classes)].any(dim=1).float().sum().item()

    return {k: (top1_hits[k] * 100.0 / total, top5_hits[k] * 100.0 / total) for k in ks}


def eval_multiscale_knn(
    *,
    model: torch.nn.Module,
    autocast_dtype: torch.dtype,
    config: KnnEvalConfig,
) -> Dict[str, float]:
    start = time.time()
    cudnn.benchmark = True

    transform = make_classification_eval_transform(
        resize_size=config.transform.resize_size,
        crop_size=config.transform.crop_size,
    )
    train_dataset = make_dataset(
        dataset_str=config.train.dataset,
        transform=transform,
        target_transform=get_target_transform(config.train.dataset),
    )
    test_dataset = make_dataset(
        dataset_str=config.eval.test_dataset,
        transform=transform,
        target_transform=get_target_transform(config.eval.test_dataset),
    )
    if hasattr(train_dataset, "class_to_idx") and hasattr(test_dataset, "class_to_idx"):
        assert train_dataset.class_to_idx == test_dataset.class_to_idx, (
            "Train and val datasets have mismatched class_to_idx mappings!"
        )

    num_classes = get_num_classes(train_dataset)
    eval_bs = config.eval.batch_size or config.train.batch_size

    # Extract RAW UNNORMALIZED [CLS] Representations once (never pre-normalize full dim!)
    with torch.autocast("cuda", dtype=autocast_dtype):
        logger.info("Extracting raw train Representations...")
        train_raw, train_labels = extract_features(
            model, train_dataset, config.train.batch_size, config.train.num_workers, gather_on_cpu=True
        )
        logger.info("Extracting raw val Representations...")
        test_raw, test_labels = extract_features(
            model, test_dataset, eval_bs, config.eval.num_workers, gather_on_cpu=True
        )

    results_dict: Dict[str, float] = {}
    lines: list[str] = [f"Checkpoint: {config.model.pretrained_weights}"]

    if distributed.is_main_process():
        embed_dim = train_raw.shape[-1]
        scales = [int(s) for s in config.eval.scales if int(s) <= embed_dim]
        ks = tuple(int(k) for k in config.train.ks)
        for scale in scales:
            # Slice prefix from raw Representation, then L2-normalize each Scale independently
            tr_s = F.normalize(train_raw[:, :scale].float(), dim=-1, p=2)
            te_s = F.normalize(test_raw[:, :scale].float(), dim=-1, p=2)
            scores = knn_classifier_single_scale(
                train_reps=tr_s,
                train_labels=train_labels,
                test_reps=te_s,
                test_labels=test_labels,
                ks=ks,
                T=config.train.temperature,
                num_classes=num_classes,
            )
            for k in ks:
                top1, top5 = scores[k]
                results_dict[f"scale_{scale}_{k}NN_top1"] = top1
                results_dict[f"scale_{scale}_{k}NN_top5"] = top5
                line = f"Scale {scale:3d} | {k:3d}-NN | Top1: {top1:.2f}% | Top5: {top5:.2f}%"
                logger.info(line)
                lines.append(line)

        lines.append("-" * 60)
        os.makedirs(config.output_dir, exist_ok=True)
        txt_path = os.path.join(config.output_dir, "knn_eval.txt")
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        logger.info("Wrote multi-Scale k-NN table to %s", txt_path)

    if distributed.is_enabled():
        torch.distributed.barrier()
    logger.info("Multi-Scale k-NN finished in %ds", int(time.time() - start))
    return results_dict


def benchmark_launcher(eval_args: dict[str, object]) -> dict[str, Any]:
    dataclass_config, output_dir = args_dict_to_dataclass(eval_args=eval_args, config_dataclass=KnnEvalConfig)
    model, model_context = load_model_and_context(dataclass_config.model)
    results_dict = eval_multiscale_knn(
        model=model, autocast_dtype=model_context["autocast_dtype"], config=dataclass_config
    )
    if results_dict:
        write_results(results_dict, output_dir, RESULTS_FILENAME)
    return results_dict


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    eval_args = cli_parser(argv)
    with job_context(output_dir=eval_args["output_dir"]):
        benchmark_launcher(eval_args=eval_args)
    return 0


if __name__ == "__main__":
    main()
