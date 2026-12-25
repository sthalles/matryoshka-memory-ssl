# Copyright (c) Meta Platforms, Inc. and affiliates.
# Adapted for Matryoshka FIFO Memory SSL on DINOv3 + FSDP2.

import argparse
import gc
import logging
import math
import os
from functools import partial
from pathlib import Path

import torch
import torch.distributed
from torch.distributed._tensor import DTensor

import dinov3_mrl.distributed as distributed
from dinov3_mrl.checkpointer import (
    find_latest_checkpoint,
    keep_checkpoint_copy,
    keep_last_n_checkpoints,
    load_checkpoint,
    save_checkpoint,
)
from dinov3_mrl.configs import setup_config, setup_job
from dinov3_mrl.data import (
    MaskingGenerator,
    SamplerType,
    collate_data_and_cast,
    make_data_loader,
    make_dataset,
)
from dinov3_mrl.logging import MetricLogger, setup_logging
from dinov3_mrl.train.cosine_lr_scheduler import CosineScheduler
from dinov3_mrl.train.matryoshka_meta_arch import MatryoshkaMetaArch

assert torch.__version__ >= (2, 1)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.benchmark = False

logger = logging.getLogger("dinov3_mrl")


def get_args_parser(add_help: bool = True):
    parser = argparse.ArgumentParser("DINOv3 Matryoshka Memory SSL training", add_help=add_help)
    parser.add_argument("--config-file", default="", metavar="FILE", help="path to config file")
    parser.add_argument("--no-resume", action="store_true", help="Do not resume from existing checkpoints.")
    parser.add_argument("--output-dir", default="./runs/dinov3_mrl", type=str, help="Path to save logs & checkpoints.")
    parser.add_argument("--seed", default=0, type=int, help="RNG seed")
    parser.add_argument(
        "opts",
        help="Modify config options using OmegaConf key=value overrides.",
        default=None,
        nargs=argparse.REMAINDER,
    )
    return parser


def build_optimizer(cfg, params_groups):
    return torch.optim.AdamW(params_groups, betas=(cfg.optim.adamw_beta1, cfg.optim.adamw_beta2))


def build_schedulers(cfg):
    OFFICIAL_EPOCH_LENGTH = int(cfg.train.OFFICIAL_EPOCH_LENGTH)
    total_iters = int(cfg.optim.epochs) * OFFICIAL_EPOCH_LENGTH
    lr_schedule = CosineScheduler(
        base_value=cfg.optim.lr,
        final_value=cfg.optim.min_lr,
        total_iters=total_iters,
        warmup_iters=int(cfg.optim.warmup_epochs) * OFFICIAL_EPOCH_LENGTH,
        start_warmup_value=0.0,
        trunc_extra=cfg.optim.schedule_trunc_extra,
    )
    wd_schedule = CosineScheduler(
        base_value=cfg.optim.weight_decay,
        final_value=cfg.optim.weight_decay_end,
        total_iters=total_iters,
        trunc_extra=cfg.optim.schedule_trunc_extra,
    )
    momentum_schedule = CosineScheduler(
        base_value=cfg.teacher.momentum_teacher,
        final_value=cfg.teacher.final_momentum_teacher,
        total_iters=total_iters,
        trunc_extra=cfg.optim.schedule_trunc_extra,
    )
    teacher_temp_schedule = CosineScheduler(
        base_value=cfg.teacher.teacher_temp,
        final_value=cfg.teacher.teacher_temp,
        total_iters=int(cfg.teacher.warmup_teacher_temp_epochs) * OFFICIAL_EPOCH_LENGTH,
        warmup_iters=int(cfg.teacher.warmup_teacher_temp_epochs) * OFFICIAL_EPOCH_LENGTH,
        start_warmup_value=cfg.teacher.warmup_teacher_temp,
    )
    return lr_schedule, wd_schedule, momentum_schedule, teacher_temp_schedule


def apply_optim_scheduler(optimizer, lr: float, wd: float) -> None:
    for param_group in optimizer.param_groups:
        param_group["lr"] = lr * param_group["lr_multiplier"]
        param_group["weight_decay"] = wd * param_group["wd_multiplier"]


def save_teacher_eval_checkpoint(cfg, model, tag: str) -> None:
    eval_dir = Path(cfg.train.output_dir) / "eval" / tag
    if distributed.is_subgroup_main_process():
        eval_dir.mkdir(parents=True, exist_ok=True)
    new_state_dict = model.model_ema.state_dict()
    for k, tensor in list(new_state_dict.items()):
        if isinstance(tensor, DTensor):
            new_state_dict[k] = tensor.full_tensor()
    if not distributed.is_subgroup_main_process():
        return
    ckpt_path = eval_dir / "teacher_checkpoint.pth"
    torch.save({"teacher": new_state_dict}, ckpt_path)
    logger.info("Saved consolidated teacher eval checkpoint: %s", ckpt_path)


def build_data_loader_from_cfg(cfg, model, start_iter: int):
    img_size = cfg.crops.global_crops_size
    patch_size = cfg.student.patch_size
    grid = img_size // patch_size
    n_tokens = grid * grid
    mask_generator = MaskingGenerator(
        input_size=(grid, grid),
        use_inverse_block=cfg.masking.use_inverse_block,
        roll=cfg.masking.roll,
    )

    collate_fn = partial(
        collate_data_and_cast,
        mask_ratio_tuple=cfg.masking.mask_ratio_min_max,
        mask_probability=cfg.masking.mask_sample_probability,
        dtype={
            "fp32": torch.float32,
            "fp16": torch.float16,
            "bf16": torch.bfloat16,
        }[cfg.compute_precision.param_dtype],
        n_tokens=n_tokens,
        mask_generator=mask_generator,
    )

    dataset = make_dataset(
        dataset_str=cfg.train.dataset_path,
        transform=model.build_data_augmentation_dino(cfg),
        target_transform=None,
    )
    sampler_type = SamplerType.SHARDED_INFINITE if cfg.train.cache_dataset else SamplerType.INFINITE
    return make_data_loader(
        dataset=dataset,
        batch_size=cfg.train.batch_size_per_gpu,
        num_workers=cfg.train.num_workers,
        shuffle=True,
        seed=cfg.train.seed + start_iter + 1,
        sampler_type=sampler_type,
        sampler_advance=start_iter * cfg.train.batch_size_per_gpu,
        drop_last=True,
        collate_fn=collate_fn,
    )


def do_train(cfg, model, resume: bool = True):
    process_subgroup = distributed.get_process_subgroup()
    ckpt_dir = Path(cfg.train.output_dir, "ckpt").expanduser()
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    model.train()
    optimizer = build_optimizer(cfg, model.get_params_groups())
    lr_schedule, wd_schedule, momentum_schedule, teacher_temp_schedule = build_schedulers(cfg)

    model.init_weights()
    start_iter = 0
    if resume and (last_checkpoint_dir := find_latest_checkpoint(ckpt_dir)):
        logger.info("Resuming from checkpoint %s", last_checkpoint_dir)
        start_iter = (
            load_checkpoint(
                last_checkpoint_dir,
                model=model,
                optimizer=optimizer,
                strict_loading=False,
                process_group=process_subgroup,
            )
            + 1
        )

    OFFICIAL_EPOCH_LENGTH = int(cfg.train.OFFICIAL_EPOCH_LENGTH)
    max_iter = int(cfg.optim.epochs) * OFFICIAL_EPOCH_LENGTH
    global_batch_size = cfg.train.batch_size_per_gpu * distributed.get_world_size()

    data_loader = build_data_loader_from_cfg(cfg=cfg, model=model, start_iter=start_iter)

    logger.info("Starting training from iteration %d / %d (global_bs=%d)", start_iter, max_iter, global_batch_size)
    metrics_file = os.path.join(cfg.train.output_dir, "training_metrics.json")
    metric_logger = MetricLogger(delimiter="  ", output_file=metrics_file)
    gc.collect()

    student = model.student
    iteration = start_iter
    consecutive_nonfinite_count = 0

    for data in metric_logger.log_every(
        data_loader,
        print_freq=50,
        header="Training",
        n_iterations=max_iter,
        start_iteration=start_iter,
    ):
        it = iteration
        if it >= max_iter:
            break
        data["global_batch_size"] = global_batch_size

        if it > 0 and it % OFFICIAL_EPOCH_LENGTH == 0:
            model.log_memory_health(it)

        if (it + 1) % 250 == 0:
            gc.collect()

        lr = lr_schedule[it]
        wd = wd_schedule[it]
        mom = momentum_schedule[it]
        teacher_temp = teacher_temp_schedule[it]
        apply_optim_scheduler(optimizer, lr, wd)

        optimizer.zero_grad(set_to_none=True)
        total_loss, metrics_dict = model.forward_backward(data, teacher_temp=teacher_temp, iteration=it)

        if cfg.optim.clip_grad:
            for k, v in student.items():
                grad_norm = torch.nn.utils.clip_grad_norm_(v.parameters(), max_norm=cfg.optim.clip_grad)
                metrics_dict[f"{k}_grad_norm"] = (
                    grad_norm.full_tensor().item()
                    if isinstance(grad_norm, torch.distributed.tensor.DTensor)
                    else grad_norm.item()
                )

        total_loss_all_ranks = total_loss.new_empty(distributed.get_subgroup_size())
        torch.distributed.all_gather_into_tensor(
            total_loss_all_ranks,
            total_loss.detach().view(1),
            group=process_subgroup,
        )
        total_loss = total_loss_all_ranks.mean()
        metrics_values = torch.stack(
            [torch.as_tensor(v, dtype=torch.float32, device=total_loss.device).detach() for v in metrics_dict.values()]
        )
        torch.distributed.all_reduce(metrics_values, op=torch.distributed.ReduceOp.AVG, group=process_subgroup)
        metrics_dict = dict(zip(metrics_dict.keys(), metrics_values))

        if not torch.isfinite(total_loss_all_ranks).all():
            consecutive_nonfinite_count += 1
            bad_ranks = (~torch.isfinite(total_loss_all_ranks)).nonzero().flatten().tolist()
            logger.warning(
                "Non-finite loss on ranks %s (consecutive=%d); skipping optimizer, EMA, and FIFO enqueue.",
                bad_ranks,
                consecutive_nonfinite_count,
            )
            model.discard_memory_updates()
            optimizer.zero_grad(set_to_none=True)
            if consecutive_nonfinite_count > 2:
                raise RuntimeError("Too many consecutive non-finite losses detected, aborting.")
            iteration = it + 1
            continue

        consecutive_nonfinite_count = 0
        model.commit_memory_updates()
        optimizer.step()
        model.update_ema(mom)

        metric_logger.update(lr=lr, wd=wd, mom=mom, total_loss=total_loss, **metrics_dict)

        is_final_iter = (it + 1) == max_iter
        if (cfg.evaluation.eval_period_iterations > 0 and (it + 1) % cfg.evaluation.eval_period_iterations == 0) or is_final_iter:
            save_teacher_eval_checkpoint(cfg, model, f"training_{it}")
            torch.cuda.synchronize()

        if (it + 1) % cfg.checkpointing.period == 0 or is_final_iter:
            torch.cuda.synchronize()
            save_checkpoint(
                ckpt_dir / str(it),
                iteration=it,
                model=model,
                optimizer=optimizer,
                overwrite=True,
                process_group=process_subgroup,
            )
            if distributed.is_subgroup_main_process():
                keep_last_n_checkpoints(ckpt_dir, cfg.checkpointing.max_to_keep)
                if "keep_every" in cfg.checkpointing and (it + 1) % cfg.checkpointing.keep_every == 0:
                    keep_checkpoint_copy(ckpt_dir / str(it))

        iteration = it + 1

    model.log_memory_health(iteration)
    metric_logger.synchronize_between_processes()
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


def main(argv=None):
    args = get_args_parser().parse_args(argv)
    setup_job(output_dir=args.output_dir, seed=args.seed)
    cfg = setup_config(args, strict_cfg=False, save=True)
    setup_logging(output=os.path.join(os.path.abspath(args.output_dir), "nan_logs"), name="nan_logger")

    if cfg.MODEL.META_ARCHITECTURE != "MatryoshkaMetaArch":
        raise ValueError(f"Unknown MODEL.META_ARCHITECTURE: {cfg.MODEL.META_ARCHITECTURE}")

    with torch.device("meta"):
        model = MatryoshkaMetaArch(cfg)
    model.prepare_for_distributed_training()
    model._apply(
        lambda t: torch.full_like(
            t,
            fill_value=math.nan if t.dtype.is_floating_point else (2 ** (t.dtype.itemsize * 8 - 1) - 1),
            device="cuda",
        ),
        recurse=True,
    )
    do_train(cfg, model, resume=not args.no_resume)


if __name__ == "__main__":
    main()
