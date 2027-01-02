import argparse
import contextlib
import os
import shutil
import sys
import datetime
import time
import math
from koleo import KoLeoLoss
import yaml

from PIL import Image
import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
from torchvision import datasets, transforms
from torchvision import models as torchvision_models
from torch.utils.tensorboard import SummaryWriter
import utils
from head import MatryoshkaProjectionHead
from memory_bank import MemoryBank, resolve_cls_enqueue_sizes
from random_partition import RandomPartition
from criterion import Criterion
from cross_memory import CrossMemoryCriterion
from franca_mrl import MRLDINOHead, MRLDINOLoss
from masking import MaskingGenerator, sample_batch_patch_masks
from patch_memory import (
    PatchMemoryCriterion,
    build_patch_memory_banks,
    resolve_patch_enqueue_sizes,
    resolve_patch_memory_configs,
)
import models


torchvision_archs = sorted(
    name
    for name in torchvision_models.__dict__
    if name.islower()
    and not name.startswith("__")
    and callable(torchvision_models.__dict__[name])
)


def get_args_parser():
    parser = argparse.ArgumentParser("Matryoshka-Memory-SSL", add_help=False)

    # Model parameters
    parser.add_argument(
        "--arch",
        default="vit_small",
        type=str,
        choices=[
            "vit_tiny",
            "vit_small",
            "vit_base",
            "vit_large",
            "deit_tiny",
            "deit_small",
            "swin_tiny",
            "swin_small",
            "swin_base",
            "swin_large",
        ],
        help="""Name of architecture to train. For quick experiments with ViTs,
        we recommend using vit_tiny or vit_small.""",
    )
    parser.add_argument(
        "--patch_size",
        default=16,
        type=int,
        help="""Size in pixels
        of input square patches - default 16 (for 16x16 patches). Using smaller
        values leads to better performance but requires more memory. Applies only
        for ViTs (vit_tiny, vit_small and vit_base). If <16, we recommend disabling
        mixed precision training (--use_fp16 false) to avoid unstabilities.""",
    )
    parser.add_argument(
        "--scales",
        type=int,
        nargs="+",
        default=[64, 128, 256, 384],
        help="""Matryoshka Scales (Representation prefix dimensions) sliced from the
        backbone output. Each Scale gets an independent ProjectionHead and FIFO Memory Bank.""",
    )
    parser.add_argument(
        "--memory_sizes",
        type=int,
        nargs="+",
        default=[4096, 8192, 16384, 32768],
        help="""FIFO Memory Bank sizes (K) per Scale. Pass one value to share across all
        Scales or one value per Scale matching --scales.""",
    )
    parser.add_argument(
        "--partition_sizes",
        type=int,
        nargs="+",
        default=[1024, 2048, 4096, 8192],
        help="""Stochastic Memory Block sizes per Scale. Pass one value to share across all
        Scales or one value per Scale matching --scales.""",
    )
    parser.add_argument(
        "--norm_last_layer",
        default=True,
        type=utils.bool_flag,
        help="""Whether or not to weight normalize the last layer of the projection head.
        Not normalizing leads to better performance but can make the training unstable.
        In our experiments, we typically set this paramater to False with vit_small and True with vit_base.""",
    )
    parser.add_argument(
        "--momentum_teacher",
        default=0.992,
        type=float,
        help="""Base EMA
        parameter for teacher update. The value is increased to 1 during training with cosine schedule.
        We recommend setting a higher value with small batches: for example use 0.9995 with batch size of 256.""",
    )
    parser.add_argument(
        "--use_bn_in_head",
        default=False,
        type=utils.bool_flag,
        help="Whether to use batch normalizations in projection head (Default: False)",
    )

    # Training/Optimization parameters
    parser.add_argument(
        "--use_fp16",
        type=utils.bool_flag,
        default=True,
        help="""Whether or not
        to use half precision for training. Improves training time and memory requirements,
        but can provoke instability and slight decay of performance. We recommend disabling
        mixed precision if the loss is unstable, if reducing the patch size or if training with bigger ViTs.""",
    )
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=0.04,
        help="""Initial value of the
        weight decay. With ViT, a smaller value at the beginning of training works well.""",
    )
    parser.add_argument(
        "--weight_decay_end",
        type=float,
        default=0.4,
        help="""Final value of the
        weight decay. We use a cosine schedule for WD and using a larger decay by
        the end of training improves performance for ViTs.""",
    )
    parser.add_argument(
        "--clip_grad",
        type=float,
        default=3.0,
        help="""Maximal parameter
        gradient norm if using gradient clipping. Clipping with norm .3 ~ 1.0 can
        help optimization for larger ViT architectures. 0 for disabling.""",
    )
    parser.add_argument(
        "--batch_size_per_gpu",
        default=256,
        type=int,
        help="Per-GPU batch-size : number of distinct images loaded on one GPU.",
    )
    parser.add_argument(
        "--gradient_accumulation",
        default=1,
        type=int,
        help="Number of microbatches accumulated before each optimizer & EMA step (effective global batch size = batch_size_per_gpu * world_size * gradient_accumulation).",
    )
    parser.add_argument(
        "--epochs", default=100, type=int, help="Number of epochs of training."
    )
    parser.add_argument(
        "--lr",
        default=5e-4,
        type=float,
        help="""Learning rate at the end of
        linear warmup (highest LR used during training). The learning rate is linearly scaled
        with the batch size, and specified here for a reference batch size of 256.""",
    )
    parser.add_argument(
        "--warmup_epochs",
        default=10,
        type=int,
        help="Number of epochs for the linear learning-rate warm up.",
    )
    parser.add_argument(
        "--min_lr",
        type=float,
        default=1e-6,
        help="""Target LR at the
        end of optimization. We use a cosine LR schedule with linear warmup.""",
    )
    parser.add_argument(
        "--optimizer",
        default="adamw",
        type=str,
        choices=["adamw", "sgd", "lars"],
        help="""Type of optimizer. We recommend using adamw with ViTs.""",
    )
    parser.add_argument(
        "--drop_path_rate",
        type=float,
        default=0.1,
        help="""Drop path rate for student network.""",
    )
    parser.add_argument(
        "--bottleneck_dim",
        default=256,
        type=int,
        help="Dimensionality of the Embedding vector stored in each Memory Bank.",
    )
    parser.add_argument(
        "--student_temp",
        default=0.1,
        type=float,
        help="Temperature for student logits prior to softmax.",
    )
    parser.add_argument(
        "--koleo_loss_weight",
        default=0.0,
        type=float,
        help="Weight for the koleo loss contribution",
    )
    parser.add_argument(
        "--entropy_loss_weight",
        default=0.0,
        type=float,
        help="Weight for the entropy loss contribution",
    )
    parser.add_argument(
        "--cross_memory_mode",
        default="none",
        type=str,
        choices=["none", "consensus", "fine_to_coarse", "bidirectional", "routed"],
        help="""Cross-Memory Loss mode over FIFO-recency Aligned/Routed Memory Blocks
        (none | consensus | fine_to_coarse | bidirectional | routed).""",
    )
    parser.add_argument(
        "--routed_topk",
        default=[1024],
        nargs="+",
        type=int,
        help="""Number of coarse neighbors retrieved per image in --cross_memory_mode routed.
        Pass 1 value to share across routed Scales or len(scales)-1 values for progressive zoom
        (e.g. 1024 512 256).""",
    )
    parser.add_argument(
        "--teacher_diffusion_alpha",
        default=0.0,
        type=float,
        help="Residual weight (0 = off) for 1-step Memory-Graph Teacher Diffusion.",
    )
    parser.add_argument(
        "--teacher_diffusion_ks",
        default=[16, 12, 8, 4],
        nargs="+",
        type=int,
        help="Top-k Memory Bank neighbors per Scale for Teacher Diffusion (1 value or len(scales)).",
    )
    parser.add_argument(
        "--teacher_diffusion_temp",
        default=0.07,
        type=float,
        help="Temperature for softmax neighbor weighting during Teacher Diffusion.",
    )
    parser.add_argument(
        "--teacher_diffusion_warmup_epochs",
        default=15,
        type=int,
        help="Linear warmup epochs (0 -> teacher_diffusion_alpha) for Teacher Diffusion.",
    )
    parser.add_argument(
        "--cross_memory_weight",
        default=0.5,
        type=float,
        help="Final weight for the Cross-Memory Loss contribution.",
    )
    parser.add_argument(
        "--cross_memory_warmup_epochs",
        default=10,
        type=int,
        help="Linear warmup epochs (0 -> cross_memory_weight) for Cross-Memory Loss.",
    )
    parser.add_argument(
        "--cls_memory_lifespan",
        default=0,
        type=int,
        help="Opt-in Lifespan-Matched Enqueue horizon in micro-steps for global [CLS] Memory Banks (0 = full single-view batch; e.g., 64 -> 1024 for 65k, 512 for 32k).",
    )
    parser.add_argument(
        "--cls_enqueue_size",
        default=None,
        type=int,
        help="Optional explicit uniform global [CLS] enqueue count per step (overrides --cls_memory_lifespan; must divide every K and world_size).",
    )

    # Temperature teacher parameters
    parser.add_argument(
        "--warmup_teacher_temp",
        default=0.04,
        type=float,
        help="""Initial value for the teacher temperature: 0.04 works well in most cases.
        Try decreasing it if the training loss does not decrease.""",
    )
    parser.add_argument(
        "--teacher_temp",
        default=0.07,
        type=float,
        help="""Final value (after linear warmup)
        of the teacher temperature. For most experiments, anything above 0.07 is unstable. We recommend
        starting with the default value of 0.04 and increase this slightly if needed.""",
    )
    parser.add_argument(
        "--warmup_teacher_temp_epochs",
        default=30,
        type=int,
        help="Number of warmup epochs for the teacher temperature (Default: 30).",
    )

    parser.add_argument(
        "--ssl_objective",
        default="memory_bank",
        choices=["memory_bank", "franca_mrl"],
        type=str,
        help="Training objective: 'memory_bank' (non-parametric FIFO Memory Banks, default) or 'franca_mrl' (Franca's parametric Sinkhorn-Knopp MRLDINOHead + MRLDINOLoss baseline).",
    )
    parser.add_argument(
        "--franca_n_prototypes",
        default=65536,
        type=int,
        help="Top-Scale prototype count for --ssl_objective franca_mrl (smaller Scales scale proportionally as out_dim * dim / d).",
    )
    # Compact Multi-Scale Patch Memory (MIM) parameters
    parser.add_argument(
        "--patch_memory_weight",
        default=0.0,
        type=float,
        help="Weight for Compact Multi-Scale Patch Memory loss (0.0 disables patch-level MIM).",
    )
    parser.add_argument(
        "--patch_memory_sizes",
        default=[4096, 8192, 16384, 32768],
        nargs="+",
        type=int,
        help="Per-Scale FIFO Patch Memory Bank sizes K_patch (default tapered [4k, 8k, 16k, 32k]).",
    )
    parser.add_argument(
        "--patch_partition_sizes",
        default=[1024, 2048, 4096, 8192],
        nargs="+",
        type=int,
        help="Per-Scale stochastic Patch Memory Block sizes N_b_patch.",
    )
    parser.add_argument(
        "--patch_enqueue_mode",
        default="random",
        choices=["random", "attn_salient"],
        type=str,
        help="How to curate patches per image for the compact Patch Memory Bank: 'random' or teacher '[CLS]' 'attn_salient'.",
    )
    parser.add_argument(
        "--patch_enqueue_per_image",
        default=1,
        type=int,
        help="Number of patches curated per image per step from the teacher global view.",
    )
    parser.add_argument(
        "--patch_memory_lifespan",
        default=64,
        type=int,
        help="Equal FIFO lifespan in micro-steps (equals optimizer steps when gradient_accumulation=1) across all Patch Memory Banks when --patch_enqueue_sizes is omitted (0 = enqueue full curated batch; ignored when --patch_cross_memory_mode routed).",
    )
    parser.add_argument(
        "--patch_enqueue_sizes",
        default=None,
        nargs="+",
        type=int,
        help="Optional explicit per-Scale global patch enqueue counts per step (overrides --patch_memory_lifespan; e.g., 64 128 256 512 for 64-step lifespan on 4k..32k).",
    )
    parser.add_argument(
        "--patch_cross_memory_mode",
        default="none",
        choices=["none", "routed"],
        type=str,
        help="Cross-Scale patch memory interaction: 'none' (within-only) or 'routed' (Coarse-to-Fine Patch Memory Routing).",
    )
    parser.add_argument(
        "--patch_routed_topk",
        default=[256, 128, 64],
        nargs="+",
        type=int,
        help="Per-transition coarse neighbor counts for --patch_cross_memory_mode routed.",
    )
    parser.add_argument(
        "--patch_cross_memory_weight",
        default=0.5,
        type=float,
        help="Relative weight of Coarse-to-Fine Patch Memory Routing inside the patch loss.",
    )
    parser.add_argument(
        "--patch_cross_memory_warmup_epochs",
        default=10,
        type=int,
        help="Linear warmup epochs for patch cross-memory routing weight.",
    )
    parser.add_argument(
        "--patch_mask_prob",
        default=0.5,
        type=float,
        help="Fraction of global crops masked with CyclicMask per batch.",
    )
    parser.add_argument(
        "--patch_mask_ratio",
        default=[0.1, 0.5],
        nargs=2,
        type=float,
        help="Min/max fraction of patches masked per masked global crop.",
    )
    parser.add_argument(
        "--separate_patch_head",
        default=False,
        type=utils.bool_flag,
        help="Use a separate MatryoshkaProjectionHead for patches instead of sharing the [CLS] head.",
    )
    # Multi-crop parameters
    parser.add_argument(
        "--global_crops_scale",
        type=float,
        nargs="+",
        default=(0.14, 1.0),
        help="""Scale range of the cropped image before resizing, relatively to the origin image.
        Used for large global view cropping. When disabling multi-crop (--local_crops_number 0), we
        recommend using a wider range of scale ("--global_crops_scale 0.14 1." for example)""",
    )
    parser.add_argument(
        "--local_crops_number",
        type=int,
        default=0,
        help="""Number of small
        local views to generate. Set this parameter to 0 to disable multi-crop training (2 views).
        When enabling multi-crop (e.g. 10), adjust --global_crops_scale to 0.32 1.0.""",
    )
    parser.add_argument(
        "--local_crops_scale",
        type=float,
        nargs="+",
        default=(0.05, 0.32),
        help="""Scale range of the cropped image before resizing, relatively to the origin image.
        Used for small local view cropping of multi-crop.""",
    )

    # Misc
    parser.add_argument(
        "--data_path",
        default="../../../../../../data/ImageNet2012/train",
        type=str,
        help="Please specify path to the ImageNet training data.",
    )
    parser.add_argument(
        "--output_dir",
        default="",
        type=str,
        help="Optional output directory for TensorBoard logs and checkpoints (defaults to ./runs/<timestamp>).",
    )
    parser.add_argument(
        "--resume_from_dir",
        default=".",
        type=str,
        help="Path to save logs and checkpoints.",
    )
    parser.add_argument(
        "--saveckp_freq", default=50, type=int, help="Save checkpoint every x epochs."
    )
    parser.add_argument(
        "--print_freq", default=50, type=int, help="Save checkpoint every x epochs."
    )
    parser.add_argument("--seed", default=0, type=int, help="Random seed.")
    parser.add_argument(
        "--num_workers",
        default=7,
        type=int,
        help="Number of data loading workers per GPU.",
    )
    parser.add_argument(
        "--dist_url",
        default="env://",
        type=str,
        help="""url used to set up
        distributed training; see https://pytorch.org/docs/stable/distributed.html""",
    )
    parser.add_argument(
        "--use_masked_im_modeling",
        default=False,
        type=utils.bool_flag,
        help="Whether to use masked image modeling (mim) in backbone (Default: True)",
    )
    parser.add_argument(
        "--use_mean_pooling",
        default=False,
        type=utils.bool_flag,
        help="Whether to use mean average pooling instead of returning the CLS token (Default: False)",
    )
    parser.add_argument(
        "--world_size",
        type=int,
        default=0,
        help="Whether to use mean average pooling instead of returning the CLS token (Default: False)",
    )
    parser.add_argument("--local_rank", type=int, help="Please ignore and do not set this argument.")
    return parser


def resolve_scale_configs(
    scales, memory_sizes, partition_sizes, embed_dim, global_batch_size, cls_enqueue_sizes=None
):
    """Validate and broadcast per-Scale Memory Bank and Memory Block configurations."""
    scales = list(scales)
    memory_sizes = list(memory_sizes)
    partition_sizes = list(partition_sizes)

    if len(scales) == 0:
        raise ValueError("--scales must contain at least one Scale dimension.")
    if len(memory_sizes) == 1:
        memory_sizes = memory_sizes * len(scales)
    if len(partition_sizes) == 1:
        partition_sizes = partition_sizes * len(scales)

    if len(memory_sizes) != len(scales):
        raise ValueError(
            f"--memory_sizes length ({len(memory_sizes)}) must be 1 or match --scales ({len(scales)})."
        )
    if len(partition_sizes) != len(scales):
        raise ValueError(
            f"--partition_sizes length ({len(partition_sizes)}) must be 1 or match --scales ({len(scales)})."
        )

    enqs = [global_batch_size] * len(scales) if cls_enqueue_sizes is None else list(cls_enqueue_sizes)
    for scale, mem_size, part_size, enq_size in zip(scales, memory_sizes, partition_sizes, enqs):
        if not (1 <= scale <= embed_dim):
            raise ValueError(
                f"Scale {scale} is out of bounds for backbone embed_dim={embed_dim}."
            )
        if enq_size <= 0 or mem_size % enq_size != 0:
            raise ValueError(
                f"Memory Bank size {mem_size} for Scale {scale} must be divisible by enqueue_size={enq_size}."
            )
        if part_size <= 0 or mem_size % part_size != 0:
            raise ValueError(
                f"Memory Block size {part_size} for Scale {scale} must evenly divide Memory Bank size {mem_size}."
            )

    return scales, memory_sizes, partition_sizes


def validate_train_dataset(dataset, data_path):
    """Fail fast if --data_path points at a dataset root containing val/test split folders."""
    split_names = {"val", "validation", "test"}
    found = sorted(split_names & {c.lower() for c in dataset.classes})
    if found:
        raise ValueError(
            f"--data_path ({data_path}) contains split directories {found} as classes "
            f"({dataset.classes[:10]}). Pass the explicit train/ directory to prevent "
            "val/test data leakage."
        )


def train_matryoshka(args):

    # init distributed pipeline
    utils.init_distributed_mode(args)

    # fix random seeds
    utils.fix_random_seeds(args.seed)
    print("git:\n  {}\n".format(utils.get_sha()), flush=True)
    print(
        "\n".join("%s: %s" % (k, str(v))
                  for k, v in sorted(dict(vars(args)).items())),
        flush=True,
    )
    cudnn.benchmark = True

    # ============ preparing data ... ============
    transform = DataAugmentationMatryoshka(
        args.global_crops_scale,
        args.local_crops_scale,
        args.local_crops_number,
    )
    dataset = datasets.ImageFolder(args.data_path, transform=transform)
    validate_train_dataset(dataset, args.data_path)
    sampler = torch.utils.data.DistributedSampler(dataset)
    data_loader = torch.utils.data.DataLoader(
        dataset,
        sampler=sampler,
        batch_size=args.batch_size_per_gpu,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )
    print(f"Data loaded: there are {len(dataset)} images.", flush=True)

    # ============ building student and teacher networks ... ============
    # we changed the name DeiT-S for ViT-S to avoid confusions
    args.arch = args.arch.replace("deit", "vit")
    # if the network is of hierechical features (i.e. swin_tiny, swin_small, swin_base)
    if args.arch in models.__dict__.keys() and "swin" in args.arch:
        student = models.__dict__[args.arch](
            window_size=args.window_size,
            return_all_tokens=True,
            masked_im_modeling=args.use_masked_im_modeling,
        )
        teacher = models.__dict__[args.arch](
            window_size=args.window_size,
            drop_path_rate=0.0,
            return_all_tokens=True,
        )
        embed_dim = student.num_features
    # if the network is a vision transformer (i.e. vit_tiny, vit_small, vit_base, vit_large)
    elif args.arch in models.__dict__.keys():
        use_patch_memory = args.patch_memory_weight > 0 and args.ssl_objective == "memory_bank"
        use_mim = args.use_masked_im_modeling or use_patch_memory
        student = models.__dict__[args.arch](
            patch_size=args.patch_size,
            drop_path_rate=args.drop_path_rate,
            return_all_tokens=False,
            masked_im_modeling=use_mim,
            use_mean_pooling=args.use_mean_pooling,
        )
        teacher = models.__dict__[args.arch](
            patch_size=args.patch_size,
            drop_path_rate=0.0,
            return_all_tokens=False,
            masked_im_modeling=use_mim,
            use_mean_pooling=args.use_mean_pooling,
        )
        embed_dim = student.embed_dim
    # otherwise, we check if the architecture is in torchvision models
    elif args.arch in torchvision_models.__dict__.keys():
        student = torchvision_models.__dict__[args.arch]()
        teacher = torchvision_models.__dict__[args.arch]()
        embed_dim = student.fc.weight.shape[1]
    else:
        print(f"Unknow architecture: {args.arch}")

    if args.gradient_accumulation < 1:
        raise ValueError(f"--gradient_accumulation must be >= 1, got {args.gradient_accumulation}")
    micro_global_batch_size = args.batch_size_per_gpu * utils.get_world_size()
    global_batch_size = micro_global_batch_size * args.gradient_accumulation
    if args.ssl_objective == "franca_mrl":
        scales = list(args.scales)
        if not scales or any(s <= 0 or s > embed_dim for s in scales) or scales != sorted(set(scales)):
            raise ValueError(f"Invalid --scales {scales} for embed_dim={embed_dim}")
        args.scales = scales
        args.memory_sizes = []
        args.partition_sizes = []
        args.cls_enqueue_sizes = []
        args.cls_enqueue_local_sizes = []
        args.teacher_diffusion_ks = [0] * len(args.scales)
    else:
        args.cls_enqueue_sizes, args.cls_enqueue_local_sizes = resolve_cls_enqueue_sizes(
            args.scales,
            args.memory_sizes,
            micro_global_batch_size=micro_global_batch_size,
            world_size=utils.get_world_size(),
            cls_enqueue_size=args.cls_enqueue_size,
            target_lifespan=args.cls_memory_lifespan,
            cross_mode=args.cross_memory_mode,
        )
        args.scales, args.memory_sizes, args.partition_sizes = resolve_scale_configs(
            args.scales,
            args.memory_sizes,
            args.partition_sizes,
            embed_dim,
            global_batch_size,
            cls_enqueue_sizes=args.cls_enqueue_sizes,
        )
        if args.teacher_diffusion_alpha > 0:
            if len(args.teacher_diffusion_ks) == 1:
                args.teacher_diffusion_ks = args.teacher_diffusion_ks * len(args.scales)
            elif len(args.teacher_diffusion_ks) != len(args.scales):
                raise ValueError(
                    f"--teacher_diffusion_ks length ({len(args.teacher_diffusion_ks)}) "
                    f"must be 1 or match --scales ({len(args.scales)})."
                )
        else:
            args.teacher_diffusion_ks = [0] * len(args.scales)
    cls_lifespans = [k // e for k, e in zip(args.memory_sizes, args.cls_enqueue_sizes)]
    print(
        f"Matryoshka config: scales={args.scales}, memory_sizes={args.memory_sizes}, "
        f"partition_sizes={args.partition_sizes}, cls_enqueue_sizes={args.cls_enqueue_sizes} "
        f"(lifespans={cls_lifespans} steps), micro_global_batch_size={micro_global_batch_size}, "
        f"gradient_accumulation={args.gradient_accumulation}, global_batch_size={global_batch_size}, "
        f"cross_memory_mode={args.cross_memory_mode}, routed_topk={args.routed_topk}, "
        f"teacher_diffusion_alpha={args.teacher_diffusion_alpha}, "
        f"teacher_diffusion_ks={args.teacher_diffusion_ks}",
        flush=True,
    )

    use_patch_memory = args.patch_memory_weight > 0 and args.ssl_objective == "memory_bank"
    if use_patch_memory:
        patch_enq_global = micro_global_batch_size * args.patch_enqueue_per_image
        args.patch_enqueue_sizes, args.patch_enqueue_local_sizes = resolve_patch_enqueue_sizes(
            args.scales,
            args.patch_memory_sizes,
            enqueue_global_batch=patch_enq_global,
            world_size=utils.get_world_size(),
            patch_enqueue_sizes=args.patch_enqueue_sizes,
            target_lifespan=args.patch_memory_lifespan,
            cross_mode=args.patch_cross_memory_mode,
        )
        args.patch_memory_sizes, args.patch_partition_sizes = resolve_patch_memory_configs(
            args.scales,
            args.patch_memory_sizes,
            args.patch_partition_sizes,
            enqueue_global_batch=patch_enq_global,
            patch_enqueue_sizes=args.patch_enqueue_sizes,
        )
        patch_lifespans = [k // e for k, e in zip(args.patch_memory_sizes, args.patch_enqueue_sizes)]
        print(
            f"Patch Memory config: weight={args.patch_memory_weight}, "
            f"patch_memory_sizes={args.patch_memory_sizes}, "
            f"patch_partition_sizes={args.patch_partition_sizes}, "
            f"enqueue_sizes={args.patch_enqueue_sizes} (lifespans={patch_lifespans} steps), "
            f"enqueue_mode={args.patch_enqueue_mode}, enqueue_per_img={args.patch_enqueue_per_image}, "
            f"cross_mode={args.patch_cross_memory_mode}, routed_topk={args.patch_routed_topk}, "
            f"separate_patch_head={args.separate_patch_head}",
            flush=True,
        )

    # multi-crop wrapper handles forward with inputs of different resolutions
    student_patch_head = None
    teacher_patch_head = None
    if args.ssl_objective == "franca_mrl":
        student_head = MRLDINOHead(
            in_dim=embed_dim,
            out_dim=args.franca_n_prototypes,
            use_bn=args.use_bn_in_head,
            bottleneck_dim=args.bottleneck_dim,
            nesting_list=args.scales,
        )
        teacher_head = MRLDINOHead(
            in_dim=embed_dim,
            out_dim=args.franca_n_prototypes,
            use_bn=args.use_bn_in_head,
            bottleneck_dim=args.bottleneck_dim,
            nesting_list=args.scales,
        )
    else:
        student_head = MatryoshkaProjectionHead(
            scales=args.scales,
            use_bn=args.use_bn_in_head,
            bottleneck_dim=args.bottleneck_dim,
        )
        teacher_head = MatryoshkaProjectionHead(
            scales=args.scales,
            use_bn=args.use_bn_in_head,
            bottleneck_dim=args.bottleneck_dim,
        )
        if use_patch_memory and args.separate_patch_head:
            student_patch_head = MatryoshkaProjectionHead(
                scales=args.scales,
                use_bn=args.use_bn_in_head,
                bottleneck_dim=args.bottleneck_dim,
            )
            teacher_patch_head = MatryoshkaProjectionHead(
                scales=args.scales,
                use_bn=args.use_bn_in_head,
                bottleneck_dim=args.bottleneck_dim,
            )

    backbone_params = sum(p.numel() for p in student.parameters()) / 1e6
    head_params = sum(p.numel() for p in student_head.parameters()) / 1e6
    if student_patch_head is not None:
        head_params += sum(p.numel() for p in student_patch_head.parameters()) / 1e6
    print(
        f"Params (M) | objective={args.ssl_objective} | backbone={backbone_params:.2f}M | "
        f"head={head_params:.2f}M | total={backbone_params + head_params:.2f}M",
        flush=True,
    )

    student = utils.MultiCropWrapper(student, student_head, patch_head=student_patch_head)
    teacher = utils.MultiCropWrapper(teacher, teacher_head, patch_head=teacher_patch_head)
    print(f"{student}", flush=True)
    print(f"{teacher}", flush=True)

    # move networks to gpu
    student, teacher = student.cuda(), teacher.cuda()
    # synchronize batch norms (if any)
    if utils.has_batchnorms(student):
        student = nn.SyncBatchNorm.convert_sync_batchnorm(student)
        teacher = nn.SyncBatchNorm.convert_sync_batchnorm(teacher)

        # we need DDP wrapper to have synchro batch norms working...
        teacher = nn.parallel.DistributedDataParallel(
            teacher, device_ids=[args.local_rank])
        teacher_without_ddp = teacher.module
    else:
        # teacher_without_ddp and teacher are the same thing
        teacher_without_ddp = teacher
    student = nn.parallel.DistributedDataParallel(
        student, device_ids=[args.local_rank])
    # teacher and student start with the same weights
    teacher_without_ddp.load_state_dict(student.module.state_dict())
    # there is no backpropagation through the teacher, so no need for gradients
    for p in teacher.parameters():
        p.requires_grad = False
    print(
        f"Student and Teacher are built: they are both {args.arch} network.", flush=True
    )

    # total number of crops = 2 global crops + local_crops_number
    args.ncrops = args.local_crops_number + 2

    # ============ preparing loss ... ============
    if args.ssl_objective == "franca_mrl":
        criterion = MRLDINOLoss(student_temp=args.student_temp, sinkhorn_iterations=3)
        cross_memory_criterion = None
        memory_banks = nn.ModuleList().cuda()
    else:
        criterion = Criterion()
        cross_memory_criterion = CrossMemoryCriterion(
            ncrops=args.ncrops,
            memory_sizes=args.memory_sizes,
            partition_sizes=args.partition_sizes,
            mode=args.cross_memory_mode,
            routed_topk=args.routed_topk,
        )
        memory_banks = nn.ModuleList(
            [
                MemoryBank(args.ncrops, K=mem_size, out_dim=args.bottleneck_dim)
                for mem_size in args.memory_sizes
            ]
        ).cuda()

    patch_memory_criterion = None
    patch_memory_banks = nn.ModuleList().cuda()
    mask_generator = None
    if use_patch_memory:
        patch_memory_criterion = PatchMemoryCriterion(
            memory_sizes=args.patch_memory_sizes,
            partition_sizes=args.patch_partition_sizes,
            cross_mode=args.patch_cross_memory_mode,
            routed_topk=args.patch_routed_topk,
        )
        patch_memory_banks = build_patch_memory_banks(
            args.patch_memory_sizes, out_dim=args.bottleneck_dim
        ).cuda()
        grid_size = 224 // args.patch_size
        mask_generator = MaskingGenerator(
            input_size=(grid_size, grid_size),
            use_block_masking=True,
            use_inverse_block=True,
            roll=True,
        )

    # ============ preparing optimizer ... ============
    params_groups = utils.get_params_groups(student)
    if args.optimizer == "adamw":
        optimizer = torch.optim.AdamW(params_groups)  # to use with ViTs
    elif args.optimizer == "sgd":
        optimizer = torch.optim.SGD(
            params_groups, lr=0, momentum=0.9
        )  # lr is set by scheduler
    elif args.optimizer == "lars":
        # to use with convnet and large batches
        optimizer = utils.LARS(params_groups)

    # init optimizer
    optimizer.zero_grad()

    # for mixed precision training
    fp16_scaler = torch.amp.GradScaler("cuda") if args.use_fp16 else None

    # ============ init schedulers ... ============
    lr_schedule = utils.cosine_scheduler(
        args.lr * global_batch_size / 256.0,  # linear scaling rule on effective global batch size
        args.min_lr,
        args.epochs,
        len(data_loader),
        warmup_epochs=args.warmup_epochs,
    )
    wd_schedule = utils.cosine_scheduler(
        args.weight_decay,
        args.weight_decay_end,
        args.epochs,
        len(data_loader),
    )
    teacher_temp_schedule = utils.cosine_scheduler(
        base_value=args.teacher_temp,
        final_value=args.teacher_temp,
        epochs=args.epochs,
        niter_per_ep=len(data_loader),
        warmup_epochs=args.warmup_teacher_temp_epochs,
        start_warmup_value=args.warmup_teacher_temp,
    )

    ko_weight_schedule = utils.cosine_scheduler(
        base_value=args.koleo_loss_weight,
        final_value=args.koleo_loss_weight,
        epochs=args.epochs,
        niter_per_ep=len(data_loader),
        warmup_epochs=10,
        start_warmup_value=0,
    )
    cross_weight_schedule = utils.cosine_scheduler(
        base_value=args.cross_memory_weight if args.cross_memory_mode != "none" else 0.0,
        final_value=args.cross_memory_weight if args.cross_memory_mode != "none" else 0.0,
        epochs=args.epochs,
        niter_per_ep=len(data_loader),
        warmup_epochs=args.cross_memory_warmup_epochs if args.cross_memory_mode != "none" else 0,
        start_warmup_value=0.0,
    )
    diffusion_alpha_schedule = utils.cosine_scheduler(
        base_value=args.teacher_diffusion_alpha,
        final_value=args.teacher_diffusion_alpha,
        epochs=args.epochs,
        niter_per_ep=len(data_loader),
        warmup_epochs=args.teacher_diffusion_warmup_epochs if args.teacher_diffusion_alpha > 0 else 0,
        start_warmup_value=0.0,
    )
    patch_cross_weight_schedule = utils.cosine_scheduler(
        base_value=args.patch_cross_memory_weight if (use_patch_memory and args.patch_cross_memory_mode != "none") else 0.0,
        final_value=args.patch_cross_memory_weight if (use_patch_memory and args.patch_cross_memory_mode != "none") else 0.0,
        epochs=args.epochs,
        niter_per_ep=len(data_loader),
        warmup_epochs=args.patch_cross_memory_warmup_epochs if (use_patch_memory and args.patch_cross_memory_mode != "none") else 0,
        start_warmup_value=0.0,
    )
    # momentum parameter is increased to 1. during training with a cosine schedule
    momentum_schedule = utils.cosine_scheduler(
        args.momentum_teacher, 1, args.epochs, len(data_loader)
    )
    print(f"Loss, optimizer and schedulers ready.", flush=True)

    # ============ optionally resume training ... ============
    to_restore = {"epoch": 0}
    restore_kwargs = dict(
        run_variables=to_restore,
        student=student,
        teacher=teacher,
        memory_banks=memory_banks,
        optimizer=optimizer,
        fp16_scaler=fp16_scaler,
    )
    if use_patch_memory:
        restore_kwargs["patch_memory_banks"] = patch_memory_banks
    utils.restart_from_checkpoint(
        os.path.join(args.resume_from_dir, "checkpoint.pth"),
        **restore_kwargs,
    )
    start_epoch = to_restore["epoch"]

    summary_writer = None
    if utils.is_main_process():
        summary_writer = SummaryWriter(log_dir=args.output_dir or None)
        shutil.copyfile(
            "main_matryoshka.py",
            os.path.join(summary_writer.log_dir, "main_matryoshka.py"),
        )
        shutil.copyfile(
            "utils.py",
            os.path.join(summary_writer.log_dir, "utils.py"),
        )
        shutil.copyfile(
            "head.py",
            os.path.join(summary_writer.log_dir, "head.py"),
        )
        shutil.copyfile(
            "criterion.py",
            os.path.join(summary_writer.log_dir, "criterion.py"),
        )
        shutil.copyfile(
            "cross_memory.py",
            os.path.join(summary_writer.log_dir, "cross_memory.py"),
        )
        shutil.copyfile(
            "memory_bank.py",
            os.path.join(summary_writer.log_dir, "memory_bank.py"),
        )
        shutil.copyfile(
            "random_partition.py",
            os.path.join(summary_writer.log_dir, "random_partition.py"),
        )
        shutil.copyfile(
            "./models/vision_transformer.py",
            os.path.join(summary_writer.log_dir, "vision_transformer.py"),
        )
        shutil.copyfile(
            "koleo.py",
            os.path.join(summary_writer.log_dir, "koleo.py"),
        )
        shutil.copyfile(
            "franca_mrl.py",
            os.path.join(summary_writer.log_dir, "franca_mrl.py"),
        )
        shutil.copyfile(
            "masking.py",
            os.path.join(summary_writer.log_dir, "masking.py"),
        )
        shutil.copyfile(
            "patch_memory.py",
            os.path.join(summary_writer.log_dir, "patch_memory.py"),
        )
        stats_file = open(
            os.path.join(summary_writer.log_dir, "stats.txt"), "a", buffering=1
        )
        print(" ".join(sys.argv), flush=True)
        print(" ".join(sys.argv), file=stats_file, flush=True)
        with open(os.path.join(summary_writer.log_dir, "metadata.txt"), "a") as f:
            yaml.dump(args, f, allow_unicode=True)
            f.write(str(student))
            f.write(str(teacher))

    random_partitionings = nn.ModuleList(
        [
            RandomPartition(args.ncrops, n_prototypes=mem_size)
            for mem_size in args.memory_sizes
        ]
    ).cuda()

    start_time = time.time()
    print("Starting Matryoshka Memory SSL training !", flush=True)
    for epoch in range(start_epoch, args.epochs):
        data_loader.sampler.set_epoch(epoch)

        # ============ training one epoch ... ============
        train_one_epoch(
            student,
            teacher,
            teacher_without_ddp,
            criterion,
            cross_memory_criterion,
            data_loader,
            optimizer,
            lr_schedule,
            wd_schedule,
            momentum_schedule,
            teacher_temp_schedule,
            ko_weight_schedule,
            cross_weight_schedule,
            diffusion_alpha_schedule,
            patch_cross_weight_schedule,
            epoch,
            fp16_scaler,
            random_partitionings,
            memory_banks,
            patch_memory_criterion,
            patch_memory_banks,
            mask_generator,
            summary_writer,
            args,
        )

        # ============ writing logs ... ============
        save_dict = {
            "student": student.state_dict(),
            "teacher": teacher.state_dict(),
            "optimizer": optimizer.state_dict(),
            "memory_banks": memory_banks.state_dict(),
            "epoch": epoch + 1,
            "args": args,
        }
        if use_patch_memory:
            save_dict["patch_memory_banks"] = patch_memory_banks.state_dict()
        if fp16_scaler is not None:
            save_dict["fp16_scaler"] = fp16_scaler.state_dict()
        if summary_writer is not None:
            utils.save_on_master(
                save_dict, os.path.join(
                    summary_writer.log_dir, "checkpoint.pth")
            )
        if args.saveckp_freq and (epoch + 1) % args.saveckp_freq == 0:
            if summary_writer is not None:
                utils.save_on_master(
                    save_dict,
                    os.path.join(summary_writer.log_dir,
                                 f"checkpoint{epoch:04}.pth"),
                )

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print("Training time {}".format(total_time_str), flush=True)


def accuracy(output, target, topk=(1,)):
    """Computes the accuracy over the k top predictions for the specified values of k"""
    maxk = max(topk)
    with torch.no_grad():
        batch_size = target.size(0)
        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.reshape(1, -1).expand_as(pred))
        return [
            correct[:k].reshape(-1).float().sum(0) * 100.0 / batch_size for k in topk
        ]


def train_one_epoch(
    student,
    teacher,
    teacher_without_ddp,
    criterion_loss,
    cross_memory_criterion,
    data_loader,
    optimizer,
    lr_schedule,
    wd_schedule,
    momentum_schedule,
    teacher_temp_schedule,
    ko_weight_schedule,
    cross_weight_schedule,
    diffusion_alpha_schedule,
    patch_cross_weight_schedule,
    epoch,
    fp16_scaler,
    random_partitionings,
    memory_banks,
    patch_memory_criterion,
    patch_memory_banks,
    mask_generator,
    summary_writer,
    args,
):

    koleo_loss = KoLeoLoss()
    batch_time = AverageMeter("Time", ":6.3f")
    data_time = AverageMeter("Data", ":6.3f")
    learning_rates = AverageMeter("LR", ":.4e")
    losses = AverageMeter("Loss", ":.4e")
    progress = ProgressMeter(
        len(data_loader),
        [batch_time, data_time, learning_rates, losses],
        prefix="Epoch: [{}]".format(epoch),
    )

    grad_accum = args.gradient_accumulation
    usable_iters = (len(data_loader) // grad_accum) * grad_accum
    optimizer.zero_grad()

    end = time.time()
    for i, (images, _) in enumerate(data_loader):
        if i >= usable_iters:
            break
        # measure data loading time
        data_time.update(time.time() - end)
        it = len(data_loader) * epoch + i  # global training iteration
        is_accum_step = ((i + 1) % grad_accum == 0)

        lr = lr_schedule[it]
        m = momentum_schedule[it]
        teacher_temp = teacher_temp_schedule[it]
        cross_weight = cross_weight_schedule[it]
        diffusion_alpha = diffusion_alpha_schedule[it]
        patch_cross_weight = patch_cross_weight_schedule[it]

        learning_rates.update(lr)

        # move images to gpu
        images = [im.cuda(non_blocking=True) for im in images]

        # update learning rate according to schedule
        for j, param_group in enumerate(optimizer.param_groups):
            param_group["lr"] = lr
            if j == 0:  # only the first group is regularized
                param_group["weight_decay"] = wd_schedule[it]

        is_log_step = summary_writer is not None and it % args.print_freq == 0
        scale_log_cache = []
        use_patch_memory = patch_memory_criterion is not None

        patch_masks = None
        flat_patch_mask = None
        if use_patch_memory:
            n_global = images[0].shape[0] * 2
            patch_masks = sample_batch_patch_masks(
                batch_size=n_global,
                mask_generator=mask_generator,
                mask_prob=args.patch_mask_prob,
                mask_ratio_min=args.patch_mask_ratio[0],
                mask_ratio_max=args.patch_mask_ratio[1],
                device=images[0].device,
            )  # (2*B, H, W)
            flat_patch_mask = patch_masks.flatten(1)  # (2*B, N_patches)

        sync_ctx = (
            contextlib.nullcontext()
            if (is_accum_step or not hasattr(student, "no_sync"))
            else student.no_sync()
        )
        with sync_ctx:
            with torch.amp.autocast("cuda", enabled=fp16_scaler is not None, dtype=torch.float16):
                if use_patch_memory:
                    student_embeddings, s_masked_patch_embs, _ = student(
                        images, masks=patch_masks, patch_mask=flat_patch_mask
                    )
                    with torch.no_grad():
                        teacher_embeddings, t_masked_patch_embs, t_enq_patch_embs = teacher(
                            images[:2],
                            patch_mask=flat_patch_mask,
                            enqueue_mode=args.patch_enqueue_mode,
                            patches_per_image=args.patch_enqueue_per_image,
                        )
                else:
                    student_embeddings = student(images)
                    teacher_embeddings = teacher(
                        images[:2]
                    )  # only the 2 global views pass through the teacher
                    s_masked_patch_embs = None
                    t_masked_patch_embs = None
                    t_enq_patch_embs = None

                patch_within_loss = images[0].new_tensor(0.0, dtype=torch.float32)
                patch_routed_loss = images[0].new_tensor(0.0, dtype=torch.float32)
                patch_within_per_scale = [patch_within_loss for _ in args.scales]
                patch_routed_per_scale = [patch_routed_loss for _ in args.scales]

                if args.ssl_objective == "franca_mrl":
                    ce, ce_per_scale = criterion_loss(
                        student_embeddings,
                        teacher_embeddings,
                        teacher_temp=teacher_temp,
                        n_student_crops=args.ncrops,
                        n_teacher_crops=2,
                    )
                    ko = ce.new_tensor(0.0)
                    cross_loss = ce.new_tensor(0.0)
                    cross_per_scale = [ce.new_tensor(0.0) for _ in args.scales]
                    if is_log_step:
                        for scale, ce_s in zip(args.scales, ce_per_scale):
                            scale_log_cache.append((scale, None, None, ce_s.detach()))
                else:
                    ce_per_scale = []
                    ko_per_scale = []
                    student_logits_per_scale = []
                    teacher_logits_per_scale = []
                    ptrs_before = []

                    for s_idx, scale in enumerate(args.scales):
                        s_emb = student_embeddings[s_idx]
                        t_emb = teacher_embeddings[s_idx]

                        # koleo loss must come before random partition
                        if args.koleo_loss_weight > 0:
                            ko_s = 0.0
                            for p in s_emb.chunk(args.ncrops)[:2]:
                                ko_s += koleo_loss(p)
                            ko_s /= 2
                        else:
                            ko_s = s_emb.new_tensor(0.0)
                        ko_per_scale.append(ko_s)

                        # Capture FIFO pointer before enqueue so Aligned Memory Blocks
                        # reference the exact same historical images across Scales.
                        ptrs_before.append(int(memory_banks[s_idx].queue_ptr.item()))

                        s_logits = memory_banks[s_idx](s_emb)
                        t_logits = memory_banks[s_idx].diffuse_and_forward(
                            t_emb,
                            alpha=diffusion_alpha,
                            topk=args.teacher_diffusion_ks[s_idx],
                            temp=args.teacher_diffusion_temp,
                            update=True,
                            enqueue_local_size=args.cls_enqueue_local_sizes[s_idx],
                        )

                        s_logits = s_logits / args.student_temp
                        t_logits = t_logits / teacher_temp

                        student_logits_per_scale.append(s_logits)
                        teacher_logits_per_scale.append(t_logits)

                        # Within-Memory Loss: independent stochastic Memory Blocks per Scale
                        s_blocks, t_blocks = random_partitionings[s_idx](
                            s_logits, t_logits, args.partition_sizes[s_idx]
                        )

                        ce_s = criterion_loss(s_blocks, t_blocks)
                        ce_per_scale.append(ce_s)

                        if is_log_step:
                            scale_log_cache.append(
                                (
                                    scale,
                                    [b.detach() for b in s_blocks],
                                    [b.detach() for b in t_blocks],
                                    ce_s.detach(),
                                )
                            )

                    ce = sum(ce_per_scale) / len(ce_per_scale)
                    ko = sum(ko_per_scale) / len(ko_per_scale)

                    # Cross-Memory Loss over FIFO-recency Aligned Memory Blocks
                    cross_loss, cross_per_scale = cross_memory_criterion(
                        student_logits_per_scale, teacher_logits_per_scale, ptrs_before
                    )

                    # Compact Multi-Scale Patch Memory Loss (Within + optional Coarse-to-Fine Patch Routing)
                    if use_patch_memory:
                        s_patch_logits_list = []
                        t_patch_logits_list = []
                        patch_ptrs_before = []
                        for s_idx in range(len(args.scales)):
                            pbank = patch_memory_banks[s_idx]
                            patch_ptrs_before.append(int(pbank.queue_ptr.item()))
                            s_p_logits = pbank(s_masked_patch_embs[s_idx], update=False) / args.student_temp
                            t_p_logits = pbank(t_masked_patch_embs[s_idx], update=False) / teacher_temp
                            # Enqueue curated teacher patches (per-Scale lifespan-matched when Within-Only)
                            enq_k = t_enq_patch_embs[s_idx].detach()
                            enq_local = args.patch_enqueue_local_sizes[s_idx]
                            if enq_local < enq_k.shape[0]:
                                if args.patch_enqueue_per_image > 1:
                                    enq_k = (
                                        enq_k.view(-1, args.patch_enqueue_per_image, enq_k.shape[-1])
                                        .transpose(0, 1)
                                        .reshape(-1, enq_k.shape[-1])
                                    )
                                enq_k = enq_k[:enq_local]
                            pbank.update_queue(enq_k)
                            s_patch_logits_list.append(s_p_logits)
                            t_patch_logits_list.append(t_p_logits)

                        (
                            patch_within_loss,
                            patch_within_per_scale,
                            patch_routed_loss,
                            patch_routed_per_scale,
                        ) = patch_memory_criterion(
                            s_patch_logits_list, t_patch_logits_list, patch_ptrs_before
                        )

            patch_total = patch_within_loss + patch_cross_weight * patch_routed_loss
            loss = (
                ce
                + cross_weight * cross_loss
                + args.patch_memory_weight * patch_total
                + args.koleo_loss_weight * ko
            )
            scaled_loss = loss / float(grad_accum)

            if fp16_scaler is None:
                scaled_loss.backward()
            else:
                fp16_scaler.scale(scaled_loss).backward()

        # clip gradients, step optimizer & update EMA teacher on accumulation boundary
        if is_accum_step:
            if fp16_scaler is None:
                if args.clip_grad:
                    utils.clip_gradients(student, args.clip_grad)
                optimizer.step()
            else:
                if args.clip_grad:
                    fp16_scaler.unscale_(
                        optimizer
                    )  # unscale the gradients of optimizer's assigned params in-place
                    utils.clip_gradients(student, args.clip_grad)
                fp16_scaler.step(optimizer)
                fp16_scaler.update()
            optimizer.zero_grad()

            # EMA update for the teacher
            with torch.no_grad():
                for param_q, param_k in zip(
                    student.module.parameters(), teacher_without_ddp.parameters()
                ):
                    param_k.data.mul_(m).add_((1 - m) * param_q.detach().data)

        if not math.isfinite(loss.item()):
            print("Loss is {}, stopping training".format(loss.item()), force=True)
            sys.exit(1)

        losses.update(loss.item(), images[0].size(0))

        if is_log_step:
            with torch.no_grad():
                summary_writer.add_scalar("metric/ko/weight", ko_weight_schedule[it], it)
                summary_writer.add_scalar("metric/cross_memory_weight", cross_weight, it)
                summary_writer.add_scalar("metric/teacher_diffusion_alpha", diffusion_alpha, it)
                summary_writer.add_scalar("metric/lr", lr, it)
                summary_writer.add_scalar("metric/momentum", m, it)
                summary_writer.add_scalar("metric/teacher_temp", teacher_temp, it)

                summary_writer.add_scalar("loss/total", loss.item(), it)
                summary_writer.add_scalar("loss/koleo", ko.item(), it)
                summary_writer.add_scalar("loss/ce", ce.item(), it)
                summary_writer.add_scalar("loss/cross_memory", cross_loss.item(), it)
                if use_patch_memory:
                    summary_writer.add_scalar("loss/patch_within", patch_within_loss.item(), it)
                    summary_writer.add_scalar("loss/patch_routed", patch_routed_loss.item(), it)
                    summary_writer.add_scalar("metric/patch_cross_weight", patch_cross_weight, it)

                for s_idx, (scale, s_blocks, t_blocks, ce_s) in enumerate(scale_log_cache):
                    summary_writer.add_scalar(f"loss/ce/scale_{scale}", ce_s.item(), it)
                    summary_writer.add_scalar(
                        f"loss/cross_memory/scale_{scale}",
                        cross_per_scale[s_idx].detach().item(),
                        it,
                    )
                    if use_patch_memory:
                        summary_writer.add_scalar(
                            f"loss/patch_within/scale_{scale}",
                            patch_within_per_scale[s_idx].detach().item(),
                            it,
                        )
                        summary_writer.add_scalar(
                            f"loss/patch_routed/scale_{scale}",
                            patch_routed_per_scale[s_idx].detach().item(),
                            it,
                        )
                    if s_blocks is not None and t_blocks is not None:
                        acc1, acc5 = accuracy(
                            s_blocks[0][0],
                            torch.argmax(t_blocks[1][0], dim=1),
                            topk=(1, 5),
                        )
                        student_probs = torch.softmax(
                            torch.cat(s_blocks, dim=1).flatten(0, 1), dim=-1
                        )
                        teacher_probs = torch.softmax(
                            torch.cat(t_blocks, dim=1).flatten(0, 1), dim=-1
                        )
                        summary_writer.add_scalar(f"acc/top1/scale_{scale}", acc1, it)
                        summary_writer.add_scalar(f"acc/top5/scale_{scale}", acc5, it)
                        summary_writer.add_histogram(
                            f"dist/probs/scale_{scale}",
                            torch.argmax(student_probs, dim=-1),
                            it,
                        )
                        summary_writer.add_histogram(
                            f"dist/targets/scale_{scale}",
                            torch.argmax(teacher_probs, dim=-1),
                            it,
                        )

            progress.display(i)

        # measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()


class AverageMeter(object):
    """Computes and stores the average and current value"""

    def __init__(self, name, fmt=":f"):
        self.name = name
        self.fmt = fmt
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def __str__(self):
        fmtstr = "{name} {val" + self.fmt + "} ({avg" + self.fmt + "})"
        return fmtstr.format(**self.__dict__)


class ProgressMeter(object):
    def __init__(self, num_batches, meters, prefix=""):
        self.batch_fmtstr = self._get_batch_fmtstr(num_batches)
        self.meters = meters
        self.prefix = prefix

    def display(self, batch):
        entries = [self.prefix + self.batch_fmtstr.format(batch)]
        entries += [str(meter) for meter in self.meters]
        print("\t".join(entries), flush=True)

    def _get_batch_fmtstr(self, num_batches):
        num_digits = len(str(num_batches // 1))
        fmt = "{:" + str(num_digits) + "d}"
        return "[" + fmt + "/" + fmt.format(num_batches) + "]"


class DataAugmentationMatryoshka(object):
    def __init__(self, global_crops_scale, local_crops_scale, local_crops_number):
        flip_and_color_jitter = transforms.Compose(
            [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomApply(
                    [
                        transforms.ColorJitter(
                            brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1
                        )
                    ],
                    p=0.8,
                ),
                transforms.RandomGrayscale(p=0.2),
            ]
        )
        normalize = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize((0.485, 0.456, 0.406),
                                     (0.229, 0.224, 0.225)),
            ]
        )

        # first global crop
        self.global_transfo1 = transforms.Compose(
            [
                transforms.RandomResizedCrop(
                    224, scale=global_crops_scale, interpolation=Image.BICUBIC
                ),
                flip_and_color_jitter,
                transforms.RandomApply(
                    [utils.GaussianBlur([0.1, 2.0])], p=1.0),
                normalize,
            ]
        )
        # second global crop
        self.global_transfo2 = transforms.Compose(
            [
                transforms.RandomResizedCrop(
                    224, scale=global_crops_scale, interpolation=Image.BICUBIC
                ),
                flip_and_color_jitter,
                transforms.RandomApply(
                    [utils.GaussianBlur([0.1, 2.0])], p=0.1),
                transforms.RandomApply([utils.Solarize()], p=0.2),
                normalize,
            ]
        )
        # transformation for the local small crops
        self.local_crops_number = local_crops_number
        self.local_transfo = transforms.Compose(
            [
                transforms.RandomResizedCrop(
                    96, scale=local_crops_scale, interpolation=Image.BICUBIC
                ),
                flip_and_color_jitter,
                transforms.RandomApply(
                    [utils.GaussianBlur([0.1, 2.0])], p=0.5),
                normalize,
            ]
        )

    def __call__(self, image):
        crops = []
        crops.append(self.global_transfo1(image))
        crops.append(self.global_transfo2(image))
        for _ in range(self.local_crops_number):
            crops.append(self.local_transfo(image))
        return crops


if __name__ == "__main__":
    parser = argparse.ArgumentParser("Matryoshka-Memory-SSL", parents=[get_args_parser()])
    args = parser.parse_args()
    train_matryoshka(args)
