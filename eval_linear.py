# Copyright (c) Facebook, Inc. and its affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Matryoshka multi-Scale linear probing adapted from DINO's eval_linear.py.

Trains independent linear heads for each Matryoshka Scale prefix on the last-block
[CLS] Representation PLUS an optional standard DINO 4-block concatenated [CLS] head
in a single frozen-backbone forward pass.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import torch
from torch import nn
import torch.backends.cudnn as cudnn
import torch.distributed as dist
from torchvision import datasets
from torchvision import transforms as pth_transforms

import models
import utils


class MatryoshkaLinearProbes(nn.Module):
    """Independent linear classifiers for every Matryoshka Scale (+ optional 4-block DINO head)."""

    def __init__(self, scales, embed_dim, n_last_blocks=4, num_labels=1000, include_multi_block=True):
        super().__init__()
        self.scales = list(scales)
        self.embed_dim = embed_dim
        self.n_last_blocks = n_last_blocks
        self.num_labels = num_labels
        self.include_multi_block = include_multi_block

        self.head_dims = {}
        heads = {}
        for scale in self.scales:
            if not (1 <= scale <= embed_dim):
                raise ValueError(f"Scale {scale} out of bounds for embed_dim={embed_dim}")
            name = f"scale_{scale}"
            self.head_dims[name] = scale
            heads[name] = self._make_linear(scale, num_labels)

        if include_multi_block and n_last_blocks > 1:
            mb_dim = embed_dim * n_last_blocks
            name = f"dino_{n_last_blocks}blk"
            self.head_dims[name] = mb_dim
            heads[name] = self._make_linear(mb_dim, num_labels)

        self.heads = nn.ModuleDict(heads)

    @staticmethod
    def _make_linear(dim, num_labels):
        layer = nn.Linear(dim, num_labels)
        layer.weight.data.normal_(mean=0.0, std=0.01)
        layer.bias.data.zero_()
        return layer

    def forward(self, last_cls, concat_cls=None):
        outputs = {}
        for scale in self.scales:
            name = f"scale_{scale}"
            outputs[name] = self.heads[name](last_cls[:, :scale])
        if self.include_multi_block and self.n_last_blocks > 1 and concat_cls is not None:
            name = f"dino_{self.n_last_blocks}blk"
            outputs[name] = self.heads[name](concat_cls)
        return outputs

    def param_groups_with_scaled_lr(self, base_lr_ref, ref_dim=1536):
        """Scale each head's LR inversely with input dim so logit step size is dim-invariant."""
        groups = []
        for name, head in self.heads.items():
            dim = self.head_dims[name]
            lr = base_lr_ref * (float(ref_dim) / float(dim))
            groups.append({"params": head.parameters(), "lr": lr, "head_name": name})
        return groups


def extract_probe_features(model, inp, n_last_blocks):
    intermediate = model.get_intermediate_layers(inp, n_last_blocks)
    last_cls = intermediate[-1][:, 0]
    concat_cls = torch.cat([x[:, 0] for x in intermediate], dim=-1)
    return last_cls, concat_cls


def eval_linear(args):
    utils.init_distributed_mode(args)
    print("git:\n  {}\n".format(utils.get_sha()), flush=True)
    print("\n".join("%s: %s" % (k, str(v)) for k, v in sorted(dict(vars(args)).items())), flush=True)
    cudnn.benchmark = True

    if args.arch not in models.__dict__:
        print(f"Unknown architecture: {args.arch}")
        sys.exit(1)

    model = models.__dict__[args.arch](patch_size=args.patch_size, num_classes=0)
    embed_dim = model.embed_dim
    model.cuda()
    model.eval()
    utils.load_pretrained_weights(
        model, args.pretrained_weights, args.checkpoint_key, args.arch, args.patch_size
    )
    for p in model.parameters():
        p.requires_grad = False
    print(f"Frozen backbone {args.arch} (embed_dim={embed_dim}) built.", flush=True)

    probes = MatryoshkaLinearProbes(
        scales=args.scales,
        embed_dim=embed_dim,
        n_last_blocks=args.n_last_blocks,
        num_labels=args.num_labels,
        include_multi_block=args.include_multi_block,
    ).cuda()
    probes_ddp = nn.parallel.DistributedDataParallel(probes, device_ids=[args.local_rank])

    val_transform = pth_transforms.Compose([
        pth_transforms.Resize(256, interpolation=3),
        pth_transforms.CenterCrop(224),
        pth_transforms.ToTensor(),
        pth_transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    train_transform = pth_transforms.Compose([
        pth_transforms.RandomResizedCrop(224),
        pth_transforms.RandomHorizontalFlip(),
        pth_transforms.ToTensor(),
        pth_transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])

    dataset_train = datasets.ImageFolder(os.path.join(args.data_path, "train"), transform=train_transform)
    dataset_val = datasets.ImageFolder(os.path.join(args.data_path, "val"), transform=val_transform)
    if dataset_train.class_to_idx != dataset_val.class_to_idx:
        raise ValueError("Train and val class_to_idx mappings do not match.")

    sampler_train = torch.utils.data.distributed.DistributedSampler(dataset_train)
    train_loader = torch.utils.data.DataLoader(
        dataset_train,
        sampler=sampler_train,
        batch_size=args.batch_size_per_gpu,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    val_loader = torch.utils.data.DataLoader(
        dataset_val,
        batch_size=args.batch_size_per_gpu,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    print(f"Data loaded with {len(dataset_train)} train and {len(dataset_val)} val imgs.", flush=True)

    scaled_base_lr = args.lr * (args.batch_size_per_gpu * utils.get_world_size()) / 256.0
    ref_dim = embed_dim * args.n_last_blocks if args.include_multi_block else embed_dim
    param_groups = probes.param_groups_with_scaled_lr(scaled_base_lr, ref_dim=ref_dim)
    optimizer = torch.optim.SGD(param_groups, momentum=0.9, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=0.0)

    os.makedirs(args.output_dir, exist_ok=True)
    to_restore = {"epoch": 0, "best_acc": {name: 0.0 for name in probes.head_dims}}
    utils.restart_from_checkpoint(
        os.path.join(args.output_dir, "linear_checkpoint.pth"),
        run_variables=to_restore,
        state_dict=probes_ddp,
        optimizer=optimizer,
        scheduler=scheduler,
    )
    start_epoch = to_restore["epoch"]
    best_acc = to_restore["best_acc"]

    for epoch in range(start_epoch, args.epochs):
        train_loader.sampler.set_epoch(epoch)
        train_stats = train_one_epoch(
            model, probes_ddp, optimizer, train_loader, epoch, args.n_last_blocks
        )
        scheduler.step()

        log_stats = {
            **{f"train_{k}": v for k, v in train_stats.items()},
            "epoch": epoch,
        }
        if epoch % args.val_freq == 0 or epoch == args.epochs - 1:
            test_stats = validate_network(val_loader, model, probes_ddp, args.n_last_blocks)
            for name in probes.head_dims:
                acc1 = test_stats[f"{name}_acc1"]
                best_acc[name] = max(best_acc[name], acc1)
            log_stats.update({f"test_{k}": v for k, v in test_stats.items()})
            log_stats["best_acc"] = dict(best_acc)

            if utils.is_main_process():
                summary = " | ".join(
                    f"{n}: {test_stats[f'{n}_acc1']:.2f}% (best {best_acc[n]:.2f}%)"
                    for n in probes.head_dims
                )
                print(f"[Epoch {epoch:03d}] {summary}", flush=True)
                with (Path(args.output_dir) / "linear_log.txt").open("a") as f:
                    f.write(json.dumps(log_stats) + "\n")
                save_dict = {
                    "epoch": epoch + 1,
                    "state_dict": probes_ddp.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "best_acc": best_acc,
                }
                torch.save(save_dict, os.path.join(args.output_dir, "linear_checkpoint.pth"))

    if utils.is_main_process():
        lines = [
            f"Linear Probe Results ({args.pretrained_weights}, key={args.checkpoint_key}, epochs={args.epochs}):"
        ]
        for name in probes.head_dims:
            lines.append(f"  {name:12s} (dim={probes.head_dims[name]:4d}) | Best Top1: {best_acc[name]:.2f}%")
        lines.append("-" * 60)
        text = "\n".join(lines) + "\n"
        print(text, flush=True)
        with (Path(args.output_dir) / "linear_eval.txt").open("a") as f:
            f.write(text)

    dist.barrier(device_ids=[args.local_rank])


def train_one_epoch(model, probes_ddp, optimizer, loader, epoch, n_last_blocks):
    probes_ddp.train()
    metric_logger = utils.MetricLogger(delimiter="  ")
    header = f"Epoch: [{epoch}]"
    ce = nn.CrossEntropyLoss()

    for inp, target in metric_logger.log_every(loader, 200, header):
        inp = inp.cuda(non_blocking=True)
        target = target.cuda(non_blocking=True)

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            last_cls, concat_cls = extract_probe_features(model, inp, n_last_blocks)
        last_cls = last_cls.float()
        concat_cls = concat_cls.float()

        outputs = probes_ddp(last_cls, concat_cls)
        losses = {name: ce(logits, target) for name, logits in outputs.items()}
        total_loss = sum(losses.values())

        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

        torch.cuda.synchronize()
        metric_logger.update(loss=total_loss.item())
        for name, lval in losses.items():
            metric_logger.update(**{f"{name}_loss": lval.item()})

    metric_logger.synchronize_between_processes()
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


@torch.no_grad()
def validate_network(val_loader, model, probes_ddp, n_last_blocks):
    probes_ddp.eval()
    metric_logger = utils.MetricLogger(delimiter="  ")
    header = "Test:"
    ce = nn.CrossEntropyLoss()

    for inp, target in metric_logger.log_every(val_loader, 100, header):
        inp = inp.cuda(non_blocking=True)
        target = target.cuda(non_blocking=True)

        with torch.amp.autocast("cuda", dtype=torch.float16):
            last_cls, concat_cls = extract_probe_features(model, inp, n_last_blocks)
        last_cls = last_cls.float()
        concat_cls = concat_cls.float()

        outputs = probes_ddp(last_cls, concat_cls)
        batch_size = inp.shape[0]
        for name, logits in outputs.items():
            loss = ce(logits, target)
            acc1, acc5 = utils.accuracy(logits, target, topk=(1, 5))
            metric_logger.meters[f"{name}_loss"].update(loss.item(), n=batch_size)
            metric_logger.meters[f"{name}_acc1"].update(acc1.item(), n=batch_size)
            metric_logger.meters[f"{name}_acc5"].update(acc5.item(), n=batch_size)

    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser("Matryoshka multi-Scale linear evaluation on ImageNet")
    parser.add_argument("--arch", default="vit_small", type=str)
    parser.add_argument("--patch_size", default=16, type=int)
    parser.add_argument("--scales", default=[64, 128, 256, 384], nargs="+", type=int)
    parser.add_argument("--n_last_blocks", default=4, type=int)
    parser.add_argument("--include_multi_block", default=True, type=utils.bool_flag)
    parser.add_argument("--pretrained_weights", default="", type=str)
    parser.add_argument("--checkpoint_key", default="teacher", type=str)
    parser.add_argument("--epochs", default=100, type=int)
    parser.add_argument("--lr", default=0.001, type=float)
    parser.add_argument("--batch_size_per_gpu", default=256, type=int)
    parser.add_argument("--num_workers", default=10, type=int)
    parser.add_argument("--val_freq", default=1, type=int)
    parser.add_argument("--data_path", default="/path/to/imagenet", type=str)
    parser.add_argument("--output_dir", default=".", type=str)
    parser.add_argument("--num_labels", default=1000, type=int)
    parser.add_argument("--dist_url", default="env://", type=str)
    parser.add_argument("--local_rank", default=0, type=int)
    args = parser.parse_args()
    eval_linear(args)
