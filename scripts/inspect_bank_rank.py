#!/usr/bin/env python3
"""Inspect per-Scale Memory Bank effective rank (RankMe), mean cosine, and top-1 SV share.

Usage (on Fox):
  /fp/homes01/u01/ec-thallesss/.conda/envs/pt2/bin/python scripts/inspect_bank_rank.py \
    runs/vits16_100ep_multicrop_active/checkpoint0099.pth [more_ckpts...]
"""

import argparse
import math
import sys

import torch


def inspect_bank_dict(bank_sd, label):
    qkeys = sorted(
        (k for k in bank_sd.keys() if k.endswith(".queue")),
        key=lambda s: int(s.split(".")[0]),
    )
    if not qkeys:
        return
    print(f"  [{label}]")
    for k in qkeys:
        q = bank_sd[k].float().T  # (K, bottleneck_dim)
        q = q / q.norm(dim=1, keepdim=True).clamp_min(1e-8)
        sub = q[: min(4096, q.shape[0])]
        n = sub.shape[0]
        mean_cos = ((sub @ sub.T).sum() - n) / max(1, n * (n - 1))
        s = torch.linalg.svdvals(sub - sub.mean(0, keepdim=True))
        s2 = s ** 2
        p = s2 / s2.sum().clamp_min(1e-12)
        eff_rank = math.exp(-(p * p.clamp_min(1e-12).log()).sum().item())
        top1_pct = (s2[0] / s2.sum().clamp_min(1e-12)).item() * 100.0
        print(
            f"    {k:8s} shape={str(tuple(q.shape)):14s} "
            f"eff_rank={eff_rank:5.1f}/{q.shape[1]} "
            f"mean_cos={mean_cos:+.4f} top1_sv={top1_pct:5.2f}%"
        )


def main():
    parser = argparse.ArgumentParser("Inspect Memory Bank and Patch Memory Bank effective rank")
    parser.add_argument("checkpoints", nargs="+", help="One or more checkpoint .pth paths")
    args = parser.parse_args()

    for ckpt_path in args.checkpoints:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        print(f"=== {ckpt_path} (epoch={ck.get('epoch')}) ===")
        if "memory_banks" in ck and ck["memory_banks"]:
            inspect_bank_dict(ck["memory_banks"], "memory_banks")
        if "patch_memory_banks" in ck and ck["patch_memory_banks"]:
            inspect_bank_dict(ck["patch_memory_banks"], "patch_memory_banks")


if __name__ == "__main__":
    sys.exit(main())
