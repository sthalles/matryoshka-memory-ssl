"""Multi-Scale OOD Robustness (IN-A / IN-R), Layer-Wise Token Norms (Franca Fig. 10),
and Validation Representation Geometry (RankMe / effective rank).

Runs on a single frozen ViT backbone checkpoint:
1. Layer-wise patch token norms across all transformer blocks on ImageNet-1K val
   (tests whether Matryoshka Memory SSL suppresses high-norm outlier tokens without
   register tokens, directly matching Franca Appendix D.1 / Figure 10).
2. Validation [CLS] Representation effective rank (RankMe) and mean pairwise cosine
   at every Matryoshka Scale prefix.
3. Optional zero-cost OOD robustness evaluation when `--linear_checkpoint` (from
   `eval_linear.py`) is provided: evaluates all trained Scale heads + `dino_4blk`
   on ImageNet-A and ImageNet-R (supporting both extracted ImageFolders and `.tar`
   archives) using standard 200-class logit masking mapped onto IN-1K wnids.
"""

import argparse
import io
import json
import math
import os
import sys
import tarfile
from pathlib import Path

from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets
from torchvision import transforms as pth_transforms

from eval_linear import MatryoshkaLinearProbes, extract_probe_features
import models
import utils


IMG_EXTENSIONS = (".jpg", ".jpeg", ".png", ".ppm", ".bmp", ".pgm", ".tif", ".tiff", ".webp")


def build_val_transform():
    return pth_transforms.Compose([
        pth_transforms.Resize(256, interpolation=3),
        pth_transforms.CenterCrop(224),
        pth_transforms.ToTensor(),
        pth_transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])


def load_in1k_wnid_to_idx(in1k_val_dir):
    """Return sorted ImageNet-1K wnid -> class_idx (0..999) mapping matching ImageFolder."""
    wnids = sorted(
        d for d in os.listdir(in1k_val_dir)
        if os.path.isdir(os.path.join(in1k_val_dir, d)) and not d.startswith(".")
    )
    if len(wnids) != 1000:
        raise ValueError(f"Expected 1000 wnid folders in {in1k_val_dir}, found {len(wnids)}")
    return {w: i for i, w in enumerate(wnids)}


class TarWnidDataset(Dataset):
    """Multiprocessing-safe Dataset reading wnid-structured images directly from a .tar archive."""

    def __init__(self, tar_path, wnid_to_in1k_idx, transform=None):
        self.tar_path = tar_path
        self.transform = transform
        self._tar = None

        samples = []
        valid_wnids = set()
        with tarfile.open(tar_path, "r") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                lower = member.name.lower()
                if not lower.endswith(IMG_EXTENSIONS):
                    continue
                parts = Path(member.name).parts
                wnid = None
                for p in reversed(parts[:-1]):
                    if p in wnid_to_in1k_idx:
                        wnid = p
                        break
                if wnid is not None:
                    samples.append((member, wnid_to_in1k_idx[wnid]))
                    valid_wnids.add(wnid)

        if not samples:
            raise ValueError(f"No valid ImageNet wnid images found in tar archive: {tar_path}")

        # Store TarInfo objects for O(1) offset seeks instead of O(N) name lookups
        self.samples = sorted(samples, key=lambda x: x[0].name)
        self.valid_in1k_indices = sorted(wnid_to_in1k_idx[w] for w in valid_wnids)

    def close(self):
        if self._tar is not None:
            self._tar.close()
            self._tar = None

    def __del__(self):
        self.close()

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        if self._tar is None:
            self._tar = tarfile.open(self.tar_path, "r")
        member, label = self.samples[idx]
        with self._tar.extractfile(member) as f:
            raw = f.read()
        with Image.open(io.BytesIO(raw)) as im:
            img = im.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, label


class FolderWnidDataset(Dataset):
    """Dataset reading wnid subdirectories mapped directly to ImageNet-1K class indices."""

    def __init__(self, root_dir, wnid_to_in1k_idx, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        samples = []
        valid_wnids = []
        for entry in sorted(os.listdir(root_dir)):
            full_dir = os.path.join(root_dir, entry)
            if not os.path.isdir(full_dir) or entry not in wnid_to_in1k_idx:
                continue
            in1k_idx = wnid_to_in1k_idx[entry]
            valid_wnids.append(entry)
            for fname in sorted(os.listdir(full_dir)):
                if fname.lower().endswith(IMG_EXTENSIONS):
                    samples.append((os.path.join(full_dir, fname), in1k_idx))

        if not samples:
            raise ValueError(f"No valid ImageNet wnid images found in folder: {root_dir}")

        self.samples = samples
        self.valid_in1k_indices = sorted(wnid_to_in1k_idx[w] for w in valid_wnids)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        with Image.open(path) as im:
            img = im.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, label


def open_ood_dataset(path, wnid_to_in1k_idx, transform):
    """Open an OOD dataset from either an extracted directory or a .tar archive."""
    if os.path.isfile(path) and path.endswith(".tar"):
        return TarWnidDataset(path, wnid_to_in1k_idx, transform=transform)
    if os.path.isdir(path):
        # Check if wnid subdirs exist directly, or inside a single nested subdir, or a .tar file inside.
        direct_wnids = [d for d in os.listdir(path) if d in wnid_to_in1k_idx and os.path.isdir(os.path.join(path, d))]
        if direct_wnids:
            return FolderWnidDataset(path, wnid_to_in1k_idx, transform=transform)
        for entry in sorted(os.listdir(path)):
            sub = os.path.join(path, entry)
            if os.path.isdir(sub):
                nested = [d for d in os.listdir(sub) if d in wnid_to_in1k_idx and os.path.isdir(os.path.join(sub, d))]
                if nested:
                    return FolderWnidDataset(sub, wnid_to_in1k_idx, transform=transform)
        tar_files = [os.path.join(path, f) for f in sorted(os.listdir(path)) if f.endswith(".tar")]
        if tar_files:
            return TarWnidDataset(tar_files[0], wnid_to_in1k_idx, transform=transform)
    raise FileNotFoundError(f"Could not locate wnid folders or .tar archive under: {path}")


# ---------------------------------------------------------------------------
# Layer-Wise Token Norms (Franca Appendix D.1 / Fig. 10) & RankMe Geometry
# ---------------------------------------------------------------------------

def compute_effective_rank(representations):
    """Compute RankMe effective rank and mean off-diagonal cosine for (N, D) Representations."""
    x = representations.float()
    x_norm = torch.nn.functional.normalize(x, dim=-1, p=2)
    n = x_norm.shape[0]
    sub = x_norm[:min(4096, n)]
    m = sub.shape[0]
    mean_cos = float(((sub @ sub.T).sum() - m) / max(1, m * (m - 1)))

    centered = x - x.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(centered)
    s2 = s ** 2
    p = s2 / s2.sum().clamp_min(1e-12)
    eff_rank = float(math.exp(-(p * p.clamp_min(1e-12).log()).sum().item()))
    top1_sv_pct = float((s2[0] / s2.sum().clamp_min(1e-12)).item() * 100.0)
    return {
        "effective_rank": round(eff_rank, 2),
        "dim": int(x.shape[1]),
        "rank_ratio_pct": round(100.0 * eff_rank / float(x.shape[1]), 2),
        "mean_cosine": round(mean_cos, 5),
        "top1_sv_pct": round(top1_sv_pct, 2),
    }


@torch.no_grad()
def analyze_token_norms_and_geometry(model, in1k_val_dir, scales, device, max_images=5000, batch_size=128, num_workers=8):
    """Measure per-layer patch token norms (Franca Fig. 10) and [CLS] RankMe across Scales."""
    transform = build_val_transform()
    ds = datasets.ImageFolder(in1k_val_dir, transform=transform)
    if max_images > 0 and max_images < len(ds):
        step = len(ds) / float(max_images)
        indices = [int(i * step) for i in range(max_images)]
        ds = torch.utils.data.Subset(ds, indices)

    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    num_layers = len(model.blocks)
    layer_max_sum = [0.0] * num_layers
    layer_global_max = [0.0] * num_layers
    layer_median_sum = [0.0] * num_layers
    layer_outlier_frac_sum = [0.0] * num_layers
    total_images = 0
    cls_chunks = []

    for imgs, _ in loader:
        imgs = imgs.to(device, non_blocking=True)
        bsz = imgs.shape[0]
        x = model.prepare_tokens(imgs)
        for li, blk in enumerate(model.blocks):
            x = blk(x)
            patch_norms = x[:, 1:].float().norm(dim=-1)  # (B, N_patches)
            per_img_max = patch_norms.max(dim=-1).values
            per_img_med = patch_norms.median(dim=-1).values
            outlier_frac = (patch_norms > (3.0 * per_img_med.unsqueeze(-1))).float().mean(dim=-1)

            layer_max_sum[li] += float(per_img_max.sum().item())
            layer_global_max[li] = max(layer_global_max[li], float(per_img_max.max().item()))
            layer_median_sum[li] += float(per_img_med.sum().item())
            layer_outlier_frac_sum[li] += float(outlier_frac.sum().item())

        final_cls = model.norm(x)[:, 0].float().cpu()
        cls_chunks.append(final_cls)
        total_images += bsz

    layer_stats = []
    for li in range(num_layers):
        layer_stats.append({
            "layer": li,
            "mean_max_patch_norm": round(layer_max_sum[li] / total_images, 3),
            "global_max_patch_norm": round(layer_global_max[li], 3),
            "mean_median_patch_norm": round(layer_median_sum[li] / total_images, 3),
            "outlier_frac_gt_3x_med_pct": round(100.0 * layer_outlier_frac_sum[li] / total_images, 3),
        })

    all_cls = torch.cat(cls_chunks, dim=0)
    scale_geometry = {}
    for s in scales:
        if s <= all_cls.shape[1]:
            scale_geometry[str(s)] = compute_effective_rank(all_cls[:, :s])

    return {
        "num_images": total_images,
        "layer_token_norms": layer_stats,
        "cls_scale_geometry": scale_geometry,
    }


# ---------------------------------------------------------------------------
# Multi-Scale Linear Head OOD Evaluation (ImageNet-A / ImageNet-R)
# ---------------------------------------------------------------------------

def load_linear_probes(linear_ckpt_path, scales, embed_dim, n_last_blocks, include_multi_block, device):
    """Load trained MatryoshkaLinearProbes from eval_linear.py checkpoint."""
    probes = MatryoshkaLinearProbes(
        scales=scales,
        embed_dim=embed_dim,
        n_last_blocks=n_last_blocks,
        num_labels=1000,
        include_multi_block=include_multi_block,
    ).to(device)
    ck = torch.load(linear_ckpt_path, map_location="cpu", weights_only=False)
    sd = ck.get("state_dict", ck)
    cleaned = {k.replace("module.", "", 1): v for k, v in sd.items()}
    missing, unexpected = probes.load_state_dict(cleaned, strict=False)
    if missing or unexpected:
        print(f"Warning loading linear probes: missing={missing}, unexpected={unexpected}", flush=True)
    probes.eval()
    return probes, ck.get("epoch", None)


def masked_topk_accuracy(logits, targets, valid_indices_tensor, topk=(1, 5)):
    """Compute top-k accuracy after masking 1000-way logits to dataset's valid class subset.

    Standard Hendrycks ImageNet-A / ImageNet-R protocol: restrict prediction to the
    200 valid ImageNet-1K classes in the benchmark.
    """
    # Map full 1000-class targets to positions inside valid_indices_tensor
    sub_logits = logits.index_select(dim=1, index=valid_indices_tensor)  # (B, K_valid)
    # Build inverse mapping on the fly via searchsorted (valid_indices_tensor is sorted)
    sub_targets = torch.searchsorted(valid_indices_tensor, targets)
    maxk = min(max(topk), sub_logits.shape[1])
    _, pred = sub_logits.topk(maxk, dim=1, largest=True, sorted=True)
    correct = pred.eq(sub_targets.view(-1, 1).expand_as(pred))
    res = []
    for k in topk:
        kk = min(k, maxk)
        correct_k = correct[:, :kk].any(dim=1).float().sum().item()
        res.append(correct_k)
    return res


@torch.no_grad()
def evaluate_ood_dataset(model, probes, dataset, n_last_blocks, device, batch_size=128, num_workers=8):
    """Evaluate all Matryoshka linear heads on an OOD dataset with valid-class logit masking."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    valid_idx = torch.tensor(dataset.valid_in1k_indices, dtype=torch.long, device=device)

    correct1 = {name: 0.0 for name in probes.head_dims}
    correct5 = {name: 0.0 for name in probes.head_dims}
    total = 0

    for imgs, targets in loader:
        imgs = imgs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        last_cls, concat_cls = extract_probe_features(model, imgs, n_last_blocks)
        outputs = probes(last_cls, concat_cls)
        for name, logits in outputs.items():
            c1, c5 = masked_topk_accuracy(logits, targets, valid_idx, topk=(1, 5))
            correct1[name] += c1
            correct5[name] += c5
        total += targets.shape[0]

    return {
        "num_images": total,
        "num_classes": len(dataset.valid_in1k_indices),
        "heads": {
            name: {
                "top1": round(100.0 * correct1[name] / max(1, total), 2),
                "top5": round(100.0 * correct5[name] / max(1, total), 2),
            }
            for name in probes.head_dims
        },
    }


def parse_args():
    parser = argparse.ArgumentParser("Multi-Scale OOD Robustness, Token Norms, and Geometry Eval")
    parser.add_argument("--pretrained_weights", required=True, type=str)
    parser.add_argument("--checkpoint_key", default="teacher", type=str)
    parser.add_argument("--arch", default="vit_small", type=str)
    parser.add_argument("--patch_size", default=16, type=int)
    parser.add_argument("--scales", nargs="+", type=int, default=[64, 128, 256, 384])
    parser.add_argument("--in1k_val_dir", default="/fp/projects01/ec35/data/IN2012/val", type=str)
    parser.add_argument("--max_norm_images", default=5000, type=int)
    parser.add_argument("--linear_checkpoint", default="", type=str, help="Optional eval_linear.py linear_checkpoint.pth for OOD eval.")
    parser.add_argument("--n_last_blocks", default=4, type=int)
    parser.add_argument("--include_multi_block", default=True, type=utils.bool_flag)
    parser.add_argument("--imagenet_a_path", default="/fp/projects01/ec35/data/imagenet-a", type=str)
    parser.add_argument("--imagenet_r_path", default="/fp/projects01/ec35/data/imagenet-r", type=str)
    parser.add_argument("--batch_size", default=128, type=int)
    parser.add_argument("--num_workers", default=8, type=int)
    parser.add_argument("--output_dir", default="", type=str)
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.arch not in models.__dict__:
        print(f"Unsupported architecture: {args.arch}")
        sys.exit(1)

    model = models.__dict__[args.arch](patch_size=args.patch_size, num_classes=0)
    utils.load_pretrained_weights(model, args.pretrained_weights, args.checkpoint_key, args.arch, args.patch_size)
    model.to(device)
    model.eval()

    results = {
        "checkpoint": args.pretrained_weights,
        "checkpoint_key": args.checkpoint_key,
        "arch": args.arch,
        "patch_size": args.patch_size,
    }
    summary_lines = [f"Checkpoint: {args.pretrained_weights} (key={args.checkpoint_key})"]

    # 1. Layer-wise token norms (Franca Fig. 10) + validation RankMe
    print("\n=== Layer-Wise Patch Token Norms & Validation [CLS] Geometry ===", flush=True)
    norm_geom = analyze_token_norms_and_geometry(
        model,
        args.in1k_val_dir,
        scales=args.scales,
        device=device,
        max_images=args.max_norm_images,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    results["token_norms_and_geometry"] = norm_geom
    summary_lines.append(f"\nLayer-Wise Patch Token Norms (N={norm_geom['num_images']} IN-1K val images):")
    for row in norm_geom["layer_token_norms"]:
        line = (
            f"  Layer {row['layer']:2d} | mean(max_norm): {row['mean_max_patch_norm']:6.2f} | "
            f"global_max: {row['global_max_patch_norm']:6.2f} | median: {row['mean_median_patch_norm']:5.2f} | "
            f"outliers(>3x med): {row['outlier_frac_gt_3x_med_pct']:5.2f}%"
        )
        print(line, flush=True)
        summary_lines.append(line)

    summary_lines.append("\nValidation [CLS] Representation Geometry (RankMe):")
    for s_str, geom in norm_geom["cls_scale_geometry"].items():
        line = (
            f"  Scale {int(s_str):3d} | eff_rank: {geom['effective_rank']:6.2f}/{geom['dim']:3d} "
            f"({geom['rank_ratio_pct']:5.1f}%) | mean_cos: {geom['mean_cosine']:+.5f} | "
            f"top1_sv: {geom['top1_sv_pct']:5.2f}%"
        )
        print(line, flush=True)
        summary_lines.append(line)

    # 2. Optional Zero-Cost OOD Robustness using trained multi-scale linear heads
    if args.linear_checkpoint and os.path.isfile(args.linear_checkpoint):
        print(f"\n=== Multi-Scale OOD Robustness (linear_ckpt={args.linear_checkpoint}) ===", flush=True)
        wnid_to_idx = load_in1k_wnid_to_idx(args.in1k_val_dir)
        probes, lin_epoch = load_linear_probes(
            args.linear_checkpoint,
            scales=args.scales,
            embed_dim=model.embed_dim,
            n_last_blocks=args.n_last_blocks,
            include_multi_block=args.include_multi_block,
            device=device,
        )
        results["ood_robustness"] = {"linear_checkpoint": args.linear_checkpoint, "linear_epoch": lin_epoch, "datasets": {}}
        summary_lines.append(f"\nMulti-Scale OOD Robustness (linear_ckpt={args.linear_checkpoint}, ep={lin_epoch}):")
        transform = build_val_transform()

        for ds_label, ds_path in [("imagenet_a", args.imagenet_a_path), ("imagenet_r", args.imagenet_r_path)]:
            if not ds_path or not os.path.exists(ds_path):
                print(f"  Skipping {ds_label}: path not found ({ds_path})", flush=True)
                continue
            ds = open_ood_dataset(ds_path, wnid_to_idx, transform=transform)
            metrics = evaluate_ood_dataset(
                model, probes, ds, n_last_blocks=args.n_last_blocks, device=device,
                batch_size=args.batch_size, num_workers=args.num_workers,
            )
            results["ood_robustness"]["datasets"][ds_label] = metrics
            summary_lines.append(f"  Dataset: {ds_label} ({metrics['num_images']} imgs, {metrics['num_classes']} classes)")
            print(f"  Dataset: {ds_label} ({metrics['num_images']} imgs, {metrics['num_classes']} classes)", flush=True)
            for hname, hres in metrics["heads"].items():
                line = f"    {hname:10s} | Top1: {hres['top1']:5.2f}% | Top5: {hres['top5']:5.2f}%"
                print(line, flush=True)
                summary_lines.append(line)

    if args.output_dir:
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        with (out_dir / "ood_and_norms_eval.json").open("w") as f:
            json.dump(results, f, indent=2)
        with (out_dir / "ood_and_norms_eval.txt").open("w") as f:
            f.write("\n".join(summary_lines) + "\n")
        print(f"\nSaved OOD & norm results to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
