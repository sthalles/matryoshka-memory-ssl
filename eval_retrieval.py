"""Matryoshka multi-Scale image retrieval evaluation on Revisited Oxford & Paris.

Evaluates two protocols from a single frozen-backbone extraction pass:
1. Single-stage retrieval at each Matryoshka Scale prefix (e.g., 8..384),
   independently L2-normalizing each prefix before cosine similarity ranking.
2. Two-stage coarse-to-fine retrieval: retrieve a top-M shortlist using a
   compressed coarse Scale (e.g., 64-d) and rerank only those M candidates
   with the full fine Scale (e.g., 384-d), mirroring Coarse-to-Fine Routing.
"""

import argparse
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as pth_transforms

import models
import utils


# ---------------------------------------------------------------------------
# Canonical Revisited Oxford / Paris mAP computation (Radenovic et al., 2018)
# ---------------------------------------------------------------------------

def compute_ap(ranks, nres):
    """Compute average precision for a single query (exact revisitop definition)."""
    nimgranks = len(ranks)
    ap = 0.0
    recall_step = 1.0 / (nres + 1e-5)

    for j in range(nimgranks):
        rank = ranks[j]
        if rank == 0:
            precision_0 = 1.0
        else:
            precision_0 = float(j) / rank
        precision_1 = float(j + 1) / (rank + 1)
        ap += (precision_0 + precision_1) * recall_step / 2.0

    return ap


def compute_map(ranks, gnd, kappas=(1, 5, 10)):
    """Compute mean Average Precision (mAP) and mP@k across all queries.

    Args:
        ranks: np.ndarray of shape (num_db, num_queries), column j holds database
            indices sorted from most similar to least similar for query j.
        gnd: list of dicts with keys 'ok' (positive db indices) and 'junk'
            (ignored db indices).
        kappas: tuple of cutoffs for mP@k.
    """
    nq = len(gnd)
    aps = np.zeros(nq, dtype=np.float64)
    prs = np.zeros((nq, len(kappas)), dtype=np.float64)
    nempty = 0

    for i in range(nq):
        qgnd = np.array(gnd[i]["ok"], dtype=np.int64)
        if qgnd.shape[0] == 0:
            aps[i] = float("nan")
            prs[i, :] = float("nan")
            nempty += 1
            continue

        qgndj = np.array(gnd[i].get("junk", []), dtype=np.int64)

        pos = np.arange(ranks.shape[0])[np.isin(ranks[:, i], qgnd)]
        junk = np.arange(ranks.shape[0])[np.isin(ranks[:, i], qgndj)]

        k = 0
        ij = 0
        if len(junk):
            ip = 0
            while ip < len(pos):
                while ij < len(junk) and pos[ip] > junk[ij]:
                    k += 1
                    ij += 1
                pos[ip] = pos[ip] - k
                ip += 1

        ap = compute_ap(pos, len(qgnd))
        aps[i] = ap

        pos = pos + 1
        for j, kappa in enumerate(kappas):
            kq = min(max(pos), kappa) if len(pos) else kappa
            prs[i, j] = (pos <= kq).sum() / float(kq)

    mean_ap = float(np.nanmean(aps))
    mean_prs = np.nanmean(prs, axis=0)
    return mean_ap, mean_prs


def evaluate_rankings(ranks, gnd_raw, kappas=(1, 5, 10)):
    """Evaluate Medium and Hard protocols on Revisited Oxford/Paris ground truth."""
    gnd_medium = []
    gnd_hard = []
    for entry in gnd_raw:
        gnd_medium.append({
            "ok": np.concatenate([entry["easy"], entry["hard"]]),
            "junk": np.array(entry["junk"]),
        })
        gnd_hard.append({
            "ok": np.array(entry["hard"]),
            "junk": np.concatenate([entry["junk"], entry["easy"]]),
        })

    map_m, mp_m = compute_map(ranks, gnd_medium, kappas=kappas)
    map_h, mp_h = compute_map(ranks, gnd_hard, kappas=kappas)
    return {
        "mAP_M": round(map_m * 100.0, 2),
        "mAP_H": round(map_h * 100.0, 2),
        "mP@10_M": round(float(mp_m[kappas.index(10)]) * 100.0, 2) if 10 in kappas else None,
        "mP@10_H": round(float(mp_h[kappas.index(10)]) * 100.0, 2) if 10 in kappas else None,
    }


# ---------------------------------------------------------------------------
# Multi-Scale & Two-Stage Coarse-to-Fine Ranking
# ---------------------------------------------------------------------------

def slice_and_normalize(reps, scale):
    """Slice first `scale` Representation coordinates and L2-normalize row-wise in fp32."""
    sub = reps[:, :scale].float()
    return torch.nn.functional.normalize(sub, dim=-1, p=2)


def rank_single_scale(query_reps, db_reps, scale):
    """Compute full exact cosine-similarity ranking at a single Matryoshka Scale."""
    q = slice_and_normalize(query_reps, scale)
    d = slice_and_normalize(db_reps, scale)
    sim = d @ q.T  # (N_db, N_q)
    return torch.argsort(sim, dim=0, descending=True).cpu().numpy()


def rank_two_stage(query_reps, db_reps, coarse_scale, fine_scale, shortlist_size):
    """Two-stage coarse-to-fine retrieval: shortlist with coarse_scale, rerank top-M with fine_scale.

    Args:
        query_reps: (N_q, D) raw Representations.
        db_reps: (N_db, D) raw Representations.
        coarse_scale: compressed Scale used for initial full-database search.
        fine_scale: higher Scale used only to rerank the top-M shortlist.
        shortlist_size: number of candidates M reranked per query.
    Returns:
        np.ndarray of shape (N_db, N_q) with reranked top-M followed by the
        remaining coarse-ordered candidates.
    """
    n_db, n_q = db_reps.shape[0], query_reps.shape[0]
    m = min(int(shortlist_size), n_db)

    q_coarse = slice_and_normalize(query_reps, coarse_scale)
    d_coarse = slice_and_normalize(db_reps, coarse_scale)
    sim_coarse = d_coarse @ q_coarse.T  # (N_db, N_q)
    ranks = torch.argsort(sim_coarse, dim=0, descending=True)  # (N_db, N_q)

    q_fine = slice_and_normalize(query_reps, fine_scale)
    d_fine = slice_and_normalize(db_reps, fine_scale)

    reranked = ranks.clone()
    for qi in range(n_q):
        top_idx = ranks[:m, qi]
        cand_fine = d_fine[top_idx]  # (M, fine_scale)
        scores_fine = cand_fine @ q_fine[qi]  # (M,)
        local_order = torch.argsort(scores_fine, descending=True)
        reranked[:m, qi] = top_idx[local_order]

    return reranked.cpu().numpy()


# ---------------------------------------------------------------------------
# Dataset & Representation Extraction
# ---------------------------------------------------------------------------

class RevisitOpDataset(Dataset):
    """Loads database or query images for roxford5k / rparis6k."""

    def __init__(self, img_dir, img_names, bbx_list=None, imsize=512, patch_size=16):
        self.img_dir = img_dir
        self.img_names = img_names
        self.bbx_list = bbx_list
        self.imsize = imsize
        self.patch_size = patch_size
        self.to_tensor = pth_transforms.Compose([
            pth_transforms.ToTensor(),
            pth_transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])

    def __len__(self):
        return len(self.img_names)

    def _resize_image(self, img):
        w, h = img.size
        if self.imsize and self.imsize > 0:
            scale = float(self.imsize) / float(max(w, h))
            new_w = max(self.patch_size, int(round(w * scale)))
            new_h = max(self.patch_size, int(round(h * scale)))
        else:
            new_w = max(self.patch_size, w)
            new_h = max(self.patch_size, h)
        # Round to multiples of patch_size so ViT patch grid is exact
        new_w = max(self.patch_size, (new_w // self.patch_size) * self.patch_size)
        new_h = max(self.patch_size, (new_h // self.patch_size) * self.patch_size)
        if (new_w, new_h) != (w, h):
            img = img.resize((new_w, new_h), Image.BICUBIC)
        return img

    def __getitem__(self, idx):
        name = self.img_names[idx]
        path = os.path.join(self.img_dir, name if name.endswith(".jpg") else f"{name}.jpg")
        with Image.open(path) as im:
            img = im.convert("RGB")
        if self.bbx_list is not None and self.bbx_list[idx] is not None:
            x1, y1, x2, y2 = self.bbx_list[idx]
            img = img.crop((x1, y1, x2, y2))
        img = self._resize_image(img)
        return self.to_tensor(img), idx


@torch.no_grad()
def extract_dataset_representations(model, dataset, device, multiscale=False, num_workers=4):
    """Extract raw unnormalized [CLS] Representations (batch_size=1 for native aspect ratios)."""
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=num_workers, pin_memory=True)
    feats = None
    scales = (1.0, 1.0 / (2.0 ** 0.5), 2.0 ** 0.5) if multiscale else (1.0,)

    for step, (img, idx) in enumerate(loader):
        img = img.to(device, non_blocking=True)
        vec = None
        for sc in scales:
            if sc == 1.0:
                inp = img
            else:
                ps = model.patch_embed.patch_size
                h = max(ps, (int(round(img.shape[-2] * sc)) // ps) * ps)
                w = max(ps, (int(round(img.shape[-1] * sc)) // ps) * ps)
                inp = torch.nn.functional.interpolate(img, size=(h, w), mode="bicubic", align_corners=False)
            out = model(inp).float()
            vec = out if vec is None else (vec + out)
        vec = vec / float(len(scales))

        if feats is None:
            feats = torch.zeros(len(dataset), vec.shape[-1], dtype=torch.float32)
        feats[idx.item()] = vec[0].cpu()
        if (step + 1) % 1000 == 0 or (step + 1) == len(dataset):
            print(f"  Extracted {step + 1}/{len(dataset)}", flush=True)
    return feats


def run_dataset_eval(model, dataset_name, data_root, args, device):
    ds_dir = os.path.join(data_root, dataset_name)
    gnd_path = os.path.join(ds_dir, f"gnd_{dataset_name}.pkl")
    img_dir = os.path.join(ds_dir, "jpg")
    if not os.path.isfile(gnd_path):
        raise FileNotFoundError(f"Ground truth pickle not found: {gnd_path}")

    with open(gnd_path, "rb") as f:
        cfg = pickle.load(f)

    imlist = cfg["imlist"]
    qimlist = cfg["qimlist"]
    gnd = cfg["gnd"]
    bbx_list = [entry["bbx"] for entry in gnd] if args.crop_query else None

    print(f"\n=== {dataset_name} ({len(imlist)} db, {len(qimlist)} queries, imsize={args.imsize}, ms={args.multiscale}) ===", flush=True)
    db_ds = RevisitOpDataset(img_dir, imlist, bbx_list=None, imsize=args.imsize, patch_size=args.patch_size)
    q_ds = RevisitOpDataset(img_dir, qimlist, bbx_list=bbx_list, imsize=args.imsize, patch_size=args.patch_size)

    print("Extracting database Representations...", flush=True)
    db_feats = extract_dataset_representations(model, db_ds, device, multiscale=args.multiscale, num_workers=args.num_workers)
    print("Extracting query Representations...", flush=True)
    q_feats = extract_dataset_representations(model, q_ds, device, multiscale=args.multiscale, num_workers=args.num_workers)

    db_feats_dev = db_feats.to(device)
    q_feats_dev = q_feats.to(device)

    results = {"single_stage": {}, "two_stage": {}}
    lines = [f"Dataset: {dataset_name} (imsize={args.imsize}, multiscale={args.multiscale}, crop_query={args.crop_query})"]

    for scale in args.scales:
        if scale > db_feats.shape[-1]:
            continue
        ranks = rank_single_scale(q_feats_dev, db_feats_dev, scale)
        metrics = evaluate_rankings(ranks, gnd)
        results["single_stage"][str(scale)] = metrics
        line = (
            f"  Scale {scale:3d} | Medium mAP: {metrics['mAP_M']:5.2f}% (mP@10: {metrics['mP@10_M']:5.2f}%) | "
            f"Hard mAP: {metrics['mAP_H']:5.2f}% (mP@10: {metrics['mP@10_H']:5.2f}%)"
        )
        print(line, flush=True)
        lines.append(line)

    # Two-stage coarse-to-fine retrieval
    fine_scale = min(args.rerank_fine_scale, db_feats.shape[-1])
    for coarse_scale in args.rerank_coarse_scales:
        if coarse_scale >= fine_scale:
            continue
        for m in args.shortlist_sizes:
            ranks = rank_two_stage(q_feats_dev, db_feats_dev, coarse_scale, fine_scale, m)
            metrics = evaluate_rankings(ranks, gnd)
            key = f"{coarse_scale}_to_{fine_scale}_M{m}"
            results["two_stage"][key] = metrics
            line = (
                f"  2-Stage {coarse_scale:3d}->{fine_scale:3d} (M={m:4d}) | "
                f"Medium mAP: {metrics['mAP_M']:5.2f}% | Hard mAP: {metrics['mAP_H']:5.2f}%"
            )
            print(line, flush=True)
            lines.append(line)

    return results, lines


def parse_args():
    parser = argparse.ArgumentParser("Matryoshka multi-Scale image retrieval on ROxford5k & RParis6k")
    parser.add_argument("--pretrained_weights", required=True, type=str)
    parser.add_argument("--checkpoint_key", default="teacher", type=str)
    parser.add_argument("--arch", default="vit_small", type=str)
    parser.add_argument("--patch_size", default=16, type=int)
    parser.add_argument("--data_path", default="/fp/projects01/ec35/data/revisitop/data/datasets", type=str)
    parser.add_argument("--datasets", nargs="+", default=["roxford5k", "rparis6k"])
    parser.add_argument("--scales", nargs="+", type=int, default=[8, 16, 32, 64, 128, 256, 384])
    parser.add_argument("--rerank_coarse_scales", nargs="+", type=int, default=[32, 64, 128])
    parser.add_argument("--rerank_fine_scale", default=384, type=int)
    parser.add_argument("--shortlist_sizes", nargs="+", type=int, default=[50, 100, 200, 500])
    parser.add_argument("--imsize", default=512, type=int, help="Max image side length (0 for native resolution).")
    parser.add_argument("--multiscale", default=False, type=utils.bool_flag)
    parser.add_argument("--crop_query", default=True, type=utils.bool_flag)
    parser.add_argument("--num_workers", default=4, type=int)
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

    all_results = {
        "checkpoint": args.pretrained_weights,
        "checkpoint_key": args.checkpoint_key,
        "arch": args.arch,
        "patch_size": args.patch_size,
        "imsize": args.imsize,
        "multiscale": args.multiscale,
        "datasets": {},
    }
    summary_lines = [f"Checkpoint: {args.pretrained_weights} (key={args.checkpoint_key})"]

    for ds_name in args.datasets:
        res, lines = run_dataset_eval(model, ds_name, args.data_path, args, device)
        all_results["datasets"][ds_name] = res
        summary_lines.extend(lines)

    if args.output_dir:
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        with (out_dir / "retrieval_eval.json").open("w") as f:
            json.dump(all_results, f, indent=2)
        with (out_dir / "retrieval_eval.txt").open("w") as f:
            f.write("\n".join(summary_lines) + "\n")
        print(f"\nSaved retrieval results to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
