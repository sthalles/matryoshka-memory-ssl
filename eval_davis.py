# Adapted directly from DINO / iBOT eval_video_segmentation.py (Apache License 2.0)
# for offline, Matryoshka multi-Scale unsupervised Video Object Segmentation on DAVIS 2017.
#
# Extracts each video's patch Representations ONCE from the frozen backbone, then
# propagates first-frame masks independently at each requested Scale prefix [:s]
# and reports exact Jaccard J_m (plus full (J+F)_m when davis2017-evaluation is available).

import argparse
import glob
import json
import os
import queue
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

import models
import utils


def restrict_neighborhood(h, w, size_mask_neighborhood, device):
    """Restrict source patch attention to a local spatial window around each query patch."""
    ys = torch.arange(h, device=device)
    xs = torch.arange(w, device=device)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    coords_y = grid_y.reshape(-1)
    coords_x = grid_x.reshape(-1)
    dy = (coords_y.unsqueeze(1) - coords_y.unsqueeze(0)).abs()
    dx = (coords_x.unsqueeze(1) - coords_x.unsqueeze(0)).abs()
    mask = ((dy <= size_mask_neighborhood) & (dx <= size_mask_neighborhood)).float()
    return mask.unsqueeze(0)  # (1, H*W, H*W)


def norm_mask(mask):
    c = mask.shape[0]
    for cnt in range(c):
        mask_cnt = mask[cnt]
        if mask_cnt.max() > 0:
            mask_cnt = mask_cnt - mask_cnt.min()
            mask_cnt = mask_cnt / mask_cnt.max()
            mask[cnt] = mask_cnt
    return mask


def to_one_hot(y_tensor, n_dims=None):
    if n_dims is None:
        n_dims = int(y_tensor.max().item() + 1)
    _, h, w = y_tensor.size()
    y_flat = y_tensor.long().view(-1, 1)
    y_one_hot = torch.zeros(y_flat.size(0), n_dims).scatter_(1, y_flat, 1.0)
    y_one_hot = y_one_hot.view(h, w, n_dims)
    return y_one_hot.permute(2, 0, 1).unsqueeze(0)


def color_normalize(x, mean=(0.485, 0.456, 0.406), std=(0.228, 0.224, 0.225)):
    for t, m, s in zip(x, mean, std):
        t.sub_(m)
        t.div_(s)
    return x


def _target_hw(ori_h, ori_w, scale_size=480, patch_size=16):
    if ori_h > ori_w:
        tw = scale_size
        th = int(((tw * ori_h) / ori_w // 64) * 64)
    else:
        th = scale_size
        tw = int(((th * ori_w) / ori_h // 64) * 64)
    th = max(patch_size, (th // patch_size) * patch_size)
    tw = max(patch_size, (tw // patch_size) * patch_size)
    return th, tw


def read_frame(frame_path, scale_size=480, patch_size=16):
    with Image.open(frame_path) as im:
        img = im.convert("RGB")
        ori_w, ori_h = img.size
        th, tw = _target_hw(ori_h, ori_w, scale_size=scale_size, patch_size=patch_size)
        img = img.resize((tw, th), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr.transpose(2, 0, 1).copy()).float()
    return color_normalize(tensor), ori_h, ori_w


def read_seg(seg_path, patch_size=16, scale_size=480):
    with Image.open(seg_path) as seg:
        ori_w, ori_h = seg.size
        palette = seg.getpalette()
        th, tw = _target_hw(ori_h, ori_w, scale_size=scale_size, patch_size=patch_size)
        small_seg = np.asarray(seg.resize((tw // patch_size, th // patch_size), Image.NEAREST))
        seg_ori = np.asarray(seg)
    small_tensor = torch.from_numpy(small_seg.copy()).contiguous().float().unsqueeze(0)
    return to_one_hot(small_tensor), seg_ori, palette


def imwrite_indexed(filename, array, palette):
    im = Image.fromarray(array.astype(np.uint8), mode="P")
    if palette is not None:
        im.putpalette(palette)
    im.save(filename, format="PNG")


@torch.no_grad()
def extract_video_patch_representations(model, frame_list, patch_size, scale_size, device):
    """Extract raw unnormalized last-block patch Representations for every frame in a video."""
    reps = []
    hw = None
    ori_hw = None
    for frame_path in frame_list:
        frame, ori_h, ori_w = read_frame(frame_path, scale_size=scale_size, patch_size=patch_size)
        if ori_hw is None:
            ori_hw = (ori_h, ori_w)
        out = model.get_intermediate_layers(frame.unsqueeze(0).to(device), n=1)[0]
        patch_tokens = out[0, 1:, :].float()  # (H*W, D)
        h = frame.shape[1] // patch_size
        w = frame.shape[2] // patch_size
        hw = (h, w)
        reps.append(patch_tokens)
    return reps, hw, ori_hw


def label_propagation_from_reps(
    rep_tar,
    list_source_reps,
    list_segs,
    h,
    w,
    topk=5,
    temperature=0.1,
    mask_neighborhood=None,
):
    """Propagate segmentation masks using pre-extracted L2-normalized patch Representations."""
    ncontext = len(list_source_reps)
    source_stack = torch.stack(list_source_reps, dim=0)  # (ncontext, D, H*W)
    tar_rep = rep_tar.unsqueeze(0).expand(ncontext, -1, -1)  # (ncontext, H*W, D)

    aff = torch.exp(torch.bmm(tar_rep, source_stack) / temperature)  # (ncontext, H*W, H*W)
    if mask_neighborhood is not None:
        aff = aff * mask_neighborhood

    aff = aff.transpose(2, 1).reshape(-1, h * w)  # (ncontext*H*W, H*W)
    k_eff = min(topk, aff.shape[0])
    tk_val, _ = torch.topk(aff, dim=0, k=k_eff)
    tk_val_min, _ = torch.min(tk_val, dim=0, keepdim=True)
    aff = torch.where(aff < tk_val_min, torch.zeros_like(aff), aff)
    aff = aff / aff.sum(dim=0, keepdim=True).clamp_min(1e-8)

    segs = torch.cat(list_segs, dim=0)  # (ncontext, C, h, w)
    _, num_classes, _, _ = segs.shape
    segs_flat = segs.reshape(ncontext, num_classes, -1).transpose(2, 1).reshape(-1, num_classes).T
    seg_tar = torch.mm(segs_flat, aff).reshape(1, num_classes, h, w)
    return seg_tar


def compute_video_mean_jaccard(pred_masks, gt_masks, num_objects):
    """Compute DAVIS-style per-object mean Region Jaccard J (excluding first/last boundary frames)."""
    if len(pred_masks) <= 2 or num_objects <= 0:
        return []
    obj_scores = []
    for obj_id in range(1, num_objects + 1):
        frame_j = []
        for pred, gt in zip(pred_masks[1:-1], gt_masks[1:-1]):
            p_bin = pred == obj_id
            g_bin = gt == obj_id
            inter = np.logical_and(p_bin, g_bin).sum()
            union = np.logical_or(p_bin, g_bin).sum()
            frame_j.append(1.0 if union == 0 else float(inter) / float(union))
        obj_scores.append(float(np.mean(frame_j)))
    return obj_scores


@torch.no_grad()
def run_davis_eval(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.arch not in models.__dict__:
        print(f"Unsupported architecture: {args.arch}")
        sys.exit(1)

    model = models.__dict__[args.arch](patch_size=args.patch_size, num_classes=0)
    utils.load_pretrained_weights(model, args.pretrained_weights, args.checkpoint_key, args.arch, args.patch_size)
    model.to(device)
    model.eval()

    val_txt = os.path.join(args.data_path, "ImageSets", "2017", "val.txt")
    with open(val_txt, "r") as f:
        video_names = [line.strip() for line in f if line.strip()]

    scales = [s for s in args.scales if s <= model.embed_dim]
    scale_jaccard_scores = {s: [] for s in scales}
    mask_nb_cache = {}

    for v_idx, video_name in enumerate(video_names):
        video_dir = os.path.join(args.data_path, "JPEGImages", "480p", video_name)
        frame_list = sorted(glob.glob(os.path.join(video_dir, "*.jpg")))
        gt_paths = [p.replace("JPEGImages", "Annotations").replace(".jpg", ".png") for p in frame_list]
        first_seg, seg_ori, palette = read_seg(gt_paths[0], patch_size=args.patch_size, scale_size=args.scale_size)
        gt_masks = [np.asarray(Image.open(p)) for p in gt_paths]
        num_objects = int(seg_ori.max())

        raw_reps, (h, w), (ori_h, ori_w) = extract_video_patch_representations(
            model, frame_list, patch_size=args.patch_size, scale_size=args.scale_size, device=device
        )

        if args.size_mask_neighborhood > 0:
            if (h, w) not in mask_nb_cache:
                mask_nb_cache[(h, w)] = restrict_neighborhood(h, w, args.size_mask_neighborhood, device)
            mask_nb = mask_nb_cache[(h, w)]
        else:
            mask_nb = None

        first_seg_dev = first_seg.to(device)
        for scale in scales:
            que = queue.Queue(args.n_last_frames)
            rep0 = F.normalize(raw_reps[0][:, :scale], dim=1, p=2).T  # (scale, H*W)
            pred_masks = [seg_ori]

            save_dir = None
            if args.output_dir and args.save_masks:
                save_dir = os.path.join(args.output_dir, f"davis_scale_{scale}", video_name)
                os.makedirs(save_dir, exist_ok=True)
                imwrite_indexed(os.path.join(save_dir, "00000.png"), seg_ori, palette)

            for cnt in range(1, len(frame_list)):
                rep_tar = F.normalize(raw_reps[cnt][:, :scale], dim=1, p=2)  # (H*W, scale)
                used_reps = [rep0] + [pair[0] for pair in list(que.queue)]
                used_segs = [first_seg_dev] + [pair[1] for pair in list(que.queue)]

                frame_tar_avg = label_propagation_from_reps(
                    rep_tar,
                    used_reps,
                    used_segs,
                    h=h,
                    w=w,
                    topk=args.topk,
                    temperature=args.temperature,
                    mask_neighborhood=mask_nb,
                )

                if que.qsize() == args.n_last_frames:
                    que.get()
                que.put((rep_tar.T, frame_tar_avg.clone()))

                up = F.interpolate(
                    frame_tar_avg,
                    scale_factor=args.patch_size,
                    mode="bilinear",
                    align_corners=False,
                    recompute_scale_factor=False,
                )[0]
                up = norm_mask(up)
                pred_small = torch.argmax(up, dim=0).cpu().numpy().astype(np.uint8)
                pred_full = np.asarray(Image.fromarray(pred_small).resize((ori_w, ori_h), Image.NEAREST))
                pred_masks.append(pred_full)

                if save_dir is not None:
                    frame_nm = os.path.basename(frame_list[cnt]).replace(".jpg", ".png")
                    imwrite_indexed(os.path.join(save_dir, frame_nm), pred_full, palette)

            scale_jaccard_scores[scale].extend(compute_video_mean_jaccard(pred_masks, gt_masks, num_objects))

        if (v_idx + 1) % 10 == 0 or (v_idx + 1) == len(video_names):
            print(f"  Processed {v_idx + 1}/{len(video_names)} DAVIS 2017 val videos", flush=True)

    results = {
        "checkpoint": args.pretrained_weights,
        "checkpoint_key": args.checkpoint_key,
        "arch": args.arch,
        "scales": {},
    }
    summary_lines = [f"DAVIS 2017 Val VOS | Checkpoint: {args.pretrained_weights} (key={args.checkpoint_key})"]

    for scale in scales:
        jm = float(np.mean(scale_jaccard_scores[scale])) * 100.0 if scale_jaccard_scores[scale] else 0.0
        entry = {"J_m": round(jm, 2)}

        # Optionally invoke official davis2017-evaluation for exact (J+F)_m if masks saved & repo exists
        eval_script = os.path.join(args.davis_eval_root, "evaluation_method.py") if args.davis_eval_root else ""
        if args.output_dir and args.save_masks and eval_script and os.path.isfile(eval_script):
            res_dir = os.path.join(args.output_dir, f"davis_scale_{scale}")
            try:
                out = subprocess.run(
                    [
                        sys.executable,
                        eval_script,
                        "--task",
                        "semi-supervised",
                        "--results_path",
                        res_dir,
                        "--davis_path",
                        args.data_path,
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                csv_path = os.path.join(res_dir, "global_results-val.csv")
                if os.path.isfile(csv_path):
                    with open(csv_path, "r") as cf:
                        header = cf.readline().strip().split(",")
                        vals = [float(x) for x in cf.readline().strip().split(",")]
                    parsed = dict(zip(header, vals))
                    entry["official_J&F_m"] = round(parsed.get("J&F-Mean", 0.0) * 100.0, 2)
                    entry["official_J_m"] = round(parsed.get("J-Mean", 0.0) * 100.0, 2)
                    entry["official_F_m"] = round(parsed.get("F-Mean", 0.0) * 100.0, 2)
            except Exception as exc:
                entry["official_eval_note"] = f"skipped ({exc})"

        results["scales"][str(scale)] = entry
        if "official_J&F_m" in entry:
            line = (
                f"  Scale {scale:3d} | (J+F)_m: {entry['official_J&F_m']:5.2f}% | "
                f"J_m: {entry['official_J_m']:5.2f}% | F_m: {entry['official_F_m']:5.2f}%"
            )
        else:
            line = f"  Scale {scale:3d} | J_m: {entry['J_m']:5.2f}%"
        print(line, flush=True)
        summary_lines.append(line)

    if args.output_dir:
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        with (out_dir / "davis_eval.json").open("w") as f:
            json.dump(results, f, indent=2)
        with (out_dir / "davis_eval.txt").open("w") as f:
            f.write("\n".join(summary_lines) + "\n")
        print(f"Saved DAVIS 2017 VOS results to {out_dir}", flush=True)


def parse_args():
    parser = argparse.ArgumentParser("Matryoshka multi-Scale DAVIS 2017 VOS evaluation")
    parser.add_argument("--pretrained_weights", required=True, type=str)
    parser.add_argument("--checkpoint_key", default="teacher", type=str)
    parser.add_argument("--arch", default="vit_small", type=str)
    parser.add_argument("--patch_size", default=16, type=int)
    parser.add_argument("--scales", nargs="+", type=int, default=[64, 128, 256, 384])
    parser.add_argument("--data_path", default="/fp/projects01/ec35/data/davis2017/DAVIS", type=str)
    parser.add_argument(
        "--davis_eval_root",
        default="/fp/projects01/ec35/homes/ec-thallesss/representation_learning/src/methods/ibot/davis2017-evaluation",
        type=str,
    )
    parser.add_argument("--output_dir", default="", type=str)
    parser.add_argument("--save_masks", default=True, type=utils.bool_flag)
    parser.add_argument("--scale_size", default=480, type=int)
    parser.add_argument("--n_last_frames", default=7, type=int)
    parser.add_argument("--size_mask_neighborhood", default=12, type=int)
    parser.add_argument("--topk", default=5, type=int)
    parser.add_argument("--temperature", default=0.1, type=float)
    return parser.parse_args()


if __name__ == "__main__":
    run_davis_eval(parse_args())
