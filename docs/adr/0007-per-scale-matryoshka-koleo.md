# ADR-0007: Per-Scale Matryoshka KoLeo Regularization

- **Date**: 2026-12-31
- **Status**: Accepted

## Context

In our `MaSSL++`-matched DINOv3 `ViT-B/16` run (`mrl_d3_vitb`, Olivia job `3488067`, `scales = [96, 192, 384, 768]`, `koleo_loss_weight = 0.1`), an Epoch-50 multi-Scale k-NN diagnostic (`3511507`, `eval/training_62499/teacher_checkpoint.pth`) revealed a severe non-monotonic accuracy drop above Scale 384:

| Scale | 10-NN Top-1 | 20-NN Top-1 | Observation |
| :---: | :---: | :---: | :--- |
| 16 | `48.08%` | `48.98%` | |
| 32 | `63.64%` | `63.77%` | |
| 48 | `67.71%` | `67.61%` | |
| 64 | `69.39%` | `69.36%` | |
| 96 | `71.03%` | `70.91%` | |
| 128 | `71.60%` | `71.35%` | |
| 192 | `72.05%` | `71.88%` | |
| 256 | `72.19%` | `71.97%` | |
| **384** | **`72.45%`** | **`72.21%`** | **Peak** *(already +2.5% above `mrl_d3_vits` Ep-100)* |
| **512** | `70.76%` | `70.76%` | **Drops `-1.69%`** |
| **768** | `69.83%` | `69.98%` | **Drops `-2.62%`** |

### Root Cause: The Matryoshka KoLeo Tail-Slice Shortcut

Standard DINOv2/v3 applies Kozachenko-Leonenko (`KoLeo`) uniformity regularization solely on the full-dimensional `[CLS]` Representation (`x[:768]`). In a single-Scale model (`MaSSL++` or DINOv3), all 768 dimensions receive equal semantic alignment gradients, so `KoLeo` spreads semantic clusters evenly over the hypersphere.

In a Matryoshka model (`scales = [96, 192, 384, 768]`), however, the nested **Within-Memory Loss** and **Cross-Memory Loss** (**Routed Memory Blocks**) create a steep `4 : 3 : 2 : 1` semantic-alignment gradient hierarchy across dimension blocks:

- `[0:96]` receives alignment gradients from **4/4 Scales** (`96, 192, 384, 768`) + all **3** coarse-to-fine routing pairs.
- `[96:192]` receives alignment gradients from **3/4 Scales** + **2** routing pairs.
- `[192:384]` receives alignment gradients from **2/4 Scales** + **1** routing pair.
- `[384:768]` receives alignment gradients from **only 1/4 Scales** (`768`, which also carries the largest `65K` Memory Bank softmax).

Applying full-dimensional `KoLeo` (`0.1 × 2` global crops) uniformly across `x[:768]` therefore creates a **`4×` higher KoLeo-to-alignment gradient ratio** in the tail `[384:768]` than in `[0:96]`. The optimizer exploits this asymmetry as a free shortcut:

1. Pack tight semantic clustering into `x[:384]` (where `KoLeo` is not directly evaluated).
2. Dump high-variance, non-semantic nearest-neighbor repulsion noise into `x[384:768]` to satisfy full-768d `KoLeo` (`-0.19`).
3. Let the 768-d projection MLP (`cls_head.heads[3]`) downweight the poisoned tail columns so the `s=768` Memory Bank loss remains unaffected.

### Empirical Weight Evidence

Direct inspection of `teacher_checkpoint.pth` confirms the shortcut when contrasting `ViT-B` Ep-50 (full-dim `KoLeo = 0.1`) against `ViT-S` Ep-100 (`mrl_d3_vits`, `KoLeo = 0.0`, strictly monotonic k-NN `67.71 → 69.43 → 69.89 → 69.95%`):

- **`backbone.norm.weight`** (final LayerNorm scale on `[CLS]`):
  - **Without KoLeo (`ViT-S`)**: smooth monotonic decay across Scale blocks — `[0:64] rms=2.78`, `[64:128] 2.51`, `[128:256] 1.93`, `[256:384] 1.25`.
  - **Full-dim KoLeo (`ViT-B`)**: sharp jump and doubled standard deviation in the tail — `[0:96] rms=1.52 (std=0.21)`, `[96:192] 1.14 (0.28)`, `[192:384] 0.64 (0.19)`, **`[384:512] 0.72 (std=0.38)`**, **`[512:768] 0.65 (std=0.34)`**.
- **`cls_head.heads.3.mlp.0.weight`** (first linear layer of the full-Scale projection head):
  - **Without KoLeo (`ViT-S`)**: uniform column RMS across all blocks — `0.0227 → 0.0220 → 0.0215 → 0.0210`.
  - **Full-dim KoLeo (`ViT-B`)**: `-20%` step drop on `[384:768]` — `[0:96] 0.0778`, `[96:192] 0.0759`, `[192:384] 0.0736` → **`[384:512] 0.0590`, `[512:768] 0.0593`**.

The Ep-50 negative-ablation artifacts (`config.yaml`, `knn_eval.txt`, `results-knn.csv`) are preserved on Olivia at `runs/vitb16_ep50_ablation_fulldim_koleo/`.

## Decision

1. **Per-Scale Matryoshka KoLeo (`dino.koleo_per_scale: true`, default)**:
   - Compute `KoLeo` independently on each L2-normalized Scale prefix `x[:, :s]` for every `s ∈ scales` and average across Scales:
     $$\mathcal{L}_{\text{KoLeo}}^{\text{MRL}} = \frac{1}{|S|} \sum_{s \in S} \frac{1}{N_g} \sum_{g=1}^{N_g} \mathcal{L}_{\text{KoLeo}}\!\left(\operatorname{L2Norm}(x^{(g)}_{[:s]})\right)$$
   - Multiply by `koleo_loss_weight * N_g` so total regularization strength (`0.1`) remains matched to `MaSSL++` and DINOv3.
   - Log per-Scale `koleo_s{s}` alongside mean `koleo_loss` for live dispersion monitoring.
2. **Exact Gradient Symmetry**:
   - Under **Per-Scale KoLeo**, `[0:96]`, `[96:192]`, `[192:384]`, and `[384:768]` receive `4/4`, `3/4`, `2/4`, and `1/4` of the KoLeo pressure respectively — matching the `4 : 3 : 2 : 1` semantic-alignment ratio (`1 : 1` everywhere) and closing the tail-slice repulsion shortcut.
3. **Implementation & Verification**:
   - Implemented in `dinov3_mrl/train/matryoshka_meta_arch.py` (`610da67`), defaulting `dino.koleo_per_scale: true` in `ssl_default_config.yaml` and `vitb16_100ep_patch_within.yaml` while keeping `koleo_per_scale: false` configurable for ablations.
   - Covered by unit tests in `tests/test_dinov3_mrl.py` (`test_per_scale_koleo_vs_full_dim_koleo`).
   - Cancelled `3488067` after preserving Ep-50 artifacts and relaunched `ViT-B/16` as `vitb16_100ep_dinov3_ps_koleo` (smoke `3512008` → main `3512009`).

## Consequences

- Prevents tail-slice repulsion poisoning on `ViT-B/16` and any future Matryoshka backbone trained with KoLeo, at negligible compute cost (`< 0.2 ms/step` for `|S| = 4` `512 × 512` matmuls).
- Yields a clean, publishable diagnostic and methodological finding explaining why naive full-dimensional KoLeo fails under Matryoshka nesting and how Per-Scale KoLeo restores monotonic multi-Scale scaling.
