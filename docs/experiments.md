# Experiment Log & Active Run Tracker

Single source of truth for completed ImageNet-1K benchmarks, Phase 1 ablation gate decisions, active Fox Slurm jobs, and cluster operational constraints.

---

## Cluster & Operational Invariants

- **Cluster**: Fox (UiO Educloud, `ec-thallesss@fox.educloud.no`, account `ec35`).
- **Remote repo**: `/fp/projects01/ec35/homes/ec-thallesss/representation_learning/src/methods/matryoshka-memory-ssl`
- **Cloned Franca reference repo**: `/fp/projects01/ec35/homes/ec-thallesss/representation_learning/src/methods/Franca`
- **Python env**: `/fp/homes01/u01/ec-thallesss/.conda/envs/pt2/bin/python` (PyTorch `2.6.0+cu124`, `timm`, `xformers`, `sklearn`, `torchmetrics`, `omegaconf`, `fvcore`, `submitit`).
- **ImageNet-1K**: `/fp/projects01/ec35/data/IN2012` (`train/`: 1,281,167 imgs; `val/`: 50,000 imgs; audited zero train/val leakage).
- **Pre-staged downstream datasets** (`/fp/projects01/ec35/data/`): `revisitop` ($\mathcal{R}$Oxford5k / $\mathcal{R}$Paris6k), `copydays`, `imagenet-a`, `imagenet-r` (`.tar`), `imagenet-c`, `imagenet-o`, `davis2017/DAVIS`, `VOCdevkit`, `ADEChallengeData2016`, `coco`, `NYU`, and all 11 SimCLR fine-grained transfer datasets (`food-101`, `CIFAR10`, `CIFAR100`, `sun`, `Cars`, `fgvc-aircraft-2013b`, `dtd`, `oxford-iiit-pet`, `caltech101`, `flowers-102`, `CUB_200_2011`).
- **Hard constraints**:
  - Max **3 Slurm jobs** in queue/running at the same time.
  - All large pretraining runs allocate **4 GPUs** and use **`global_bs = 1024`** (`--gradient_accumulation` when needed).
  - Lightweight evaluation jobs (`scripts/sbatch_eval_suite.sh`, `scripts/sbatch_eval_linear.sh`) should request generic `--gres=gpu:1` / `--gres=gpu:2` (or `rtx_3090`) rather than pinning `a100` so they schedule quickly on idle `rtx_3090` / `a40` / `l40s` nodes.
  - Edit locally → commit & push to `origin/main` → `git pull --ff-only` on Fox (never edit directly on Fox).
  - Do **not** retrain single-scale MaSSL from scratch — user already has pretrained MaSSL checkpoints for naive-truncation comparisons.
  - Freeze architecture in Phase 1 (`ViT-S/16`, 100 ep) before launching Phase 2 publication runs (`ViT-S/16` 800 ep, `ViT-B/16` 400 ep, `ViT-L/16`).
- **New-machine / fresh-session bootstrap**:
  1. Install local pre-commit guardrails (`.git/hooks/pre-commit` is not cloned): `./scripts/install_hooks.sh`
  2. Open persistent Fox SSH ControlMaster (requires 2FA once per machine/session):
     `ssh -M -S ~/.ssh/fox.sock -o ServerAliveInterval=30 -o ControlPersist=4h -fN ec-thallesss@fox.educloud.no`
  3. Check live Fox queue, recent `sacct`, and log tails in one command:
     `ssh -n -T -o BatchMode=yes -S ~/.ssh/fox.sock ec-thallesss@fox.educloud.no "bash /fp/projects01/ec35/homes/ec-thallesss/representation_learning/src/methods/matryoshka-memory-ssl/scripts/fox_status.sh"`
  4. Sync Fox repo after pushing local commits:
     `ssh -n -T -o BatchMode=yes -S ~/.ssh/fox.sock ec-thallesss@fox.educloud.no "cd /fp/projects01/ec35/homes/ec-thallesss/representation_learning/src/methods/matryoshka-memory-ssl && git pull --ff-only"`
  5. Run full unit tests on Fox (`pt2` env, 23 tests):
     `ssh -n -T -o BatchMode=yes -S ~/.ssh/fox.sock ec-thallesss@fox.educloud.no "cd /fp/projects01/ec35/homes/ec-thallesss/representation_learning/src/methods/matryoshka-memory-ssl && /fp/homes01/u01/ec-thallesss/.conda/envs/pt2/bin/python -m unittest discover -s tests -v"`

---

## Completed Experiments (`ViT-S/16`, ImageNet-1K, 100 Epochs, `global_bs = 1024`)

### 1. Multi-Crop (`2G + 10L`, `K = [8k, 16k, 32k, 65k]`, `N_b = [2k, 4k, 8k, 16k]`) — Gate A–D Ablations & DINOv3 Control

| Run Dir | `[CLS]` Routing | Teacher Diff. / Patch Mem. / Backbone | Scale 32 (10/20-NN) | Scale 64 | Scale 128 | Scale 256 | Scale 384 | Ep-100 `[CLS]` Rank (`/256`) |
|---|---|---|---|---|---|---|---|---|
| *MaSSL paper ref (single-scale)* | — | Classic ViT-S/16 | — | — | — | — | `71.9%` | — |
| `runs/vits16_100ep_multicrop_franca` *(Gate D)* | Parametric Franca `MRLDINO` | 4×65k Sinkhorn prototypes (`[CLS]`-only) | `59.82 / 59.78` | `63.32 / 63.07` | `65.67 / 65.51` | `67.10 / 66.73` | `67.46 / 67.13` | — |
| `runs/vits16_100ep_multicrop` | ✗ (Within-Only) | — | `65.51 / 65.62` | `70.27 / 70.10` | `71.36 / 71.18` | `71.75 / 71.56` | `71.84 / 71.59` | `207.5 / 218.8 / 222.5 / 223.9` |
| `runs/vits16_100ep_multicrop_diffusion` | ✗ | Diff (`α=0.25`) | `65.17 / 65.20` | `69.63 / 69.57` | `70.89 / 70.79` | `71.42 / 71.28` | `71.50 / 71.40` | `203.5 / 224.1 / 230.5 / 231.4` |
| `runs/vits16_100ep_multicrop_routed` | ✓ (flat `R=1024, w=0.5`) | — | `65.67 / 65.83` | `70.47 / 70.41` | `71.80 / 71.67` | `72.20 / 72.03` | `72.32 / 72.21` | `210.2 / 224.6 / 227.0 / 228.4` |
| `runs/vits16_100ep_multicrop_active` | ✓ (prog `1024→512→256, w=0.75`) | Diff (`α=0.25`) | `65.59 / 65.69` | `70.46 / 70.37` | `71.81 / 71.63` | `72.29 / 72.12` | `72.36 / 72.23` | `208.6 / 232.0 / 235.7 / 236.1` |
| `runs/vits16_100ep_dinov3_patch_within` *(Olivia)* | ✓ (prog `1024→512→256, w=0.75`) | DINOv3 `ViT-S`, `2G+8L`, `lr=2e-3` *(half MaSSL++ LR)* | `61.86 / 61.85` | `67.71 / 67.60` | `69.43 / 69.26` | `69.89 / 69.72` | `69.95 / 69.67` | `238.1 / 250.3 / 251.5 / 251.3` |
| **`runs/vits16_100ep_patch_within`** *(Gate B)* | ✓ (prog `1024→512→256, w=0.75`) | Patch Within (`K≤8k, random`) | `66.53 / 66.65` | `71.12 / 71.05` | **`72.56 / 72.54`** | `73.06 / 72.88` | `73.14 /` **`73.06`** | **`216.0 / 231.6 / 233.5 / 232.7`** |
| **`runs/vits16_100ep_patch_routed`** *(Gate C)* | ✓ (prog `1024→512→256, w=0.75`) | Patch Within + **Patch Routing** (`256→128→64, w=0.5`) | **`66.68 / 66.63`** | **`71.14 / 71.02`** | `72.50 / 72.47` | **`73.09 / 72.88`** | **`73.18`** `/ 72.99` | `215.3 / 230.3 / 233.0 / 231.3` |

- **Gate A Verdict**: **Drop Teacher Diffusion.** Standalone Diffusion degrades k-NN monotonically across all Scales (`-0.33` to `-0.64 pts`), while Coarse-to-Fine Memory Routing drives the entire accuracy gain (`+0.48 / +0.62` flat; `+0.52 / +0.64` progressive even while overcoming Diffusion's drag).
- **Gate B Verdict (`4643248` + `4656057`)**: **FULL PASS.** Compact Patch Memory (`K_patch = [2048, 2048, 4096, 8192]`, zero trainable prototype params) jumps `+0.82 / +0.85 pts` over `[CLS]` Routed and `+1.30 / +1.47 pts` over Within-Only at Scale 384 (`73.14 / 73.06%`), `+1.21 pts` on DAVIS 2017 VOS (`60.94%`), and `+1.95 / +2.24` on $\mathcal{R}$Paris6k (`58.24 / 32.17%`). Ep-100 Patch Memory Bank rank: `35.7 / 31.8 / 51.4 / 72.7` (`/256`, `mean_cos=+0.071 / +0.039 / +0.008 / +0.004`).
- **Gate C Verdict (`4654977` + `4661231` `suite_p_routed`)**: **DROP Patch Routing.** Ties Gate B on IN-1K k-NN (`73.19 / 72.99%` vs `73.14 / 73.06%`) and boosts Ep-100 Patch Bank RankMe (`33.4 / 39.5 (+7.7) / 51.2 / 81.4 (+8.7)`, halving cosine similarity at Scales 64 & 128), but consistently degrades dense & retrieval transfer: DAVIS 2017 VOS `56.18 / 58.81 / 59.88 / 60.19%` (`-0.75` to `-1.33` vs Gate B `60.94%`), $\mathcal{R}$Oxford5k `27.43 / 7.02%` (`-0.44 / -1.06`), $\mathcal{R}$Paris6k `57.45 / 31.59%` (`-0.79 / -0.58`), and Val `[CLS]` RankMe `54.5 / 87.2 / 114.5 / 129.5`. **Phase 1 architecture is now locked to Gate B (`[CLS]` Progressive Routing + Compact Patch Memory Within-Only).**
- **Gate D Verdict (`4656911` + `4661044` `suite_franca`)**: **DECISIVE SWEEP OVER EQUAL-COMPUTE FRANCA.** Gate B beats parametric Franca `MRLDINO` (`4×65k` Sinkhorn prototypes, `[CLS]`-only) across every benchmark: IN-1K k-NN **`+5.68 / +5.92%`** (`73.14` vs `67.46%`; **`+7.81%`** at Scale 64), $\mathcal{R}$Oxford5k **`+6.66 / +2.21`** (`27.87 / 8.08%` vs `21.21 / 5.87%`), $\mathcal{R}$Paris6k **`+6.80 / +6.58`** (`58.24 / 32.17%` vs `51.44 / 25.59%`), Val `[CLS]` RankMe **`+13.3..+22.1`** (`131.0` vs `109.8` at Scale 384), and DAVIS 2017 VOS **`+1.21%`** at Scale 384 (`60.94%` vs `59.73%`; Franca `64: 58.42% | 128: 59.36% | 256: 59.50% | 384: 59.73%`).
- **Olivia DINOv3 `ViT-S/16` Control (`3450304` + `3475457`)**: Landed at `69.95 / 69.67%` (`-3.19%` vs Fox `vits_p_within`) despite near-max bank rank (`CLS 238–251/256`, `Patch 173–198/256`). Audit vs CAM's `MaSSL++` (`78.08%` on `ViT-B`) revealed `mrl_d3_vits` ran at **half** `MaSSL++`'s peak LR (`2.0e-3` via `linear_wrt_256` vs `MaSSL++`'s `4.0e-3` via `sqrt_wrt_1024`) under `layerwise_decay=0.9` + `patch_embed_lr_mult=0.2` + `layerscale=1e-5`, plus lacked KoLeo `0.1` and `separate_head=true`.
- **Olivia DINOv3 `ViT-B/16` Ep-50 Full-Dim KoLeo Negative Ablation (`3488067` / k-NN `3511507`, see [ADR-0007](adr/0007-per-scale-matryoshka-koleo.md))**: At Epoch 50 (`iter 62,500`), `mrl_d3_vitb` (`lr=4e-3`, `separate_head=true`, `K_patch=[4k..32k]`, full-dim `KoLeo=0.1` on `x[:768]`) hit **`72.45 / 72.21%`** at Scale 384 (`+2.5%` over `mrl_d3_vits` Ep-100 at halfway!) and near-max bank rank (`CLS 246.5–251.6`, `Patch 119.3/194.0/228.8/236.9`), but dropped sharply at Scales 512 (`70.76%`, `-1.69%`) and 768 (`69.83%`, `-2.62%`). Weight inspection proved a **Matryoshka KoLeo Tail-Slice Shortcut** (`backbone.norm.weight` std doubled `0.19 → 0.38` on `[384:768]`, `cls_head.heads[3]` downweighted `[384:768]` by `-20%`). Preserved Ep-50 artifacts on Olivia (`runs/vitb16_ep50_ablation_fulldim_koleo/`), cancelled `3488067`, implemented **Per-Scale KoLeo** (`610da67`, `koleo_per_scale: true`), and relaunched as `vitb16_100ep_dinov3_ps_koleo` (smoke `3512008` → main `3512009`).

### 2. Two-View (`2G + 0L`, `K = [4k, 8k, 16k, 32k]`, `N_b = [1k, 2k, 4k, 8k]`) — Early Ablation

| Run Dir (on Fox) | Mode | Scale 32 (10/20-NN) | Scale 64 | Scale 128 | Scale 256 | Scale 384 |
|---|---|---|---|---|---|---|
| `runs/vits16_100ep_2view` | Within-Only | `52.51 / 52.87` | `58.68 / 58.77` | `60.71 / 60.50` | `61.32 / 61.13` | `61.37 / 61.26` |
| `runs/vits16_100ep_2view_m2_consensus` | Cross-Memory `consensus` (`w=0.5`) | `51.25 / 51.53` | `57.58 / 57.68` | `59.14 / 59.12` | `59.63 / 59.59` | `59.73 / 59.70` |

- **Verdict**: Naive Cross-Memory Consensus hurts monotonically with Scale (`-1.56 pts` at Scale 384) and compresses upper-Scale rank (`177 → 149`). Keep as negative ablation in paper.

### 3. Linear Probing

- `runs/vits16_100ep_multicrop_routed/linear_eval` (5-head Matryoshka probe, `global_bs=256`, 100 ep; **COMPLETED** via `4632917` + resume `4652228`):
  - Final best Top-1 across 100 epochs:
    - `scale_64`: **`69.17%`** | `scale_128`: **`72.12%`** | `scale_256`: **`73.72%`** | `scale_384`: **`74.54%`** | `dino_4blk` (1536-d): **`75.19%`**
- **`runs/vits16_100ep_patch_within/linear_eval`** (`Gate B: Patch-Within`; 5-head Matryoshka probe, `global_bs=256`, 100 ep; **COMPLETED** via `4659457` + resume `4663958`):
  - Final best Top-1 across 100 epochs:
    - `scale_64`: **`70.42%`** (`+1.25`) | `scale_128`: **`73.21%`** (`+1.09`) | `scale_256`: **`74.76%`** (`+1.04`) | `scale_384`: **`75.35%`** (`+0.81`) | `dino_4blk` (1536-d): **`76.04%`** (`+0.85`)

### 4. Fast Downstream Eval Suite (`eval_suite`)

- **`runs/vits16_100ep_multicrop/eval_suite`** (`Within-Only` baseline; job `4652229`, COMPLETED in `55m 25s`, 4-part + DAVIS 2017):
  - **Extreme-Low-Dim k-NN (10 / 20-NN Top-1)**: `8`: `26.63 / 28.30%` | `16`: `54.12 / 54.65%` | `32`: `65.51 / 65.62%` | `64`: `70.27 / 70.10%` | `128`: `71.36 / 71.18%` | `256`: `71.75 / 71.56%` | `384`: `71.84 / 71.59%`.
  - **Retrieval (`imsize=512`, Med / Hard mAP)**:
    - $\mathcal{R}$Oxford5k: `64`: `23.39 / 6.47%` → `384`: `26.81 / 7.11%`; 2-Stage `64→384 (M=200)`: `26.66 / 7.09%`; `128→384 (M=100)`: `26.81 / 7.16%`.
    - $\mathcal{R}$Paris6k: `64`: `53.14 / 26.95%` → `384`: `56.29 / 29.93%` (`mP@10=93.29%`); 2-Stage `64→384 (M=500)`: `55.74 / 29.55%`; `128→384 (M=500)`: `56.17 / 29.83%`.
  - **Layer-Wise Token Norms (5k IN-1K val)**: **`0.00%` outliers (`>3× med`)** across Layers 2–11; Layer-11 `mean(max_norm)=12.02`.
  - **Val `[CLS]` RankMe**: `64`: `57.0/64 (89.0%)` | `128`: `87.3/128 (68.2%)` | `256`: `114.8/256 (44.8%)` | `384`: `129.5/384 (33.7%)`.
  - **Multi-Scale Dense VOS (DAVIS 2017 val $\mathcal{J}_m$)**: `64`: `57.83%` | `128`: `59.10%` | `256`: `59.48%` | `384`: `59.73%`.
- **`runs/vits16_100ep_multicrop_routed/eval_suite`** (`[CLS]` Routed, flat `R=1024`; job `4656910`, **COMPLETED** in `59m 05s`, 4-part + DAVIS 2017 + OOD IN-A/IN-R):
  - **Extreme-Low-Dim k-NN (10 / 20-NN Top-1)**: `8`: `25.01 / 26.76%` | `16`: `53.44 / 53.82%` | `32`: `65.67 / 65.83%` | `64`: `70.47 / 70.41%` | `128`: `71.80 / 71.67%` | `256`: `72.20 / 72.03%` | `384`: `72.32 / 72.21%`.
  - **Retrieval (`imsize=512`, Med / Hard mAP)**:
    - $\mathcal{R}$Oxford5k: `64`: `23.79 / 6.26%` → `384`: `25.96 / 6.53%` (`mP@10=43.60%`); 2-Stage `64→384 (M=200)`: `25.86 / 6.60%`; `128→384 (M=200)`: `25.95 / 6.60%`.
    - $\mathcal{R}$Paris6k: `64`: `54.38 / 26.68%` → `384`: **`57.78 / 30.92%`** (`+1.49 / +0.99` over Within-Only); 2-Stage `128→384 (M=500)`: `57.69 / 30.86%`.
  - **Layer-Wise Token Norms (5k IN-1K val)**: **`0.00%` outliers (`>3× med`)** across Layers 2–11; Layer-11 `mean(max_norm)=11.72`.
  - **Val `[CLS]` RankMe**: `64`: `57.0/64 (89.1%)` | `128`: `91.7/128 (71.6%)` | `256`: `121.5/256 (47.4%)` | `384`: `136.6/384 (35.6%)` (`+7.1` over Within-Only).
  - **Multi-Scale OOD Robustness** (using `linear_checkpoint.pth`):
    - **ImageNet-A** (`7,500 imgs`, Top-1): `64`: `7.23%` | `128`: `8.75%` | `256`: `9.19%` | `384`: **`9.59%`** | `dino_4blk`: `9.00%`.
    - **ImageNet-R** (`30,000 imgs`, Top-1): `64`: `30.85%` | `128`: `32.95%` | `256`: `34.01%` | `384`: `34.45%` | `dino_4blk`: **`34.84%`**.
  - **Multi-Scale Dense VOS (DAVIS 2017 val $\mathcal{J}_m$)**: `64`: **`58.24%`** | `128`: `59.68%` | `256`: `59.90%` | `384`: `60.11%` (`+0.38` over Within-Only).
- **`runs/vits16_100ep_multicrop_active/eval_suite`** (job `4632958`, COMPLETED in `41m 17s`; ran before DAVIS 2017 was added as step 4):
  - **Extreme-Low-Dim k-NN (20-NN Top-1)**: `8`: `25.58%` | `16`: `53.67%` | `32`: `65.69%` | `64`: `70.46%` | `128`: `71.81%` | `256`: `72.29%` | `384`: `72.36%`.
  - **Retrieval (`imsize=512`, Med / Hard mAP)**:
    - $\mathcal{R}$Oxford5k: `64`: `25.19 / 7.38%` → `384`: **`28.45 / 8.19%`** (`+1.64 / +1.08` over Within-Only!); 2-Stage `64→384 (M=200)`: **`28.29 / 8.05%`** (99.4% of full); `128→384 (M=100)`: **`28.43 / 8.20%`** (100% lossless).
    - $\mathcal{R}$Paris6k: `64`: `52.30 / 25.24%` → `384`: `56.28 / 29.53%` (`mP@10=94.14%`); 2-Stage `64→384 (M=500)`: `55.39 / 28.82%`; `128→384 (M=500)`: `56.18 / 29.46%`.
  - **Layer-Wise Token Norms (Franca Fig. 10, 5k IN-1K val)**: **`0.00%` outliers (`>3× med`)** across Layers 2–11; Layer-11 `mean(max_norm)=12.07` (artifact-free without registers).
  - **Val `[CLS]` RankMe**: `64`: `57.5/64 (89.9%)` | `128`: `94.1/128 (73.5%)` | `256`: `125.0/256 (48.8%)` | `384`: **`140.9/384 (36.7%)`** (`+11.4` over Within-Only).
- **`runs/vits16_100ep_patch_within/eval_suite`** (`Gate B: Patch-Within`; job `4656057`, **COMPLETED** in `55m 13s`, 4-part + DAVIS 2017):
  - **Extreme-Low-Dim k-NN (10 / 20-NN Top-1)**: `8`: `24.22 / 25.96%` | `16`: `54.77 / 55.25%` | `32`: `66.53 / 66.65%` | `64`: `71.12 / 71.05%` | `128`: `72.56 / 72.54%` | `256`: `73.06 / 72.88%` | `384`: **`73.14 / 73.06%`**.
  - **Retrieval (`imsize=512`, Med / Hard mAP)**:
    - $\mathcal{R}$Oxford5k: `64`: **`26.24 / 7.80%`** *(best 64-d across all runs! `+2.85 / +1.33` over Within-Only)* → `384`: `27.87 / 8.08%` (`mP@10=43.57% / 14.29%`); 2-Stage `64→384 (M=500)`: `27.79 / 8.05%`; `128→384 (M=500)`: `27.85 / 8.06%`.
    - $\mathcal{R}$Paris6k: `64`: **`54.86 / 28.51%`** → `384`: **`58.24 / 32.17%`** (`+1.95 / +2.24` over Within-Only, `+1.96 / +2.64` over Routed+Diff!); 2-Stage `64→384 (M=500)`: `57.34 / 31.45%`; `128→384 (M=500)`: **`58.08 / 32.04%`** (`99.7%` of full).
  - **Layer-Wise Token Norms (5k IN-1K val)**: **`0.00%` outliers (`>3× med`)** across **ALL 12 layers (Layers 0–11)**; Layer-11 `mean(max_norm)=13.98`.
  - **Val `[CLS]` RankMe**: `64`: `55.4/64 (86.5%)` | `128`: `89.1/128 (69.6%)` | `256`: `116.3/256 (45.4%)` | `384`: `131.0/384 (34.1%)`.
  - **Multi-Scale OOD Robustness** (job `4664995`, `1m 57s`, using Ep-100 `linear_checkpoint.pth`):
    - **ImageNet-A** (`7,500 imgs`, Top-1): `64`: `8.65%` (`+1.42`) | `128`: `9.83%` (`+1.08`) | `256`: `10.79%` (`+1.60`) | `384`: **`11.51%`** (`+1.92` vs `[CLS]` Routed!) | `dino_4blk`: `11.08%` (`+2.08`).
    - **ImageNet-R** (`30,000 imgs`, Top-1): `64`: `32.61%` (`+1.76`) | `128`: `35.19%` (`+2.24`) | `256`: `35.79%` (`+1.78`) | `384`: **`36.23%`** (`+1.78`) | `dino_4blk`: **`36.63%`** (`+1.79`).
  - **Multi-Scale Dense VOS (DAVIS 2017 val $\mathcal{J}_m$)**: `64`: `57.50%` | `128`: **`60.14%`** (`+1.04`) | `256`: **`60.81%`** (`+1.33`) | `384`: **`60.94%`** (**`+1.21` over Within-Only, `+0.83` over `[CLS]` Routed!** → **Gate B FULL PASS**).
- **`runs/vits16_100ep_patch_routed/eval_suite`** (`Gate C: Patch-Routed`; job `4661231`, **COMPLETED** in `52m 35s`, 4-part + DAVIS 2017):
  - **Extreme-Low-Dim k-NN (10 / 20-NN Top-1)**: `8`: `22.99 / 24.77%` | `16`: `54.41 / 55.02%` *(from training eval)* | `32`: `66.68 / 66.63%` | `64`: `71.14 / 71.01%` | `128`: `72.48 / 72.46%` | `256`: `73.09 / 72.88%` | `384`: `73.19 / 72.99%`.
  - **Retrieval (`imsize=512`, Med / Hard mAP)**:
    - $\mathcal{R}$Oxford5k: `64`: `25.56 / 7.04%` → `384`: `27.43 / 7.02%` (`mP@10=42.75%`); 2-Stage `64→384 (M=500)`: `27.38 / 7.05%`; `128→384 (M=500)`: `27.43 / 7.01%`.
    - $\mathcal{R}$Paris6k: `64`: `54.27 / 27.55%` → `384`: `57.45 / 31.59%` (`mP@10=93.57%`); 2-Stage `128→384 (M=500)`: `57.33 / 31.49%`.
  - **Layer-Wise Token Norms (5k IN-1K val)**: **`0.00%` outliers (`>3× med`)** across **ALL 12 layers (Layers 0–11)**; Layer-11 `mean(max_norm)=14.45`.
  - **Val `[CLS]` RankMe**: `64`: `54.5/64 (85.2%)` | `128`: `87.2/128 (68.1%)` | `256`: `114.5/256 (44.7%)` | `384`: `129.5/384 (33.7%)`.
  - **Multi-Scale Dense VOS (DAVIS 2017 val $\mathcal{J}_m$)**: `64`: `56.18%` | `128`: `58.81%` | `256`: `59.88%` | `384`: `60.19%` (`-0.75` vs Gate B → **DROP Patch Routing**).
- **`runs/vits16_100ep_multicrop_franca/eval_suite`** (`Gate D: Franca MRLDINO`; job `4661044`, **COMPLETED** in `55m 23s`, 4-part + DAVIS 2017):
  - **Extreme-Low-Dim k-NN (10 / 20-NN Top-1)**: `8`: `30.52 / 31.67%` | `16`: `52.00 / 52.28%` | `32`: `59.82 / 59.78%` | `64`: `63.31 / 63.08%` | `128`: `65.66 / 65.51%` | `256`: `67.11 / 66.73%` | `384`: `67.46 / 67.14%`.
  - **Retrieval (`imsize=512`, Med / Hard mAP)**:
    - $\mathcal{R}$Oxford5k: `64`: `19.53 / 5.14%` → `384`: `21.21 / 5.87%` (`mP@10=36.43%`); 2-Stage `128→384 (M=500)`: `21.17 / 5.83%`.
    - $\mathcal{R}$Paris6k: `64`: `46.26 / 20.92%` → `384`: `51.44 / 25.59%` (`mP@10=92.86%`); 2-Stage `128→384 (M=500)`: `51.15 / 25.41%`.
  - **Layer-Wise Token Norms (5k IN-1K val)**: `0.02% / 0.01%` outliers in L0–1, `0.00%` in L2–11; Layer-11 `mean(max_norm)=11.95`.
  - **Val `[CLS]` RankMe**: `64`: `42.1/64 (65.8%)` | `128`: `67.0/128 (52.4%)` | `256`: `96.5/256 (37.7%)` | `384`: `109.8/384 (28.6%)`.
  - **Multi-Scale Dense VOS (DAVIS 2017 val $\mathcal{J}_m$)**: `64`: `58.42%` | `128`: `59.36%` | `256`: `59.50%` | `384`: `59.73%`.

---

## Active Fox Slurm Queue (as of 2027-01-02 07:45, 1 / 3 Cap)

| Job ID | Name | Partition / GPUs | State | Script / Output |
|---|---|---|---|---|
| `4665094` | `vits_p_life64` | `accel` / `4× H200 NVL` (`gpu-17`) | **RUNNING** (`1-00:00:00`; Gate B + tapered `[4k..32k]` Patch Memory with equal 64-step lifespan `[64, 128, 256, 512]`, `~0.74 s/it`) | `scripts/sbatch_vits_100ep_patch_lifespan64_h200.sh` → `runs/vits16_100ep_patch_lifespan64` |

## Active Olivia Slurm Queue (`thalva@olivia.sigma2.no`, Account `nn8104k`)

- **Remote repo**: `/cluster/projects/nn8104k/homes/silvatha/methods/matryoshka-memory-ssl` (branch `feat/dinov3-backbone` @ `17cc475`; `main` untouched by DINOv3 code)
- **SSH socket**: `ssh -MNf -o ControlMaster=yes -o ControlPath=~/.ssh/olivia-ctrl -o ControlPersist=4h -o ServerAliveInterval=30 thalva@olivia.sigma2.no`
- **One-command status**: `ssh -n -T -o BatchMode=yes -S ~/.ssh/olivia-ctrl thalva@olivia.sigma2.no "bash /cluster/projects/nn8104k/homes/silvatha/methods/matryoshka-memory-ssl/scripts/olivia_status.sh"`
- **Login-node arch gotcha**: Olivia login nodes are `amd64` while `pytorch_25.12-py3.sif` is `arm64` (GH200) — run `apptainer exec` only on compute nodes via `srun`/`sbatch` (use login-node `python3` + `zipfile`/`numpy` for lightweight checkpoint inspection).

| Job ID | Name | Partition / GPUs | State | Script / Output |
|---|---|---|---|---|
| `3513852` | `mrl_d3_vitb_ps` | `accel` / `2× GH200 95GB` | **PAUSED / POSTPONED** (hit transient Lustre `OSError: Errno 22` at `18h 25m`; clean FSDP2 checkpoint saved at `ckpt/31249` Ep 25.0 with `CLS [242–249]`, `Patch [138–226]`, `koleo_s96..s768=[-0.089..-0.135]`; add `ImageNetQuix` retry guard before resuming) | `scripts/sbatch_olivia_vitb_100ep_dinov3.sh` → `/cluster/work/projects/nn8104k/silvatha/methods/matryoshka_dinov3/vitb16_100ep_dinov3_ps_koleo` |

---

## Phase 1 Ablation Queue (ADR-0006 Gates — ALL DONE)

1. **Gate A (Teacher Diffusion)**: **DONE → DROP Teacher Diffusion.**
2. **Gate B (Compact Patch Memory Within-Only)**: **DONE → FULL PASS & LOCKED PHASE 1 WINNER** (`4643248` + `4656057` + `4659457`/`4663958`: **`73.14 / 73.06%`** IN-1K k-NN `+1.30`, **`76.04%`** `dino_4blk` / **`75.35%`** `scale_384` / **`70.42%`** `scale_64` linear probe, **`60.94%`** DAVIS 2017 VOS `+1.21`, **`58.24 / 32.17%`** $\mathcal{R}$Paris6k `+1.95/+2.24`, **`0.00%`** token-norm outliers across all 12 layers; OOD IN-A/IN-R `4664995` queued).
3. **Gate C (Coarse-to-Fine Patch Routing)**: **DONE → DROP Patch Routing** (`4654977` + `4661231` `suite_p_routed`: ties k-NN `73.19 / 72.99%`, but degrades DAVIS `60.19%` (`-0.75`), $\mathcal{R}$Oxford `27.43 / 7.02%`, $\mathcal{R}$Paris `57.45 / 31.59%`, and Val RankMe `129.5`).
4. **Gate D (Equal-Compute Franca Baseline)**: **DONE → DECISIVE SWEEP** (`4656911` + `4661044` `suite_franca`: Gate B beats Franca on k-NN `+5.68%`, $\mathcal{R}$Oxford `+6.66`, $\mathcal{R}$Paris `+6.80`, Val RankMe `+21.2`, and DAVIS `+1.21%`).
5. **DINOv3 Backbone Controls (`feat/dinov3-backbone`, Olivia)**:
   - `ViT-S/16` (`3450304` + `3475457`): **DONE** (`69.95 / 69.67%`, diagnosed `2×` lower LR than `MaSSL++`).
   - `ViT-B/16` Full-Dim KoLeo (`3488067`, Ep-50 k-NN `3511507`): **STOPPED AT EP 50 → NEGATIVE ABLATION ([ADR-0007](adr/0007-per-scale-matryoshka-koleo.md))** (`384: 72.45% → 512: 70.76% → 768: 69.83%` due to tail-slice repulsion shortcut; preserved in `runs/vitb16_ep50_ablation_fulldim_koleo/`).
   - `ViT-B/16` **Per-Scale KoLeo** (`3513852`, `vitb16_100ep_dinov3_ps_koleo`): **PAUSED AT EP 25.0 (`ckpt/31249`)** after transient Lustre `OSError`; resume postponed per user.
6. **Fast 4-Part Eval Suite** (`scripts/sbatch_eval_suite.sh`): `multicrop`, `multicrop_routed` (incl. OOD), `multicrop_active`, `vits_p_within` (+ OOD `4664995`), `vits_p_routed`, and `vits_franca` all **DONE**; next: user's pretrained MaSSL checkpoint.
7. **Phase 2 (Ready to launch on Fox)**: `ViT-S/16` (300/800 ep), `ViT-B/16` (100/400 ep), `ViT-L/16` (`global_bs=1024`, 4+ GPUs).

### Planned Follow-Up Ablations (Patch Memory Turnover & Capacity)

Motivated by the Ep-100 `vits_p_within` Patch Memory Bank effective rank (`35.7 / 31.8 / 51.4 / 72.7`) and short 2-step turnover at Scale 64 (`K_patch=2048` with `1,024` patches inserted/step):

1. **Smaller Patch Insert Batch Size (`B_patch_enq = 512` or `256` instead of `1024`)**: subsample a fixed global quota of `512` or `256` curated patches per step in exact cross-Scale FIFO lockstep. Keeps Patch Memory Banks compact (`[1k, 2k, 4k, 8k]` without repeating `2k`) while increasing history span to **4–32 steps** at zero extra compute (synergizes naturally with `attn_salient` foreground curation).
2. **Larger Tapered Patch Memory Pyramid (`K_patch_max = 32k`, `[4k, 8k, 16k, 32k]`, blocks `[1k, 2k, 4k, 8k]`)**: validated to Ep 25 in Olivia `3513852` (`Patch Bank RankMe 138–226 / 256`).

---

## Immediate Next Actions

1. **Record Gate B OOD (IN-A / IN-R) results** once `4664995` (`ood_p_within`, ~5 min) finishes.
2. **Complete 100-ep `ViT-S/16` Table 1**: run `eval_suite` on user's pretrained single-scale MaSSL checkpoint (naive truncation) + linear probes on Gate D Franca and `Within-Only`.
3. **Decide Phase 2 Fox launch** (5× `h200_nvl` currently free on `gpu-17`): `ViT-S/16` 300/800-ep Gate B, `ViT-B/16` 100/400-ep Gate B, and/or quick Patch Memory `attn_salient` + `B_patch_enq=256/512` ablation.
