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
  - Edit locally → commit & push to `origin/main` → `git pull --ff-only` on Fox (never edit directly on Fox).
  - Do **not** retrain single-scale MaSSL from scratch — user already has pretrained MaSSL checkpoints for naive-truncation comparisons.
  - Freeze architecture in Phase 1 (`ViT-S/16`, 100 ep) before launching Phase 2 publication runs (`ViT-S/16` 800 ep, `ViT-B/16` 400 ep, `ViT-L/16`).

---

## Completed Experiments (`ViT-S/16`, ImageNet-1K, 100 Epochs, `global_bs = 1024`)

### 1. Multi-Crop (`2G + 10L`, `K = [8k, 16k, 32k, 65k]`, `N_b = [2k, 4k, 8k, 16k]`) — Gate A 2×2 Ablation

| Run Dir (on Fox) | Routing | Teacher Diffusion | Scale 32 (10/20-NN) | Scale 64 | Scale 128 | Scale 256 | Scale 384 | Ep-100 Bank Eff. Rank (`/256`) |
|---|---|---|---|---|---|---|---|---|
| *MaSSL paper ref (single-scale)* | — | — | — | — | — | — | `71.9%` | — |
| `runs/vits16_100ep_multicrop` | ✗ (Within-Only) | ✗ | `65.51 / 65.62` | `70.27 / 70.10` | `71.36 / 71.18` | `71.75 / 71.56` | `71.84 / 71.59` | `207.5 / 218.8 / 222.5 / 223.9` |
| `runs/vits16_100ep_multicrop_diffusion` | ✗ | ✓ (`α=0.25, k=[16,12,8,4]`) | `65.17 / 65.20` | `69.63 / 69.57` | `70.89 / 70.79` | `71.42 / 71.28` | `71.50 / 71.40` | `203.5 / 224.1 / 230.5 / 231.4` |
| `runs/vits16_100ep_multicrop_routed` | ✓ (flat `R=1024, w=0.5`) | ✗ | **`65.67 / 65.83`** | **`70.47 / 70.41`** | `71.80` / **`71.67`** | `72.20 / 72.03` | `72.32 / 72.21` | `210.2 / 224.6 / 227.0 / 228.4` |
| `runs/vits16_100ep_multicrop_active` | ✓ (prog `1024→512→256, w=0.75`) | ✓ (`α=0.25, k=[16,12,8,4]`) | `65.59 / 65.69` | `70.46 / 70.37` | **`71.81`** / `71.63` | **`72.29 / 72.12`** | **`72.36 / 72.23`** | **`208.6 / 232.0 / 235.7 / 236.1`** |

- **Gate A Verdict**: **Drop Teacher Diffusion.** Standalone Diffusion degrades k-NN monotonically across all Scales (`-0.33` to `-0.64 pts`), while Coarse-to-Fine Memory Routing drives the entire accuracy gain (`+0.48 / +0.62` flat; `+0.52 / +0.64` progressive even while overcoming Diffusion's drag).

### 2. Two-View (`2G + 0L`, `K = [4k, 8k, 16k, 32k]`, `N_b = [1k, 2k, 4k, 8k]`) — Early Ablation

| Run Dir (on Fox) | Mode | Scale 32 (10/20-NN) | Scale 64 | Scale 128 | Scale 256 | Scale 384 |
|---|---|---|---|---|---|---|
| `runs/vits16_100ep_2view` | Within-Only | `52.51 / 52.87` | `58.68 / 58.77` | `60.71 / 60.50` | `61.32 / 61.13` | `61.37 / 61.26` |
| `runs/vits16_100ep_2view_m2_consensus` | Cross-Memory `consensus` (`w=0.5`) | `51.25 / 51.53` | `57.58 / 57.68` | `59.14 / 59.12` | `59.63 / 59.59` | `59.73 / 59.70` |

- **Verdict**: Naive Cross-Memory Consensus hurts monotonically with Scale (`-1.56 pts` at Scale 384) and compresses upper-Scale rank (`177 → 149`). Keep as negative ablation in paper.

### 3. Linear Probing (In Progress)

- `runs/vits16_100ep_multicrop_routed/linear_eval` (5-head Matryoshka probe, `global_bs=256`, 100 ep):
  - Best Top-1 through **Epoch 62 / 100** (job `4632917` currently finishing Ep 63→100):
    - `scale_64`: **`67.95%`** | `scale_128`: **`71.38%`** | `scale_256`: **`73.46%`** | `scale_384`: **`74.40%`** | `dino_4blk` (1536-d): **`75.03%`**

---

## Active Fox Slurm Queue (as of 2026-12-21 13:33, 3 / 3 Cap)

| Job ID | Name | Partition / GPUs | State | Script / Output |
|---|---|---|---|---|
| `4632917` | `lin_routed` | `accel` / `2× A100` (`gpu-13`) | **RUNNING** (Ep 63/100) | `scripts/sbatch_eval_linear.sh` → `runs/vits16_100ep_multicrop_routed/linear_eval` |
| `4632958` | `suite_active` | `accel` / `1× A100` | **PENDING** (`Resources`) | `scripts/sbatch_eval_suite.sh` → `runs/vits16_100ep_multicrop_active/eval_suite` |
| `4643248` | `vits_p_within` | `accel_long` / `4× A100 80GB` | **PENDING** | `scripts/sbatch_vits_100ep_patch_within.sh` → `runs/vits16_100ep_patch_within` |

---

## Phase 1 Ablation Queue (ADR-0006 Gates)

1. **Gate A (Teacher Diffusion)**: **DONE → DROP Teacher Diffusion.**
2. **Gate B (Compact Patch Memory Within-Only)**: **QUEUED** (`4643248` `vits_p_within`: Prog. 4× `[CLS]` Routing + `CyclicMask` + `K_patch = [2048, 2048, 4096, 8192]`, `random` enqueue, Teacher Diffusion off).
3. **Gate C (Coarse-to-Fine Patch Routing & Curation)**: Ready in `scripts/sbatch_vits_100ep_patch_routed.sh` (`--patch_cross_memory_mode routed`, `--patch_routed_topk 256 128 64`), plus optional `--patch_enqueue_mode attn_salient` ablation if Gate B/C pass.
4. **Gate D (Equal-Compute Franca Baseline)**: Ready in `scripts/sbatch_vits_100ep_franca.sh` (`--ssl_objective franca_mrl`, copied `MRLDINOHead + MRLDINOLoss`, `global_bs=1024`, 4× A100 80GB).
5. **Fast 4-Part Eval Suite** (`scripts/sbatch_eval_suite.sh` — low-dim k-NN `8..384`, $\mathcal{R}$Oxford5k/$\mathcal{R}$Paris6k + 2-stage retrieval, token norms + RankMe + OOD IN-A/IN-R, DAVIS 2017 multi-Scale VOS): run across `multicrop`, `multicrop_routed`, `multicrop_active`, `vits_p_within`, `vits_p_routed`, `vits_franca`, and user's pretrained MaSSL checkpoint.
6. **Phase 2 (Only after Phase 1 locks final architecture)**: `ViT-S/16` (800 ep), `ViT-B/16` (400 ep), `ViT-L/16` (`global_bs=1024`, 4+ GPUs).
