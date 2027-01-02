# ADR-0006: Compact Multi-Scale Patch Memory, Patch Routing, and Phase 1 Ablation Gates

- **Date**: 2026-12-20
- **Status**: Accepted (amends [ADR-0001](0001-bootstrap-from-massl.md) MIM deferral)

## Context

In [ADR-0001](0001-bootstrap-from-massl.md), we deferred Masked Image Modeling (MIM) while establishing our `[CLS]`-level Matryoshka Memory SSL baseline and validating **Coarse-to-Fine Memory Routing** ([ADR-0004](0004-coarse-to-fine-memory-routing.md), [ADR-0005](0005-active-memory-routing-and-diffusion.md)).

Our primary publication comparison is **Franca** (`arXiv:2507.14137v4`), whose strongest gains over DINOv2 occur on **dense tasks** (Hummingbird in-context segmentation, DAVIS 2017 VOS, TokenCut, overclustering) via a second 131K parametric prototype codebook (`MRLiBOTPatchLoss`, `+52–55M` extra head parameters) plus `CyclicMask`.

To compete head-to-head with Franca on both global and dense benchmarks — without copying Franca's massive parametric codebooks and before committing multi-week compute to final publication runs (`ViT-S` 800 ep, `ViT-B` 400 ep, `ViT-L`) — we need a memory-native patch-level extension and strict component keep/drop gates evaluated in our fast 100-epoch `ViT-S/16` R&D lab.

## Decision

1. **Compact Multi-Scale Patch Memory Banks (`K_patch <= 8192`)**:
   - Maintain a compact FIFO **Patch Memory Bank** per Scale (`[2048, 2048, 4096, 8192]` with stochastic **Memory Blocks** `[512, 512, 1024, 2048]`, zero trainable prototype parameters).
   - Enqueue $P_{\text{enq}} = 1$ curated patch per image per step from the teacher's global view (`1024` patches/step at `global_bs = 1024`) so an `8192`-slot bank spans 8 full batches (`8,192` distinct images) while every Scale enqueues the exact same `(image, patch_idx)` in FIFO lockstep.
   - Support two ablatable curation modes: `random` (uniform baseline) and `attn_salient` (**Attention-Salient Enqueue**, sampling from top teacher `[CLS]`-attention patches to curate foreground object parts).
2. **Coarse-to-Fine Patch Routing + CyclicMask**:
   - Reuse Franca's `CyclicMask` (`masking.py`) and existing `masked_im_modeling` in `models/vision_transformer.py` on student global crops (unmasked local crops unchanged).
   - Reuse `map_slots_between_banks` (`cross_memory.py`) for **Patch Routing** (`--patch_cross_memory_mode routed`, `--patch_routed_topk 256 128 64`), unifying `[CLS]` and patch supervision under a single Active External Memory mechanism that parametric codebooks structurally cannot express.
3. **Global Batch Size & Hardware Invariant**:
   - All large pretraining experiments enforce `global_bs = 1024` across `4` GPUs (using `--gradient_accumulation` with DDP `no_sync()` when needed for larger backbones such as `ViT-B/16`).
4. **Strict Phase 1 Keep/Drop Gates (100-ep `ViT-S/16`, `global_bs = 1024`)**:
   - Every proposed component must demonstrate a clear positive delta on our fast multi-Scale global + dense eval suite (k-NN `8..384`, $\mathcal{R}$Oxford/$\mathcal{R}$Paris + 2-stage retrieval, DAVIS 2017 VOS, token norms, RankMe) — otherwise it is dropped before Phase 2 scaling:
     - **Gate A (Teacher Diffusion) — DECIDED (2026-12-21): DROP Teacher Diffusion**: `matryoshka_diff` (`71.50 / 71.40%` at Scale 384) underperformed Within-Only (`71.84 / 71.59%`) across every Scale (`-0.33` to `-0.64 pts`), proving Coarse-to-Fine Memory Routing drives the entire accuracy gain. Teacher Diffusion is disabled (`α = 0`) in Gates B/C and excluded from the final method.
     - **Gate B (Compact Patch Memory) — DECIDED (2026-12-30): FULL PASS**: `Patch Within-Only` (`vits_p_within`) jumped to `73.14 / 73.06%` IN-1K k-NN (`+1.30`), `76.04%` linear probe (`dino_4blk`), `60.94%` DAVIS 2017 VOS (`+1.21`), `58.24 / 32.17%` $\mathcal{R}$Paris6k, `11.51%` IN-A (`+1.92`), `36.63%` IN-R (`+1.79`), and `0.00%` token-norm outliers across all 12 layers.
     - **Gate C (Patch Routing) — DECIDED (2026-12-31): DROP Patch Routing**: `vits_p_routed` tied on k-NN (`73.19 / 72.99%`) but degraded DAVIS 2017 VOS (`60.19%`, `-0.75..-1.33`), $\mathcal{R}$Oxford5k (`27.43 / 7.02%`), $\mathcal{R}$Paris6k (`57.45 / 31.59%`), and Val `[CLS]` RankMe (`129.5`).
     - **Gate D (Equal-Compute Franca Baseline) — DECIDED (2026-12-31): DECISIVE SWEEP**: Gate B beat equal-compute Franca `MRLDINO` across every metric (`+5.68%` k-NN, `+6.66` $\mathcal{R}$Oxford, `+6.80` $\mathcal{R}$Paris, `+1.21%` DAVIS, `+21.2` RankMe).

### Amendment (2027-01-02): Equal-Lifespan Tapered Within-Only Patch Memory

Because Gate C dropped Patch Routing (`patch_cross_memory_mode = none`), Patch Memory Banks no longer map slots across Scales via `map_slots_between_banks` and therefore do not require identical per-step enqueue counts across Scales. Furthermore, Gate B's `[2048, 2048, 4096, 8192]` banks at `1024` patches/step turned over every 2 steps at Scales 64 & 128 (`Patch Bank RankMe = 35.7 / 31.8 / 51.4 / 72.7`).

We therefore amend Decision §1 defaults for Within-Only Patch Memory:
- **Tapered Patch Memory Pyramid**: default `--patch_memory_sizes [4096, 8192, 16384, 32768]` and `--patch_partition_sizes [1024, 2048, 4096, 8192]` (zero trainable prototype parameters).
- **Equal-Lifespan Per-Scale Enqueue (`--patch_memory_lifespan 64`, default)**: each Within-Only Patch Memory Bank enqueues `enq_s = K_patch_s // 64` patches/step (`[64, 128, 256, 512]` global, `[16, 32, 64, 128]` per rank on 4 GPUs), giving every Scale an identical **64-step FIFO horizon** (matching the 64-step horizon of the `65K` `[CLS]` Memory Bank) and simultaneous warmup.
- **Lockstep Guard Preserved**: whenever `--patch_cross_memory_mode routed` is selected, `resolve_patch_enqueue_sizes` strictly enforces identical per-Scale enqueue counts for cross-Scale FIFO lockstep. Legacy Gate B scripts pass `--patch_memory_lifespan 0` to reproduce `[1024]*4`.

## Consequences

- Amends ADR-0001's MIM exclusion with a zero-prototype-parameter, memory-native patch mechanism (`Within-Only` tapered `[4k..32k]` with equal 64-step lifespan).
- Prevents premature multi-week training runs on unvalidated recipes by requiring every component to clear an isolated 100-ep `ViT-S/16` ablation gate first.
