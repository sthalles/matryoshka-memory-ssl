# Matryoshka Memory-Augmented SSL

Self-supervised visual representation learning combining Matryoshka prefix slicing on ViT **Representations** with per-**Scale** non-parametric FIFO **Memory Banks** and stochastic **Memory Blocks** (bootstrapped from [MaSSL](https://github.com/sthalles/MaSSL)).

## Architecture (Milestone 1 — Within-Memory)

- **Backbone**: Unmodified `vit_small` (`patch_size=16`, `embed_dim=384`) in a student–teacher EMA setup (single backbone forward pass per batch).
- **Matryoshka Scales**: Power-of-2 prefix dimensions sliced directly from the backbone Representation (`--scales 64 128 256 384`).
- **Heads**: Independent 3-layer MaSSL `ProjectionHead` per Scale (`bottleneck_dim=256`, `use_bn=False`), mirrored in the EMA teacher.
- **Per-Scale FIFO Memory Banks & Stochastic Memory Blocks**:
  - `Scale 64` → `K = 4,096`, `partition_size = 1,024` (4 blocks)
  - `Scale 128` → `K = 8,192`, `partition_size = 2,048` (4 blocks)
  - `Scale 256` → `K = 16,384`, `partition_size = 4,096` (4 blocks)
  - `Scale 384` → `K = 32,768`, `partition_size = 8,192` (4 blocks)
- **Objective**: MaSSL cross-view cross-entropy computed independently within each Scale's Memory Bank and averaged across Scales.

## Running on Fox (4× A100)

### Milestone 1 (Within-Memory Only)

```bash
./scripts/train_vits_100ep.sh /path/to/imagenet/train
```

### Milestone 2 (Within-Memory + Cross-Memory Consensus Loss)

```bash
./scripts/train_vits_100ep_m2.sh /path/to/imagenet/train
```

Other Cross-Memory modes (`fine_to_coarse`, `bidirectional`) can be selected via `--cross_memory_mode`.

### Multi-Crop (100-Epoch MaSSL Benchmark Setup: 2 Global + 10 Local Crops)

```bash
./scripts/train_vits_100ep_multicrop.sh /path/to/imagenet/train
```

### Multi-Crop + Coarse-to-Fine Memory Routing

```bash
./scripts/train_vits_100ep_multicrop_routed.sh /path/to/imagenet/train
```

### Multi-Crop + Active External Memory (Progressive Routing + Teacher Diffusion)

```bash
./scripts/train_vits_100ep_multicrop_active.sh /path/to/imagenet/train
# Or submit directly on Fox Slurm (runs 100-ep training + Matryoshka k-NN eval):
sbatch scripts/sbatch_vits_100ep_active.sh
```

### Matryoshka k-NN Evaluation

Extracts raw Representations once and evaluates weighted k-NN across every Scale prefix (`64, 128, 256, 384`):

```bash
./scripts/eval_knn.sh /path/to/imagenet runs/vits16_100ep_2view/checkpoint.pth
```

## Documentation

- Domain glossary: [CONTEXT.md](CONTEXT.md)
- Architectural decisions: [docs/adr/](docs/adr/)
