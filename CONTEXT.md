# Matryoshka Memory-Augmented SSL

Self-supervised visual representation learning combining nested Matryoshka subspaces with non-parametric memory banks.

## Language

**Representation**:
The backbone output vector produced for an image view and evaluated on downstream tasks.
_Avoid_: Feature, backbone embedding

**Embedding**:
The projected vector stored in memory and consumed by the self-supervised loss.
_Avoid_: Projection, code

**Scale**:
A single Matryoshka prefix dimensionality sliced from a Representation (e.g., 64, 128, 256, 384).
_Avoid_: Level, slice, granularity

**Memory Bank**:
A single FIFO queue that stores Embeddings for one Scale.
_Avoid_: Memory component, buffer, queue

**Memory Block**:
A randomly partitioned subset of slots drawn from a Memory Bank to form one softmax distribution during a training step.
_Avoid_: Partition, subgroup, cluster group

**Aligned Memory Block**:
A Memory Block whose slots reference the exact same historical images across two or more Memory Banks by FIFO recency.
_Avoid_: Shared partition, matched block

**Routed Memory Block**:
A per-image Memory Block in a finer Scale's Memory Bank composed of the historical images retrieved as nearest coarse neighbors by the preceding Scale's Memory Bank.
_Avoid_: Hard negative block, zoom block, neighborhood subset

**Teacher Diffusion**:
One-step non-parametric smoothing of a teacher Embedding toward its weighted top-$k$ nearest neighbors in its Scale's Memory Bank before computing teacher target distributions, while keeping raw undiffused Embeddings in the FIFO queue.
_Avoid_: Memory smoothing, teacher averaging, label propagation

**Within-Memory Loss**:
Cross-view cross-entropy computed inside a single Scale's Memory Bank.
_Avoid_: Local loss, intra-scale loss

**Cross-Memory Loss**:
Cross-view cross-entropy aligning student and teacher distributions across different Scales over Aligned Memory Blocks.
_Avoid_: Inter-scale loss, distillation loss

**Patch Memory Bank**:
A per-Scale FIFO queue (default tapered `[4k, 8k, 16k, 32k]`, zero prototype parameters) storing curated patch-level Embeddings from teacher global views; uses equal-lifespan per-Scale enqueue (`[64, 128, 256, 512]`, 64 steps) in Within-Only mode, or identical `(image, patch_idx)` lockstep enqueue when Patch Routing is enabled.
_Avoid_: Patch codebook, patch buffer

**Attention-Salient Enqueue**:
Selecting teacher patches for Patch Memory Bank insertion by sampling from the top teacher `[CLS]`-attention patches per image rather than uniformly at random, curating a foreground object-part dictionary inside compact memory.
_Avoid_: Salient sampling, foreground filtering

**Patch Routing**:
Applying Coarse-to-Fine Memory Routing at the patch level: using each masked token's coarse Scale-$l$ teacher patch logits over its Patch Memory Bank to retrieve top-$R$ part neighbors and map those exact FIFO slots into Scale-$(l+1)$'s Patch Memory Bank.
_Avoid_: Patch zoom, dense hard negatives

**CyclicMask**:
Inverted block masking with random 2D circular shifts (adapted from Franca) applied to student global crops so masked patch prediction has coherent visible context without spatial-location bias.
_Avoid_: Circular mask, rolled mask

**Per-Scale KoLeo**:
Kozachenko-Leonenko nearest-neighbor uniformity regularization computed independently on each L2-normalized Scale prefix and averaged across Scales, preserving a uniform KoLeo-to-alignment gradient ratio across nested subspaces and preventing tail-slice repulsion shortcuts.
_Avoid_: Full-dim KoLeo, naive KoLeo

**Lifespan-Matched Enqueue**:
Setting each Memory Bank's per-step enqueue count to `K // L` (subsampling a single teacher view when `K // L < global_bs`) so every bank maintains an identical `L`-step FIFO slot horizon and flushes simultaneously across Scales.
_Avoid_: Variable turnover, subsampled queue
