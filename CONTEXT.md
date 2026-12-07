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
