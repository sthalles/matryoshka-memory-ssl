# Slice Backbone Representations with Independent Per-Scale Projection Heads and Memory Banks

We apply Matryoshka prefix slicing directly to the ViT backbone Representation (`h[:, :m_j]` for Scales `[64, 128, 256, 384]`) and attach an independent `ProjectionHead` and separate FIFO Memory Bank (with proportional Memory Bank and Memory Block sizes, fixed 256-d Embeddings) to each Scale.

## Considered Options

- **Slice projector output only**: Simpler, but because the projector is discarded at evaluation time, it does not guarantee Matryoshka-ordered backbone Representations for downstream tasks.
- **Shared sliced MLP / shared single Memory Bank**: Fewer parameters, but couples projector weights and forces fixed-size memory dynamics across Scales, losing coarse-to-fine specialization.

## Consequences

- Downstream linear probing, k-NN, detection, and segmentation can evaluate both full-dim and truncated prefix Representations directly from the unmodified ViT backbone.
- Each Scale maintains its own FIFO Memory Bank and independent stochastic Memory Blocks, keeping Milestone 1 strictly within-memory while preserving slot-level alignment across banks for future cross-memory losses.
