# Recency-Aligned Cross-Memory Consensus Loss

Milestone 2 adds a Cross-Memory Loss (`--cross_memory_mode consensus`, linearly warmed up to weight `0.5` over the first 10 epochs) alongside the Milestone 1 Within-Memory Loss, keeping proportional Memory Banks (`[4096, 8192, 16384, 32768]`) and aligning their most recent shared slots by circular FIFO recency `(ptr_before - 1 - r) % K_s`.

## Considered Options

- **Uniform Memory Bank sizes**: Simplifies indexing, but changes Milestone 1's memory geometry and confounds the single-variable ablation against Milestone 1's `61.26%` k-NN baseline.
- **Fine-to-coarse distillation only (`teacher@384 → student@coarse`)**: Targets low-dim prefixes directly, but provides no direct multi-scale teacher signal to the full 384-d Scale (where Milestone 1 showed minimal gain from 256-d to 384-d).
- **Direct Embedding alignment across Scales**: Impossible without forcing shared Projection Head coordinate systems; comparing probability distributions over Aligned Memory Blocks is rotation-invariant across independent per-Scale Projection Heads.

## Consequences

- Each training step captures each Memory Bank's `queue_ptr` before enqueuing the current teacher batch so student and teacher logits are aligned over the exact same historical anchor images.
- The `consensus`, `fine_to_coarse`, `bidirectional`, and `none` modes live behind a single `--cross_memory_mode` CLI flag for controlled follow-up ablations.
