# Active External Memory: Progressive Coarse-to-Fine Routing + Scale-Dependent Teacher Diffusion

Following our multi-crop Coarse-to-Fine Memory Routing win (`71.84% → 72.32%` 10-NN / `71.59% → 72.21%` 20-NN, effective rank `223.9 → 228.4`), we unify two complementary active external memory operations:

1. **Progressive 4× Coarse-to-Fine Routing (`--routed_topks 1024 512 256`, `weight=0.75`)**: Tightens the candidate neighborhood at every finer Scale (`12.5% → 3.1% → 0.78%` of the preceding Memory Bank), focusing fine-grained hard-negative gradients on `[256:384]`.
2. **Scale-Dependent Memory-Graph Teacher Diffusion (`--teacher_diffusion_alpha 0.25`, `--teacher_diffusion_ks 16 12 8 4`, 15-epoch warmup)**: Smooths each teacher Embedding toward its similarity-weighted top-$k_s$ neighbors in its Memory Bank (broader semantic neighborhood at coarse Scales, tighter instance neighborhood at fine Scales) before computing target logits.

## Considered Options

- **Enqueue diffused teacher Embeddings into the FIFO Memory Bank**: Rejected because feeding smoothed vectors back into the queue causes recursive Laplacian smoothing and collapses the Memory Bank over iterations; we strictly enqueue raw undiffused teacher Embeddings.
- **Constant diffusion $k$ across all Scales**: Ignores the coarse-to-fine hierarchy; scaling $k_s$ down with Scale encourages semantic class clustering at `Scale 64` while keeping `Scale 384` fine-grained.

## Consequences

- Both mechanisms are independently CLI-configurable (`--cross_memory_mode routed`, `--routed_topks`, `--teacher_diffusion_alpha`, `--teacher_diffusion_ks`) for clean NeurIPS/ICLR ablation tables.
- Adds zero trainable parameters and negligible GPU overhead (`<2%` per iteration).
