# Coarse-to-Fine Memory Routing for Fine-Scale Specialization

Across Milestone 1 (2-view and multi-crop) and Milestone 2 (`consensus`), scaling from `256`-d to `384`-d yielded only `+0.09` to `+0.13` pts in ImageNet-1K k-NN because random global Memory Blocks at upper Scales are dominated by easy negatives already separated by `Scale 64`, while `consensus` degraded upper Scales by `-1.56` pts via coarse-to-fine rank compression. We therefore introduce **Coarse-to-Fine Memory Routing** (`--cross_memory_mode routed`, `--routed_topk 1024`): each coarser Scale `s - 1`'s detached teacher retrieves per-image top-$R$ coarse neighbors from Memory Bank `s - 1`, maps those exact historical images via circular FIFO alignment into Memory Bank `s`, and computes a cross-view cross-entropy loss over those hard **Routed Memory Blocks** alongside the global Within-Memory Loss.

## Considered Options

- **Replace global Within-Memory Loss with Routed Memory Blocks only**: Risks representation collapse because removing random global negatives eliminates repulsion between distant semantic clusters.
- **Route per teacher view independently**: Doubles `topk` cost and makes the routed candidate set asymmetric across views; averaging both global teacher views produces cleaner, symmetric per-image semantic neighborhoods.

## Consequences

- With proportional Memory Banks (`[8192, 16384, 32768, 65536]`) and fixed `routed_topk = 1024`, each finer Scale zooms 2× deeper into the previous Scale's neighborhood (`12.5% → 6.25% → 3.125%`), forcing upper Representation dimensions `[256:384]` to encode residual fine-grained distinctions.
- Linearly warming up `--cross_memory_weight` (`0.0 → 0.5` over 10 epochs) ensures coarser Scales form reliable global neighborhoods before routing activates.
