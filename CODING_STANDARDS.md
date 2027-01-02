# Coding Standards

Judgement-call review rules for `/code-review`. Mechanical rules (syntax, CLI flag parity, 4-GPU / `global_bs=1024` invariants, `weights_only=`, `device_ids=`, offline eval imports) live in `scripts/check.sh` and `scripts/check_repo.py` — do not duplicate them here.

## Domain & ADR Alignment

- Use the exact canonical glossary terms from `CONTEXT.md` (**Representation**, **Embedding**, **Scale**, **Memory Bank**, **Memory Block**, **Aligned Memory Block**, **Routed Memory Block**, **Teacher Diffusion**, **Patch Memory Bank**, **Patch Routing**, **CyclicMask**, **Attention-Salient Enqueue**, **Within-Memory Loss**, **Cross-Memory Loss**, **Per-Scale KoLeo**) in identifiers, docstrings, comments, and CLI help text.
- Verify new training objectives, masking rules, or architectural changes against `docs/adr/`. Flag any undocumented reversal of an accepted ADR.

## Training, DDP & Checkpoint Invariants

- Route every student forward pass through `DDP.__call__` (`student(...)`) so gradient all-reduce hooks fire on every trainable parameter (backbone, `masked_embed`, heads).
- Match `student` and `teacher` parameter sets identically whenever toggling backbone flags (e.g., `masked_im_modeling`) so `teacher_without_ddp.load_state_dict(student.module.state_dict())` and EMA `zip` loops stay aligned.
- Initialize raw `nn.Linear` weights *before* applying `torch.nn.utils.parametrizations.weight_norm` so weight initializers mutate the actual underlying parameter tensor rather than the computed `weight` property.
- Preserve FIFO recency lockstep across Scales whenever cross-Scale slot alignment is active (`[CLS]` Memory Banks and routed Patch Memory Banks): capture every Memory Bank's `queue_ptr` *before* calling `update_queue`, and enqueue identical `(image)` or `(image, patch_idx)` items across all Scales in lockstep. Within-Only Patch Memory Banks (`patch_cross_memory_mode=none`) may use per-Scale equal-lifespan enqueue counts per ADR-0006.
- Keep Teacher Embeddings enqueued into Memory Banks raw and undiffused; run Cross-Memory, Patch-Memory, and Sinkhorn-Knopp probability math in `float32`.
- Guarantee every DDP rank receives at least one masked token per step when patch masking is active so collectives never deadlock.
- Ensure every new schedule array constructed in `train_matryoshka` is actually consumed in `train_one_epoch` (not silently bypassed by a static `args.*` scalar).

## Evaluation & Data Integrity

- Keep backbone construction in every `eval_*.py` script consistent with training backbone options so checkpoints never silently drop learned weights (e.g., LayerScale parameters) under `strict=False`.
- Slice each Matryoshka Scale prefix (`[:s]`) from raw unnormalized Representations and L2-normalize each Scale independently before cosine similarity, k-NN, retrieval, or VOS propagation.
- Preserve train/val split separation (`validate_train_dataset`) and `class_to_idx` parity between train and val sets.
- When reading `.tar` archives inside a `Dataset`, store `TarInfo` objects for $O(1)$ offset seeks and close file handles cleanly in `close()`/`__del__()`.
- Round interpolated image dimensions to exact multiples of `patch_size` whenever resizing inputs for ViT evaluation (both single-scale and multi-scale).

## DINOv3 & FSDP2 Invariants (`feat/dinov3-backbone`)

- Ensure every module and buffer in `dinov3_mrl` implements `init_weights()` completely so meta-device construction + NaN-fill leaves zero NaN parameters or FIFO buffers.
- Keep shared projection heads (`cls_head` when `separate_head=false`) to a single FSDP2 forward call per step (concatenate inputs, split outputs) to avoid redundant AllGather/reshard storms.
- Buffer Teacher Embeddings during `compute_losses()` and enqueue only via `commit_memory_updates()` after finite-loss verification so NaN steps never poison Memory Banks.
- Register the EMA teacher once as `model_ema` (property alias for `.teacher`) so DCP checkpoints never duplicate `teacher.*` and `model_ema.*` keys.
- Apply **Per-Scale KoLeo** symmetrically across every Matryoshka Scale prefix (`ADR-0007`) whenever KoLeo is enabled; never apply single-scale full-dim KoLeo alone.
