# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

from .attention import CausalSelfAttention, LinearKMaskedBias, SelfAttention
from .block import CausalSelfAttentionBlock, SelfAttentionBlock
from .ffn_layers import Mlp, SwiGLUFFN
from .fifo_memory import (
    FIFOMemoryBank,
    MultiScaleGlobalMemory,
    MultiScalePatchMemory,
    map_slots_between_banks,
    recency_aligned_slot_ids,
    select_random_patch_indices,
)
from .layer_scale import LayerScale
from .matryoshka_head import MatryoshkaProjectionHead, ScaleProjectionHead
from .patch_embed import PatchEmbed
from .rms_norm import RMSNorm
from .rope_position_encoding import RopePositionEmbedding
