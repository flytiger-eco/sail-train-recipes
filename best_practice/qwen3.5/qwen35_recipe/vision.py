# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# Adapted from the BSD-3-Clause Megatron-LM-for-sail repository.
# https://github.com/flytiger-eco/Megatron-LM-for-sail/blob/eb8f1b19f39a8d58ec306f21984386e26265a397/examples/multimodal_dev/models/qwen35_vl/specs.py

"""Qwen3.5 vision encoder and recipe-only attention selection."""

import os
from dataclasses import replace

import torch

from examples.multimodal_dev.models.base import _NO_CP_GROUP
from examples.multimodal_dev.models.qwen35_vl.configuration import get_qwen35_vl_vision_config
from examples.multimodal_dev.models.qwen35_vl.specs import (
    Qwen35VLVisionSelfAttention,
    _apply_rope_fp32,
    get_qwen35_vl_vision_spec,
)
from examples.multimodal_dev.models.qwen35_vl.vision_encoder import Qwen35VLVisionEncoder
from megatron.core.models.common.embeddings import rope_utils
from megatron.core.utils import nvtx_range_pop, nvtx_range_push

from .vision_options import decode_fixed_vision_frames


def _apply_vision_rope_fp32(
    t,
    freqs,
    config,
    cu_seqlens=None,
    mscale=1.0,
    cp_group=None,
    mla_rotary_interleaved=None,
    inverse=False,
    mla_output_remove_interleaving=False,
    max_seqlen=None,
):
    """Use fused FP32 rotary for fixed-length vision attention where supported."""
    if mla_rotary_interleaved is None:
        mla_rotary_interleaved = getattr(config, "multi_latent_attention", False)

    # Fixed-length vision attention uses SBHD. Keep the same FP32 rotary
    # arithmetic as the cast-based fallback, without materializing FP32 Q/K
    # activations and their backward casts.
    if (
        cu_seqlens is None
        and getattr(config, "apply_rope_fusion", False)
        and getattr(config, "mrope_section", None) is not None
        and getattr(config, "rotary_interleaved", False) is False
        and getattr(config, "multi_latent_attention", False) is False
        and not inverse
        and not mla_output_remove_interleaving
        and mla_rotary_interleaved is False
        and mscale == 1.0
        and t.dim() == 4
        and freqs.dim() == 4
        and freqs.shape[0] == 3
        and rope_utils.fused_apply_mrope is not None
        and rope_utils.get_fused_mrope_unavailable_reason is not None
    ):
        reason = rope_utils.get_fused_mrope_unavailable_reason(t, freqs, config.rotary_interleaved)
        if reason is None:
            if (
                t.shape[-1] == 2 * freqs.shape[-1]
                and os.getenv("MEGATRON_VISION_ROPE_TILED") == "1"
            ):
                from .vision_mrope_tiled import fused_apply_tiled_vision_mrope

                return fused_apply_tiled_vision_mrope(
                    t, freqs, config.mrope_section, interleaved_mrope=config.mrope_interleaved
                )
            return rope_utils.fused_apply_mrope(
                t,
                freqs,
                config.mrope_section,
                interleaved_mrope=config.mrope_interleaved,
                rotary_interleaved=config.rotary_interleaved,
                fp32_compute=True,
            )

    return _apply_rope_fp32(
        t,
        freqs,
        config,
        cu_seqlens=cu_seqlens,
        mscale=mscale,
        cp_group=cp_group,
        mla_rotary_interleaved=mla_rotary_interleaved,
        inverse=inverse,
        mla_output_remove_interleaving=mla_output_remove_interleaving,
        max_seqlen=max_seqlen,
    )


def _apply_vision_rope_fp32_no_cp(
    t,
    freqs,
    config,
    cu_seqlens=None,
    mscale=1.0,
    cp_group=None,
    mla_rotary_interleaved=None,
    inverse=False,
    mla_output_remove_interleaving=False,
    max_seqlen=None,
):
    """Same as ``_apply_vision_rope_fp32`` but forces CP-size=1.

    The vision encoder uses THD packed sequences for variable-resolution
    images.  When the language model uses CP>1, the global CP group would
    incorrectly split the vision seqlens.  This wrapper substitutes a
    trivial group so the vision RoPE sees the full packed sequence; the
    caller's ``cp_group`` argument is intentionally ignored.
    """
    range_name = "qwen35_vl.vision_encoder.rope_apply"
    nvtx_range_push(range_name)
    try:
        return _apply_vision_rope_fp32(
            t,
            freqs,
            config,
            cu_seqlens,
            mscale,
            cp_group=_NO_CP_GROUP,
            mla_rotary_interleaved=mla_rotary_interleaved,
            inverse=inverse,
            mla_output_remove_interleaving=mla_output_remove_interleaving,
            max_seqlen=max_seqlen,
        )
    finally:
        nvtx_range_pop(range_name)


class RecipeVisionSelfAttention(Qwen35VLVisionSelfAttention):
    """Use the recipe's FP32 rotary implementation in the vision layer."""

    rotary_apply = staticmethod(_apply_vision_rope_fp32_no_cp)


class _RecipeVisionLayout:
    """Select the recipe vision decoder layout."""

    def _forward_vision_decoder(self, hidden_states, rotary_pos_emb, grid_thw):
        decoded = decode_fixed_vision_frames(
            self.decoder, self.config, hidden_states, rotary_pos_emb, grid_thw
        )
        if decoded is not None:
            return decoded
        return super()._forward_vision_decoder(hidden_states, rotary_pos_emb, grid_thw)


class RecipeNativeVisionEncoder(_RecipeVisionLayout, Qwen35VLVisionEncoder):
    """Recipe layout with the native position interpolation."""


def recipe_vision_encoder(implementation):
    if implementation == "native":
        return RecipeNativeVisionEncoder
    if implementation != "sail":
        raise ValueError(f"Unknown Qwen3.5 implementation: {implementation}")
    from examples.multimodal_dev.models.qwen35_vl.sail_model import SailQwen35VLVisionEncoder

    class RecipeSailVisionEncoder(_RecipeVisionLayout, SailQwen35VLVisionEncoder):
        """Recipe layout with the explicitly selected SAIL interpolation."""

        def _position_interpolation_device(self):
            return self.pos_embed.weight.device

    return RecipeSailVisionEncoder


def get_recipe_vision_config(**kwargs):
    """Apply optional vision activation fusion before offload and dtype setup."""
    config = get_qwen35_vl_vision_config(**kwargs)
    if os.getenv("MEGATRON_VISION_FUSION") != "1":
        return config
    return replace(
        config,
        activation_func=torch.nn.functional.gelu,
        bias_activation_fusion=True,
        bias_dropout_fusion=True,
    )


def get_recipe_vision_spec():
    """Build the native vision spec with the recipe's attention class."""
    spec = get_qwen35_vl_vision_spec()
    attention = replace(spec.submodules.self_attention, module=RecipeVisionSelfAttention)
    return replace(spec, submodules=replace(spec.submodules, self_attention=attention))
