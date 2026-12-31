# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# Adapted from the BSD-3-Clause Megatron-LM-for-sail repository.
# https://github.com/flytiger-eco/Megatron-LM-for-sail/blob/eb8f1b19f39a8d58ec306f21984386e26265a397/examples/multimodal_dev/models/qwen35_vl/model.py

"""Qwen3.5 model composition for Sail Train Recipes."""

from dataclasses import replace
from functools import partial
from typing import Optional

from torch import Tensor

from examples.multimodal_dev.models.qwen35_vl.factory import build_model as build_native_model
from examples.multimodal_dev.models.qwen35_vl.model import Qwen35VLModel
from megatron.core.models.hybrid.hybrid_layer_specs import hybrid_stack_spec as native_stack_spec
from megatron.core.transformer.enums import CudaGraphModule

from .vision import get_recipe_vision_spec, recipe_vision_encoder
from .vision_options import configure_vision_offload, encode_vision_over_cp


class RecipeQwen35VLModel(Qwen35VLModel):
    """Add recipe vision parallelism and a text-only schedule to the native model."""

    def __init__(
        self,
        *args,
        language_config,
        enable_vision_cp=False,
        disable_vision_encoder=False,
        implementation="native",
        **kwargs
    ):
        self.implementation = implementation
        self.enable_vision_cp = enable_vision_cp
        self.disable_vision_encoder = disable_vision_encoder
        self.deterministic_mode = language_config.deterministic_mode
        super().__init__(*args, language_config=language_config, **kwargs)

    @property
    def decoder(self):
        """Expose the language stack to TE CUDA graph discovery."""
        return self.language_model.decoder

    def _build_vision_encoder(self, **kwargs):
        if self.disable_vision_encoder:
            return None
        if self.deterministic_mode:
            return super()._build_vision_encoder(**kwargs)
        return recipe_vision_encoder(self.implementation)(**kwargs)

    def _run_vision_encoder(self, pixel_values, image_grid_thw):
        if pixel_values is None or pixel_values.numel() == 0:
            return None
        if self.enable_vision_cp:
            return encode_vision_over_cp(
                self.vision_model,
                pixel_values,
                image_grid_thw,
                self.language_model.pg_collection.cp,
                self.spatial_merge_size,
                self.config.hidden_size,
            )
        return super()._run_vision_encoder(pixel_values, image_grid_thw)

    def build_schedule_plan(
        self,
        input_ids: Tensor,
        position_ids: Optional[Tensor],
        attention_mask: Optional[Tensor],
        labels: Optional[Tensor],
        loss_mask: Optional[Tensor] = None,
        padding_mask: Optional[Tensor] = None,
        pixel_values: Optional[Tensor] = None,
        image_grid_thw: Optional[Tensor] = None,
        packed_seq_params=None,
    ):
        """Build the Hybrid plan for a fixed-length text-only microbatch."""
        if (
            self.vision_model is not None
            or (pixel_values is not None and pixel_values.numel() > 0)
            or (image_grid_thw is not None and image_grid_thw.numel() > 0)
            or packed_seq_params is not None
        ):
            raise ValueError("Qwen3.5 EP overlap requires fixed-length text-only batches")
        if labels is None:
            raise ValueError("Qwen3.5 EP overlap requires training labels")
        if position_ids is None:
            position_ids = self.compute_position_ids(input_ids, image_grid_thw=image_grid_thw)
        from .ep_overlap import Qwen35OverlapSchedulePlan

        return Qwen35OverlapSchedulePlan(
            self.language_model,
            input_ids,
            position_ids,
            attention_mask,
            labels=labels,
            loss_mask=loss_mask,
            padding_mask=padding_mask,
        )


def build_recipe_model(args, language_config, vision_config, **kwargs):
    """Select the optional vision and Hybrid stack policies for this run."""
    offload_layers = getattr(args, "vision_offload_num_layers", 0)
    disable_vision = getattr(args, "disable_vision_encoder", False)
    deterministic = language_config.deterministic_mode
    if offload_layers and not disable_vision and not deterministic:
        configure_vision_offload(
            vision_config,
            offload_layers,
            recompute_vision=getattr(args, "recompute_vision", False),
        )

    hybrid_stack_spec = native_stack_spec
    if language_config.cuda_graph_impl == "transformer_engine" and (
        not language_config.cuda_graph_modules
        or CudaGraphModule.attn in language_config.cuda_graph_modules
    ):
        from .graph_attention import Qwen35GraphAttentionLayer

        submodules = hybrid_stack_spec.submodules
        attention_layer = replace(submodules.attention_layer, module=Qwen35GraphAttentionLayer)
        hybrid_stack_spec = replace(
            hybrid_stack_spec, submodules=replace(submodules, attention_layer=attention_layer)
        )

    if language_config.overlap_moe_expert_parallel_comm:
        from .ep_overlap import get_ep_overlap_stack_spec

        hybrid_stack_spec = get_ep_overlap_stack_spec(hybrid_stack_spec)

    return build_native_model(
        args,
        language_config,
        vision_config,
        model_cls=partial(
            RecipeQwen35VLModel,
            vision_spec=None if deterministic else get_recipe_vision_spec(),
            enable_vision_cp=not deterministic and getattr(args, "enable_vision_cp", False),
            disable_vision_encoder=disable_vision,
            implementation=args.qwen35_implementation,
        ),
        stack_spec=hybrid_stack_spec,
        **kwargs,
    )
