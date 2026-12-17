"""Deterministic-mode fallbacks for Qwen3.5 recipe optimizations."""

import os

from megatron.core._rank_utils import warn_single_rank


def apply_recipe_determinism(args):
    """Resolve strict-mode fallbacks before Megatron validates the effective options."""
    if getattr(args, "model_arch", None) != "qwen35_vl" or not args.deterministic_mode:
        return

    overrides = {
        "cross_entropy_loss_fusion": False,
        "gdn_kernel_backend": "torch",
        "gdn_pre_gated_delta_rule_fusion": False,
        "gdn_gated_output_norm_fusion": False,
        "overlap_moe_expert_parallel_comm": False,
        "delay_wgrad_compute": False,
        "moe_deepep_autotune": False,
        "use_transformer_engine_op_fuser": False,
        "moe_use_grouped_tensor": False,
        "moe_single_grouped_weight": False,
        "moe_single_grouped_bias": False,
        "moe_megakernel_backend": None,
        "cuda_graph_impl": "none",
        "cuda_graph_modules": [],
        "enable_cuda_graph": False,
        "external_cuda_graph": False,
        "cuda_graph_scope_deprecated": None,
        "enable_vision_cp": False,
        "vision_offload_num_layers": 0,
    }
    if args.moe_token_dispatcher_type == "flex" and (
        args.moe_flex_dispatcher_backend in ("deepep", "deepepv2") or args.moe_enable_deepep
    ):
        overrides.update(moe_token_dispatcher_type="alltoall", moe_enable_deepep=False)
    if args.moe_router_fusion or args.moe_router_aux_loss_fusion:
        overrides["moe_router_aux_loss_fusion"] = False

    changed = []
    for option, value in overrides.items():
        if getattr(args, option, value) != value:
            setattr(args, option, value)
            changed.append(f"{option}={value}")
    if changed:
        warn_single_rank("Qwen3.5 deterministic mode applies " + ", ".join(changed))

    if os.getenv("MEGATRON_SWIGLU_USE_CUDAC") == "1":
        warn_single_rank("Qwen3.5 deterministic mode uses the native SwiGLU path.")
    if any(
        os.getenv(option) == "1"
        for option in (
            "MEGATRON_VISION_FUSION",
            "MEGATRON_VISION_FIXED_LENGTH_ATTENTION",
            "MEGATRON_VISION_ROPE_TILED",
            "MEGATRON_SKIP_SINGLETON_PIXEL_CAT",
        )
    ):
        warn_single_rank("Qwen3.5 deterministic mode uses the native vision path.")
