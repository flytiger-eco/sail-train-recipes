# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# Adapted from the BSD-3-Clause Megatron-LM-for-sail training entry point.
# https://github.com/flytiger-eco/Megatron-LM-for-sail/blob/eb8f1b19f39a8d58ec306f21984386e26265a397/examples/multimodal_dev/pretrain_multimodal.py

"""Run native Megatron training with the Qwen3.5 recipe providers."""

import os
import runpy
import sys
from functools import partial
from inspect import signature
from pathlib import Path


def _concat_recipe_pixels(tensors):
    import torch

    if (
        os.getenv("MEGATRON_SKIP_SINGLETON_PIXEL_CAT") == "1"
        and not torch.are_deterministic_algorithms_enabled()
        and len(tensors) == 1
        and tensors[0].is_contiguous()
    ):
        return tensors[0]
    return torch.concat(tensors)


def _model_registry(deterministic_mode=False):
    from qwen35_recipe.data import train_valid_test_datasets_provider
    from qwen35_recipe.model import build_recipe_model
    from qwen35_recipe.vision import get_recipe_vision_config

    from examples.multimodal_dev.models import MODEL_REGISTRY

    native = MODEL_REGISTRY["qwen35_vl"]
    return {
        **MODEL_REGISTRY,
        "qwen35_vl": {
            **native,
            "model_factory_fn": build_recipe_model,
            "vision_config_fn": (
                native["vision_config_fn"] if deterministic_mode else get_recipe_vision_config
            ),
            "dataset_providers": {
                **native["dataset_providers"],
                "mock": train_valid_test_datasets_provider,
            },
        },
    }


def _add_recipe_args(parser):
    from qwen35_recipe.vision_options import add_recipe_vision_args

    from examples.multimodal_dev.arguments import add_multimodal_args

    return add_recipe_vision_args(add_multimodal_args(parser))


def main():
    """Start training using the recipe registry and the native training loop."""
    megatron = Path(os.getenv("MEGATRON_LM_PATH", "/workspace/Megatron-LM-for-sail")).resolve()
    sys.path.insert(0, str(megatron))

    from examples.multimodal_dev import pretrain_multimodal as native

    if "model_registry" not in signature(native.model_provider).parameters:
        # Existing images include the older recipe implementation in the native entry point.
        if "--deterministic-mode" in sys.argv:
            raise RuntimeError(
                "Qwen3.5 recipe deterministic mode requires an updated MCore image."
            )
        runpy.run_path(native.__file__, run_name="__main__")
        return

    import torch
    from qwen35_recipe.profiling import build_profiling_callbacks

    from examples.multimodal_dev.forward_step import (
        forward_step,
        get_batch,
        seqlen_alignment_factor,
    )
    from megatron.core.enums import ModelType
    from megatron.training import pretrain
    from megatron.training.argument_utils import pretrain_cfg_container_from_args
    from megatron.training.arguments import parse_and_validate_args
    from megatron.training.global_vars import set_run_config
    from megatron.training.utils import start_memory_history_recording

    parse_options = {"extra_args_provider": _add_recipe_args}
    if "args_policy" in signature(parse_and_validate_args).parameters:
        from qwen35_recipe.determinism import apply_recipe_determinism

        parse_options["args_policy"] = apply_recipe_determinism
    elif "--deterministic-mode" in sys.argv:
        raise RuntimeError("Qwen3.5 recipe deterministic mode requires an updated MCore image.")
    args = parse_and_validate_args(**parse_options)
    if args.pipeline_model_parallel_size > 1 and not args.use_packed_sequence:
        alignment = seqlen_alignment_factor(
            args.tensor_model_parallel_size, args.context_parallel_size, args.sequence_parallel
        )
        if args.seq_length % alignment != 0:
            raise ValueError(
                f"--seq-length ({args.seq_length}) must be divisible by {alignment} "
                "for fixed-length pipeline parallelism."
            )

    registry = _model_registry(args.deterministic_mode)
    datasets_provider = partial(native.datasets_provider, model_registry=registry)
    datasets_provider.is_distributed = True
    batch_provider = partial(get_batch, concat_pixel_values=_concat_recipe_pixels)
    full_config = pretrain_cfg_container_from_args(args)
    set_run_config(full_config)
    start_memory_history_recording(getattr(full_config, "profiling", None))
    pretrain(
        full_config,
        datasets_provider,
        ModelType.encoder_or_decoder,
        partial(forward_step, get_batch_fn=batch_provider),
        model_provider=partial(native.model_provider, model_registry=registry),
        callbacks=build_profiling_callbacks(),
    )
    if torch.distributed.is_initialized():
        torch.cuda.synchronize()
        torch.distributed.destroy_process_group()
    if getattr(args, "use_megatron_fsdp", False):
        # Complete the successful run before the current PPU FSDP interpreter teardown.
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
