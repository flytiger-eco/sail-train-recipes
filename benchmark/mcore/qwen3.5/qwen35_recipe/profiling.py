# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Adapted from the BSD-3-Clause Megatron-LM-for-sail repository.
# https://github.com/flytiger-eco/Megatron-LM-for-sail/blob/4e673eec6e03f241efdaaf75c1b724aa6618f566/megatron/training/profiling.py

"""Asight capture and Torch trace export for the Qwen3.5 recipes."""

import os
from functools import partial
from pathlib import Path

import torch

from megatron.training.callbacks import Callback, CallbackManager


class _AsightCallback(Callback):
    def on_train_start(self, context):
        from model_prof import prof_iter

        self._profile_iteration = prof_iter

    def on_train_iteration_boundary(self, context):
        self._profile_iteration(context.train_state.iteration)


def _configure_torch_trace_handler(context, profile_dir, snapshot_path):
    default_trace_handler = context.pytorch_profiler_trace_handler
    if snapshot_path:
        torch.cuda.memory._record_memory_history(max_entries=100_000)

    def trace_handler(profiler):
        rank = torch.distributed.get_rank()
        try:
            if profile_dir:
                profile_dir.mkdir(parents=True, exist_ok=True)
                profiler.export_chrome_trace(f"{profile_dir}/rank-{rank}.json.gz")
            else:
                default_trace_handler(profiler)
            if snapshot_path:
                snapshot = snapshot_path
                if rank != 0:
                    snapshot = snapshot.with_name(f"{snapshot.stem}_rank{rank}{snapshot.suffix}")
                snapshot.parent.mkdir(parents=True, exist_ok=True)
                torch.cuda.memory._dump_snapshot(str(snapshot))
        finally:
            if snapshot_path:
                torch.cuda.memory._record_memory_history(enabled=None)

    context.pytorch_profiler_trace_handler = trace_handler


def build_profiling_callbacks():
    """Register optional profiling callbacks for the native training loop."""
    asight = os.getenv("MODEL_PROFILE") == "1"
    profile_dir = os.getenv("MEGATRON_TORCH_PROFILE_DIR")
    snapshot_path = os.getenv("MEGATRON_TORCH_MEMORY_SNAPSHOT")
    if not (asight or profile_dir or snapshot_path):
        return None

    callbacks = CallbackManager()
    if "on_train_iteration_boundary" not in callbacks.events:
        # Earlier native candidates provided recipe profiling in the training loop.
        return None
    if asight:
        callbacks.add(_AsightCallback())
    if profile_dir or snapshot_path:
        callbacks.register(
            "on_pytorch_profiler_setup",
            partial(
                _configure_torch_trace_handler,
                profile_dir=Path(profile_dir) if profile_dir else None,
                snapshot_path=Path(snapshot_path) if snapshot_path else None,
            ),
        )
    return callbacks
