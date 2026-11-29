# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Megatron Bridge Recipe Configurations (lazy-import port).

Upstream eagerly star-imports every model family's recipe here, which drags in
optional third-party deps (e.g. ``megatron.energon`` via bagel) that this port
does not install and that sail's Qwen3.5 entry never uses. Recipe symbols are
resolved on first attribute access instead, so
``from megatron.bridge.recipes.utils.optimizer_utils import ...`` works without
importing the whole recipe catalog.
"""

import importlib


_RECIPE_SUBMODULES = (
    "bagel", "beam", "deepseek", "diffusion_gemma", "gemma", "glm", "gpt_oss",
    "kimi_vl", "llama", "minimax", "ministral3", "moonlight", "muse_glimmer",
    "muse_spark_open", "nemotronh", "nemotronh_multimodal", "olmoe", "qwen",
    "qwen2_audio", "qwen_omni", "qwen_vl", "stepfun", "wan",
)


def __getattr__(name: str):
    for sub in _RECIPE_SUBMODULES:
        try:
            module = importlib.import_module(f"{__name__}.{sub}")
        except Exception:
            continue
        if hasattr(module, name):
            return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
