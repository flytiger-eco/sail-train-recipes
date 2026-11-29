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

"""VLM dataset utilities (trimmed port for Megatron-Bridge main).

This port only carries ``mock_perf_provider`` (added by sail's qwen35 patch).
The upstream ``__init__`` eagerly re-exported EnergonProvider and every model's
collate_fn (gemma/glm/kimi/nemotron/...), none of which exist in bridge main's
tree shape; importing them here would require porting unrelated model packages.
Import submodules directly instead, e.g.::

    from megatron.bridge.data.vlm_datasets.mock_perf_provider import MockPerfVLMProvider
"""

from megatron.bridge.data.vlm_datasets.mock_perf_provider import MockPerfVLMProvider


__all__ = ["MockPerfVLMProvider"]
