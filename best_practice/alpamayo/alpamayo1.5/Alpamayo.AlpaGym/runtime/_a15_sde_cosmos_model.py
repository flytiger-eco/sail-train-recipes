"""Register the frozen VLM and trainable diffusion expert with Cosmos RL."""
from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

# --- sys.path: alpagym packages + released a15 source + recipes + this probe ---
BP = Path("/opt/alpagym/sources/runtime")
A15_SRC = "/opt/alpagym/sources/alpamayo15_source/src"
ALPAGYM = Path("/opt/alpagym/sources/alpagym_source/packages")
RECIPES = Path("/opt/alpagym/sources/alpamayo_recipes/recipes")
for _sub in ("runtime/src", "host/src", "plugins/src", "alpasim_configs/src"):
    if str(ALPAGYM / _sub) not in sys.path:
        sys.path.insert(0, str(ALPAGYM / _sub))
for _p in (A15_SRC, str(RECIPES), str(BP)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch  # noqa: E402
from transformers import AutoConfig  # noqa: E402

from cosmos_rl.policy.model.base import ModelRegistry  # noqa: E402
from cosmos_rl.policy.model.hf_models.weight_mapper import HFModelWeightMapper  # noqa: E402
from cosmos_rl.utils import util  # noqa: E402

from alpamayo1_x_rl.base_cosmos_wrapper import BaseCosmosWrapper  # noqa: E402
from alpamayo1_x_rl.utils.weight_loading import (  # noqa: E402
    copy_state_into_dtensor_shards,
    detect_fsdp2_active,
)

from alpamayo1_5.config import Alpamayo1_5Config  # noqa: E402
from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5  # noqa: E402

from alpagym_runtime.inference.types import drop_single_batch_axis  # noqa: E402

# t4c-VERIFIED training-step pieces (conditioning rebuild / grad-enabled expert
# trace / fp32 SDE rescore / head freeze). Importing the module runs its offline
# env + sys.path setup and defines main() only under __main__ (no side effects).
import _clrl_grpo_step as G  # noqa: E402
import _clrl_sde as SDE  # noqa: E402

logger = logging.getLogger("a15_sde_cosmos_model")

MODEL_FAMILY = "alpamayo1_5"
PROC8 = G.PROC8
HEAD_PREFIXES = G.HEAD_PREFIXES
WRAP_PREFIX = "alpamayo1_5."


# --------------------------------------------------------------------------- config
class A15SDECosmosConfig(Alpamayo1_5Config):
    """Alpamayo1_5Config + cosmos/PPU seams.

    Adds ``get_llm_config`` / ``get_text_config`` (the cosmos HFModelWeightMapper
    and vLLM-style consumers read LLM fields from these; the released flat config
    lacks them), ``has_no_defaults_at_init`` (avoid heavy default-config
    instantiation during serialization), and forces the LOCAL processor + sdpa
    so offline ``AutoConfig.from_pretrained`` on the shipped model dir succeeds.
    Mirrors the official RLWrapperReasoningVLAConfig seams.
    """

    model_type = "alpamayo1_5"
    has_no_defaults_at_init = True

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        # PPU offline: the shipped config.json points at gated remote
        # nvidia/Cosmos-Reason2-8B + flash_attention_2 (unavailable). Force the
        # verified local Qwen3-VL-8B processor + sdpa (env-overridable).
        kwargs["vlm_name_or_path"] = os.environ.get("A15_VLM_PATH") or str(PROC8)
        kwargs["attn_implementation"] = os.environ.get("ALPAMAYO_ATTN_IMPLEMENTATION") or "sdpa"
        super().__init__(*args, **kwargs)

    def _patch_llm_config_vocab(self, cfg: Any) -> Any:
        vocab = getattr(self, "vocab_size", None)
        if vocab is not None:
            if getattr(cfg, "text_config", None) is not None:
                cfg.text_config.vocab_size = vocab
            cfg.vocab_size = vocab
        return cfg

    def get_llm_config(self) -> Any:
        cached = getattr(self, "_cached_llm_config", None)
        if cached is not None:
            return self._patch_llm_config_vocab(cached)
        base_cfg = AutoConfig.from_pretrained(self.vlm_name_or_path, trust_remote_code=True)
        self._cached_llm_config = base_cfg
        return self._patch_llm_config_vocab(base_cfg)

    def get_text_config(self) -> Any:
        llm_cfg = self.get_llm_config()
        if hasattr(llm_cfg, "get_text_config"):
            return llm_cfg.get_text_config()
        return llm_cfg

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.pop("_cached_llm_config", None)
        return d


def _build_local_config(model_name_or_path: str | Path) -> A15SDECosmosConfig:
    """Construct the cosmos config from a model dir (local processor + sdpa)."""
    raw = json.loads((Path(model_name_or_path) / "config.json").read_text())
    return A15SDECosmosConfig(**raw)


# --------------------------------------------------------------------- weight mapper
class A15SDEWeightMapper(HFModelWeightMapper):
    """HF->HF key mapper for the closed-loop diffusion-expert R2R sync.

    Policy params live under the wrapper prefix ``alpamayo1_5.``; the rollout
    (alpagym InferenceEngine) holds the SAME released Alpamayo1_5, so both sides
    normalize to the released checkpoint key space (``vlm.*`` / ``expert.*`` /
    ``action_in_proj.*`` / ``action_out_proj.*``). There is NO vLLM qkv/gate_up
    packing, so split/decompose are identity/empty.
    """

    def __init__(self, hf_config: AutoConfig):
        super().__init__(hf_config.get_llm_config())

    def policy_map_local_key_to_hf_key(self, name: str) -> str:
        name = util.clear_weight_name(name)
        if name.startswith(WRAP_PREFIX):
            name = name[len(WRAP_PREFIX):]
        return name

    def rollout_map_local_key_to_hf_key(self, rollout_weight_name: str) -> str:
        return util.clear_weight_name(rollout_weight_name)

    def rollout_split_local_key_n_param_to_hf_key_n_param(
        self, param_name: str, param: torch.Tensor
    ) -> list[tuple[str, torch.Tensor]]:
        # Closed-loop rollout is the same HF architecture: no qkv/gate_up split.
        return [(self.rollout_map_local_key_to_hf_key(param_name), param)]

    def policy_decompose_param_1_to_n_for_sync(self, name: str) -> list:
        return []


# ------------------------------------------------------------------------ wrapper
class A15SDECosmos(BaseCosmosWrapper):
    """cosmos BaseModel around the released Alpamayo1_5 + SDE diffusion head."""

    def __init__(self, hf_config: AutoConfig):
        super().__init__(hf_config)  # builds self.weight_mapper via ModelRegistry
        self.alpamayo1_5 = Alpamayo1_5(hf_config)
        self._sde_installed = False
        # Freeze flags must be set at CONSTRUCTION time: the cosmos trainer
        # __init__ runs parallelize() (FSDP2) and build_optimizers() BEFORE
        # weight_resume()->model_load_from_hf()->load_hf_weights() runs, so a
        # freeze done at weight-load time leaves all 11B params inside the
        # fused AdamW group (observed: "Total number of trainable parameters:
        # 11078526194" followed by a dtype-mix crash at optimizer.step).
        # requires_grad-only (no dtype cast), matching the official
        # reasoning_vla freeze; keeps the param group homogeneous bf16.
        G.freeze_head_trainable(self.alpamayo1_5)
        # 更正上方旧的 BF16 存储约定：必须在 FSDP/optimizer 建立前提升 head。
        # 冻结的 VLM 保持 BF16；前向计算精度仍由 mixed precision/autocast 控制。
        # Qwen 直接构造会留下部分 FP32 参数；仅规范参数存储，保留 RoPE 等
        # buffer 的原始精度。此处尚未创建 FSDP/optimizer，参数对象不替换。
        with torch.no_grad():
            for param in self.alpamayo1_5.vlm.parameters():
                param.data = param.data.to(dtype=torch.bfloat16)
        for module in (self.alpamayo1_5.expert, self.alpamayo1_5.action_in_proj,
                       self.alpamayo1_5.action_out_proj):
            module.to(dtype=torch.float32)
        self._assert_head_master_precision()

    def _assert_head_master_precision(self) -> None:
        """校验真实参数存储，避免配置写 FP32 而 Adam 实际优化 BF16。"""
        head = [(n, p) for n, p in self.alpamayo1_5.named_parameters()
                if n.startswith(HEAD_PREFIXES)]
        bad = [n for n, p in head if p.dtype != torch.float32 or not p.requires_grad]
        unexpected = [n for n, p in self.alpamayo1_5.named_parameters()
                      if not n.startswith(HEAD_PREFIXES) and p.requires_grad]
        bad_vlm = [n for n, p in self.alpamayo1_5.vlm.named_parameters()
                   if p.dtype != torch.bfloat16 or p.requires_grad]
        if not head or bad or unexpected or bad_vlm:
            raise RuntimeError(
                f"head FP32 master/冻结契约失败: head={len(head)}, "
                f"bad={bad[:5]}, unexpected={unexpected[:5]}, bad_vlm={bad_vlm[:5]}"
            )

    def load_state_dict(self, state_dict, strict: bool = True, **kwargs):
        # cosmos resume (ckpt_manager.load_checkpoint) restores weights via
        # load_state_dict WITHOUT going through load_hf_weights, so the SDE
        # swap must be (re-)installed on this path too (idempotent,
        # parameter-free, state_dict-neutral).
        # assign 会替换参数对象并可能使 optimizer 仍引用旧参数，禁止静默切换。
        if kwargs.get("assign", False):
            raise ValueError("恢复 head 权重必须使用 assign=False 保持 FP32 参数对象")
        self._assert_head_master_precision()
        ret = super().load_state_dict(state_dict, strict=strict, **kwargs)
        self._install_sde_and_freeze()
        self._assert_head_master_precision()
        return ret

    @staticmethod
    def supported_model_types():
        return ["alpamayo1_5"]

    # ------------------------------------------------------------- weight load
    def post_to_empty_hook(self, cosmos_config):
        """物化后校验 head 存储精度；权重内容仍由 load_hf_weights 恢复。"""
        self._assert_head_master_precision()

    def _install_sde_and_freeze(self) -> None:
        if not self._sde_installed:
            # Parameter-free SDE swap (state_dict-neutral, t4a-verified). The SDE
            # lives at alpamayo1_5.diffusion (an nn.Module); do NOT also store it
            # as a wrapper attribute (would double-register the same submodule).
            SDE.install_sde_diffusion(self.alpamayo1_5)
            self._sde_installed = True
        # Idempotent re-assert (flags already set in __init__ before FSDP2 /
        # optimizer build; kept for standalone/non-cosmos callers).
        G.freeze_head_trainable(self.alpamayo1_5)

    def load_hf_weights(
        self,
        model_name_or_path: str,
        parallel_dims=None,
        device: torch.device = None,
        revision: str | None = None,
    ):
        cfg = _build_local_config(model_name_or_path)
        ckpt_model = Alpamayo1_5.from_pretrained(
            str(model_name_or_path), config=cfg, dtype=torch.bfloat16,
            attn_implementation="sdpa",
        ).to("cpu")
        ckpt_state = ckpt_model.state_dict()
        del ckpt_model

        if not detect_fsdp2_active(self.alpamayo1_5):
            self.alpamayo1_5.load_state_dict(ckpt_state, strict=True)
            if device is not None:
                self.alpamayo1_5 = self.alpamayo1_5.to(device)
        else:
            copy_state_into_dtensor_shards(self.alpamayo1_5, ckpt_state, strict=True)
        self._install_sde_and_freeze()
        self._assert_head_master_precision()

    # ------------------------------------------------------------------- FSDP2
    def _apply_fsdp2(self, dp_mesh, fsdp_config: dict, reshard_fn) -> None:
        """Shard visual tower + LM layers + diffusion head + root with FSDP2.

        The VLM is frozen but still sharded for memory; the trainable head
        (expert / action_in_proj / action_out_proj) is sharded per-block. Direct
        submodule forwards in rebuild_conditioning / make_step_fn trigger each
        submodule's own FSDP pre-forward unshard hook.
        """
        from torch.distributed.fsdp import fully_shard

        from alpamayo1_x_rl.utils.fsdp import (
            iter_blocks,
            shard_lm_layers,
            shard_visual_tower,
        )

        self._assert_head_master_precision()
        a15 = self.alpamayo1_5
        shard_visual_tower(a15, fsdp_config, reshard_fn, model_name="A15SDE")
        shard_lm_layers(a15, fsdp_config, reshard_fn, model_name="A15SDE")

        expert = a15.expert
        expert_layers = getattr(expert, "layers", None) or getattr(expert, "blocks", None)
        if expert_layers is not None:
            items = list(iter_blocks(expert_layers))
            n = len(items)
            for idx, (_, blk) in enumerate(items):
                fully_shard(blk, **fsdp_config, reshard_after_forward=reshard_fn(idx, n))
        fully_shard(expert, **fsdp_config, reshard_after_forward=True)
        fully_shard(a15.action_in_proj, **fsdp_config, reshard_after_forward=True)
        fully_shard(a15.action_out_proj, **fsdp_config, reshard_after_forward=True)
        fully_shard(self, **fsdp_config, reshard_after_forward=True)

    # ---------------------------------------------------------------- forward
    @staticmethod
    def _unwrap_inner(model: torch.nn.Module) -> torch.nn.Module:
        """Expose the released Alpamayo1_5 from a (possibly FSDP-wrapped) shell."""
        if hasattr(model, "_get_fsdp_state"):
            from torch.distributed.fsdp import FSDPModule

            model._get_fsdp_state()._lazy_init()
            for submodule in model.modules():
                if isinstance(submodule, FSDPModule):
                    submodule.unshard()
        inner = getattr(model, "alpamayo1_5", None) or getattr(model, "model", None)
        return inner if inner is not None else model

    def forward(
        self,
        *,
        teacher_model: torch.nn.Module | None = None,
        **model_inputs: Any,
    ) -> dict[str, torch.Tensor | None]:
        """Re-score the recorded SDE trace -> {log_probs[R], kl_div[R]|None}.

        ``model_inputs`` is the collated minibatch (leading B axis). Requires
        mini_batch=1 (variable-length tokenized leaves; see module docstring).
        Drops the B=1 axis, reassembles the t4c payload, rebuilds the frozen-VLM
        conditioning, traces the policy head velocities (grad) and the reference
        head velocities (no grad), then runs the fp32 SDE logprob/KL.
        """
        model_inputs.pop("return_log_prob", None)
        samples = model_inputs["samples_list"]
        if samples.shape[0] != 1:
            raise ValueError(
                "A15SDECosmos.forward requires mini_batch=1 (variable-length "
                f"tokenized replay cannot collate B>1); got B={samples.shape[0]}."
            )
        mi = drop_single_batch_axis(model_inputs)
        payload = {
            "model_input": {
                "tokenized_data": mi["tokenized_data"],
                "ego_history_xyz": mi["ego_history_xyz"],
                "ego_history_rot": mi["ego_history_rot"],
            },
            "samples_list": mi["samples_list"],
            "timesteps": mi["timesteps"],
            "noise_level": mi["noise_level"],
            "vlm_generated_ids": mi["vlm_generated_ids"],
            "rope_deltas": mi["rope_deltas"],
        }

        inner = self.alpamayo1_5
        device = next(inner.parameters()).device
        sde = inner.diffusion  # installed SDEFlowMatching (parameter-free math)

        # Frozen-VLM conditioning is identical for policy and reference (the VLM
        # never trains), so rebuild once and reuse for the reference head trace.
        ctx = G.rebuild_conditioning(inner, payload, device)

        ref_vel = None
        if teacher_model is not None:
            ref_inner = self._unwrap_inner(teacher_model)
            ref_samples = torch.as_tensor(
                payload["samples_list"], dtype=torch.float32, device=device).unsqueeze(0)
            ref_ts = torch.as_tensor(
                payload["timesteps"], dtype=torch.float32, device=device).unsqueeze(0)
            ref_vel = G.trace_velocities(ref_inner, ctx, ref_samples, ref_ts, grad=False)

        lp, kl, _vel = G.rescore(inner, sde, ctx, payload, device, ref_vel=ref_vel, grad=True)
        return {
            "log_probs": lp.reshape(-1),
            "kl_div": kl.reshape(-1) if kl is not None else None,
        }

    # ------------------------------------------------------------- construction
    @classmethod
    def from_pretrained(
        cls,
        hf_config: AutoConfig,
        model_name_or_path: str,
        max_position_embeddings: int | None = None,
    ) -> "A15SDECosmos":
        # Build the LOCAL config ourselves (the passed hf_config may carry the
        # remote processor path); mirrors t4c load_model + ReasoningVLACosmos.
        cfg = _build_local_config(model_name_or_path)
        if max_position_embeddings is not None:
            cfg.model_max_length = max_position_embeddings
        cfg._name_or_path = str(model_name_or_path)
        return cls(cfg)

    @classmethod
    def preprocess_hf_config(cls, config) -> AutoConfig:
        """cosmos build_hf_model seam: replace the remote-path config w/ local."""
        return _build_local_config(config.policy.model_name_or_path)


def register_a15_sde_cosmos(*, override_autoconfig: bool = True) -> None:
    """Register the wrapper + WeightMapper into cosmos, and (optionally) override
    the HF AutoConfig entry for ``alpamayo1_5`` so ``AutoConfig.from_pretrained``
    on the shipped model dir resolves to the LOCAL-path config (offline PPU).

    Idempotent for the same classes. Called by the PolicyBundle's
    install_runtime_bridge (t4d-3) and by the standalone smoke (t4d-2).
    """
    ModelRegistry.register_model(A15SDECosmos, A15SDEWeightMapper)
    if override_autoconfig:
        AutoConfig.register("alpamayo1_5", A15SDECosmosConfig, exist_ok=True)
    logger.info("registered A15SDECosmos (model_type=alpamayo1_5) into cosmos ModelRegistry")
