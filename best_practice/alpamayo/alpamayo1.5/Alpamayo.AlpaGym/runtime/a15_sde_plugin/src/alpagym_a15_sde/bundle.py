"""AlpaGym policy entry point for the Alpamayo 1.5 diffusion expert."""
from __future__ import annotations

import functools
import logging
import os
import sys
from pathlib import Path
from typing import Any, Callable

# Lightweight path injection: only the alpagym packages needed to import the
# PolicyBundle contract at module load (entry-point discovery stays cheap; the
# heavy cosmos/torch bridge modules are imported lazily inside the hooks, which
# inject the remaining paths themselves).
BP = Path("/opt/alpagym/sources/runtime")
ALPAGYM = Path("/opt/alpagym/sources/alpagym_source/packages")
for _sub in ("runtime/src", "host/src", "plugins/src", "alpasim_configs/src"):
    if str(ALPAGYM / _sub) not in sys.path:
        sys.path.insert(0, str(ALPAGYM / _sub))
if str(BP) not in sys.path:
    sys.path.insert(0, str(BP))

from alpagym_runtime.policies.registry import PolicyBundle  # noqa: E402

logger = logging.getLogger(__name__)

KIND = "alpamayo1_5_sde"
# The released Alpamayo-1.5-10B bundle dir carries NO tokenizer files; the VLM
# tokenizer/processor lives here (local, offline). Mirrors _clrl_grpo_step.PROC8.
PROC8 = Path("/assets/processor")


def install_runtime_bridge() -> None:
    """Register A15SDECosmos + A15SDEWeightMapper + the AutoConfig override.

    Idempotent (same-class re-register is a no-op). Must run BEFORE cosmos
    super-init's ``ModelRegistry.build_model`` / ``AutoConfig.from_pretrained``.
    """
    import _a15_sde_cosmos_model as M

    M.register_a15_sde_cosmos()
    _install_gt_window_if_enabled()
    _install_perf_compat_if_enabled()
    # This NuRec renderer emits PNG (its
    # nvJPEG C++ encoder is not packaged here); adapt the official policy's
    # decode side in-process. Idempotent; no git source modified.
    from alpagym_a15_sde.png_decode_compat import install_png_decode_compat

    install_png_decode_compat()


def _install_perf_compat_if_enabled() -> None:
    """Opt-in device-side perf shims; default OFF so baselines stay comparable.

    A15_PPU_ELEMENTWISE_OPT=1 -> widened bf16->fp32 cast kernels only.
    A15_LIGER_RMSNORM=1       -> that PLUS the fused RMSNorm rebind (which also
                                 enables the cast flag). The rebind is
                                 inference-only by construction (grad-enabled
                                 inputs keep eager), so installing it on both
                                 sides speeds up the rollout while leaving the
                                 trainer's forward/backward numerics untouched.
    """
    if os.environ.get("A15_LIGER_RMSNORM") == "1":
        from alpagym_a15_sde.liger_rmsnorm_compat import install

        install()
    elif os.environ.get("A15_PPU_ELEMENTWISE_OPT") == "1":
        from alpagym_a15_sde.liger_rmsnorm_compat import enable_ppu_elementwise_opt

        enable_ppu_elementwise_opt()


def _install_gt_window_if_enabled() -> None:
    """只在显式启用的新进程中安装GT v2，旧回合评分口径保持不变。"""
    if os.environ.get("A15_GT_WINDOW_V2") == "1":
        from _a15_gt_window import install_driver_reward_patch

        install_driver_reward_patch()


def _filter_by_completed_weight_version(
    rollouts: list[Any],
    current_step: int,
    train_batch_per_replica: int,
    allowed_outdated_steps: int,
) -> list[Any]:
    """将 Cosmos 即将执行的训练步号转换为当前已完成的权重版本。

    仅适配 disaggregated trainer 的告警口径；样本排序、保留规则和
    完整 sibling 的 controller 调度均由原生实现负责。
    """
    from alpagym_runtime.cosmos.rollout_filter import filter_trainable_rollouts

    if current_step < 1:
        raise ValueError("Cosmos 下发的训练步号必须从 1 开始")
    return filter_trainable_rollouts(
        rollouts,
        current_step=current_step - 1,
        train_batch_per_replica=train_batch_per_replica,
        allowed_outdated_steps=allowed_outdated_steps,
    )


def setup_tokenizer(config: Any) -> Any | None:
    """Install the bridge before super-init; return the local PROC8 tokenizer.

    cosmos super-init resolves ``AutoTokenizer.from_pretrained(policy.
    model_name_or_path)`` and OVERWRITES ``self.tokenizer``; the released model
    dir has no tokenizer files, so the RunConfig must point model_name_or_path at
    a tokenizer-bearing bundle dir (t4d-4). We still return the PROC8 tokenizer
    per the hook contract (and as a fallback for callers that honor it).
    """
    install_runtime_bridge()
    if config.mode == "disaggregated":
        from alpagym_runtime.cosmos import trainer

        # controller 在下发任务前递增步号；更新前持有的权重版本是 N-1。
        # 直接赋值同一个适配函数，重复初始化不会叠加减一。
        trainer.filter_trainable_rollouts = _filter_by_completed_weight_version
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(PROC8), trust_remote_code=True)
    if getattr(tokenizer, "pad_token_id", None) is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    return tokenizer


def build_model_inputs(run_config: Any) -> Callable[[Any], tuple[dict[str, Any], Any]]:
    """Return the trainer-side replay input builder (t4d-1 classmethod).

    ``num_context_frames`` is accepted-and-ignored by the builder (the persisted
    tokenized payload is self-describing); we pass it for contract parity with R1.
    """
    from _a15_sde_inference_model import A15SDEInferenceModel

    return functools.partial(
        A15SDEInferenceModel.build_trainer_model_inputs,
        num_context_frames=run_config.policy.model.num_context_frames,
    )


def build_data_packer(run_config: Any, cosmos_role: str | None) -> Any:
    """Build this role's replay data packer with our model-input builder wired in."""
    from alpagym_runtime.cosmos.packer import build_alpagym_data_packer

    install_runtime_bridge()
    return build_alpagym_data_packer(
        run_config=run_config,
        cosmos_role=cosmos_role,
        build_model_inputs=build_model_inputs(run_config),
    )


def load_inference_model(run_config: Any, device: Any, dtype: Any) -> Any:
    """Load the released Alpamayo1_5 (bf16/sdpa/PROC8) and return the SDE adapter.

    Use the released checkpoint and local processor but is
    config-path-driven (``resolve_model_bundle_path``). The adapter installs the
    parameter-free SDE diffusion swap internally and owns ``set_model``
    (FSDP/cosmos unwrap + SDE re-install) for R2R weight sync.
    """
    import json

    import torch
    from alpagym_runtime.policies.model_bundle import resolve_model_bundle_path

    import _clrl_grpo_step as G
    from _a15_sde_inference_model import A15SDEInferenceModel

    # Install PNG-decode compat BEFORE the rollout's first drive: this hook runs
    # in the rollout process (factory.build_inference_engine) and ObservationBuffers
    # resolves the staticmethod at call time, so the patch is active for every session.
    from alpagym_a15_sde.png_decode_compat import install_png_decode_compat

    install_png_decode_compat()
    _install_gt_window_if_enabled()
    _install_perf_compat_if_enabled()

    # t4d-6: optional batch-formation wait so max_batch_size>1 actually forms
    # multi-row batches (no-op unless ALPAGYM_INFER_BATCH_WAIT_S>0).
    from alpagym_a15_sde.batch_infer_compat import install_batch_wait

    install_batch_wait()

    if dtype != torch.bfloat16:
        raise ValueError(f"Alpamayo1_5 SDE expects dtype=bfloat16; got {dtype!r}.")
    model_config = run_config.policy.model
    bundle_dir = resolve_model_bundle_path(Path(model_config.path))
    raw = json.loads((bundle_dir / "config.json").read_text())
    raw["vlm_name_or_path"] = str(G.PROC8)
    raw["attn_implementation"] = "sdpa"
    cfg = G.Alpamayo1_5Config(**raw)
    assert cfg.vocab_size == 155697 and cfg.traj_token_start_idx == 151669
    model = G.Alpamayo1_5.from_pretrained(
        str(bundle_dir), config=cfg, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device)
    model.eval()
    return A15SDEInferenceModel(
        model,
        num_context_frames=model_config.num_context_frames,
        device=str(device),
    )


def get_bundle() -> PolicyBundle:
    """Return the Alpamayo-1.5 SDE runtime hooks (entry-point factory)."""
    return PolicyBundle(
        setup_tokenizer=setup_tokenizer,
        build_data_packer=build_data_packer,
        install_runtime_bridge=install_runtime_bridge,
        load_inference_model=load_inference_model,
        build_model_inputs=build_model_inputs,
    )
