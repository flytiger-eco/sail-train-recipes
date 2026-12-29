"""Qwen3.5-VL variable-length training entrypoint (2B/4B/9B/27B/35B-A3B).

Trains on pre-converted variable-length conversation JSONL: CORD-v2 through the
``cord_v2`` schema adapter, or typed conversations such as LLaVA-NeXT with no
adapter. In-batch packing turns each microbatch into a THD pack in the Qwen2.5/
Qwen3-VL collate; ``vlm_step`` consumes the resulting ``cu_seqlens``. The
Qwen3-VL-specific step (``qwen3_vl_step``) would pad the batch to a fixed
length instead.

Variable-length pretrain (random init)::

    torchrun --standalone --nproc_per_node=8 \\
        train_qwen35_varlen.py \\
        --model-size 9b --data /cpfs/datasets/llava-next-data/json \\
        --schema-adapter none --seq-length 8192 --mbs 8 --ga 1 \\
        --tp 2 --pp 1 --cp 1 --train-iters 20

SFT from a converted Megatron checkpoint::

    torchrun --standalone --nproc_per_node=8 \\
        train_qwen35_varlen.py \\
        --model-size 9b --data /cpfs/datasets/llava-next-data/json \\
        --schema-adapter none --seq-length 8192 --mbs 8 --ga 1 \\
        --tp 2 --pp 1 --cp 1 --train-iters 100 \\
        --pretrained-checkpoint /path/to/megatron_checkpoints/Qwen3.5-9B-tp2

MoE example (35B-A3B, 16 GPUs)::

    torchrun --nproc_per_node=8 --nnodes=2 \\
        train_qwen35_varlen.py \\
        --model-size 35b_a3b --data /cpfs/datasets/llava-next-data/json \\
        --schema-adapter none --seq-length 8192 --mbs 4 --ga 1 \\
        --tp 2 --ep 16 --pp 1 --cp 1 --train-iters 20

Profiling: ``model_prof``/asys runs are launched through ``prof.sh`` with
``MODEL_PROFILE_RANGE=start,end``; ``MyStepCallback`` calls ``prof_iter(step)``
after each training step (see ``tune_9b.sh``). The ``--enable-profiler``
and ``--enable-memory-snapshot`` flags below control Megatron's own PyTorch
profiler / memory snapshot independently.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import time
from pathlib import Path

import torch
from megatron.bridge.data.sources.hf import HFDatasetSourceConfig
from megatron.bridge.recipes.qwen_vl.h100.qwen35_vl import (
    qwen35_vl_2b_sft_1gpu_h100_bf16_config,
    qwen35_vl_4b_sft_2gpu_h100_bf16_config,
    qwen35_vl_9b_sft_4gpu_h100_bf16_config,
    qwen35_vl_27b_sft_16gpu_h100_bf16_config,
    qwen35_vl_35b_a3b_sft_16gpu_h100_bf16_config,
)
from megatron.bridge.training.callbacks import Callback
from megatron.bridge.training.comm_overlap import CommOverlapConfig
from megatron.bridge.training.config import ConfigContainer
from megatron.bridge.training.finetune import finetune
from megatron.bridge.training.mixed_precision import MixedPrecisionConfig
from megatron.bridge.training.pretrain import pretrain
from megatron.bridge.training.vlm_step import forward_step as vlm_step

logger = logging.getLogger(__name__)

logging.getLogger("megatron.core.tensor_parallel.random").setLevel(logging.ERROR)


# ---------------------------------------------------------------------------
# NUMA binding
# ---------------------------------------------------------------------------


def _get_gpu_numa_node(local_rank: int) -> int | None:
    """Query the NUMA node for the given GPU."""
    result = subprocess.run(
        [
            "nvidia-smi",
            "-i",
            str(local_rank),
            "--query-gpu=pci.bus_id",
            "--format=csv,noheader",
        ],
        capture_output=True,
        text=True,
    )
    nvidia_bus_id = result.stdout.strip()
    if not nvidia_bus_id:
        return None
    parts = nvidia_bus_id.lower().split(":")
    domain = parts[0][-4:]
    sysfs_addr = f"{domain}:{parts[1]}:{parts[2]}"
    numa_path = f"/sys/bus/pci/devices/{sysfs_addr}/numa_node"
    try:
        with open(numa_path) as f:
            node = int(f.read().strip())
            return node if node >= 0 else None
    except (FileNotFoundError, ValueError):
        return None


def _bind_to_gpu_numa():
    """Bind current process to the NUMA node of its GPU."""
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    numa_node = _get_gpu_numa_node(local_rank)
    if numa_node is None:
        return
    try:
        import ctypes

        libnuma = ctypes.CDLL("libnuma.so.1")
        libnuma.numa_run_on_node(numa_node)
        libnuma.numa_set_preferred(numa_node)
    except OSError as e:
        logger.info(f"NUMA binding skipped (libnuma not available): {e}")


_bind_to_gpu_numa()

try:
    from model_prof import prof_iter
except ImportError:

    def prof_iter(iter):  # noqa: D103
        pass


class MyStepCallback(Callback):
    """Apply runtime packing policy and drive model_prof step ranges."""

    def __init__(
        self, pad_to_max_length: bool | None = None, metrics_dir: str | None = None
    ) -> None:
        self.pad_to_max_length = pad_to_max_length
        self.metrics_dir = Path(metrics_dir) if metrics_dir else None
        self.records = []

    def on_data_init_start(self, context):
        """Apply an explicit packing-width policy after config validation."""
        if self.pad_to_max_length is not None:
            context.state.cfg.dataset.pad_to_max_length = self.pad_to_max_length

    def on_train_step_start(self, context):
        if self.metrics_dir is not None:
            torch.cuda.reset_peak_memory_stats()
            self.started = time.perf_counter()

    def on_train_step_end(self, context):
        """Notify model_prof that one training step completed."""
        prof_iter(context.state.train_state.step)
        if self.metrics_dir is not None:
            loss = {
                key: value.detach().cpu().tolist() if torch.is_tensor(value) else value
                for key, value in (context.loss_dict or {}).items()
            }
            self.records.append(
                {
                    "step": context.state.train_state.step + 1,
                    "rank": torch.distributed.get_rank(),
                    "host_step_seconds": time.perf_counter() - self.started,
                    "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                    "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                    "allocated_bytes": torch.cuda.memory_allocated(),
                    "grad_norm": float(context.grad_norm)
                    if context.grad_norm is not None
                    else None,
                    "skipped": bool(context.skipped_iter),
                    "loss": loss,
                }
            )

    def on_train_end(self, context):
        if self.metrics_dir is not None:
            self.metrics_dir.mkdir(parents=True, exist_ok=True)
            rank = torch.distributed.get_rank()
            path = self.metrics_dir / f"train_metrics_rank{rank}.jsonl"
            with path.open("w") as stream:
                for record in self.records:
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            logger.info("TRAIN_METRICS_OK rank=%s output=%s", rank, path)


# ---------------------------------------------------------------------------
# Recipe config mapping
# ---------------------------------------------------------------------------

_RECIPE_MAP = {
    "2b": qwen35_vl_2b_sft_1gpu_h100_bf16_config,
    "4b": qwen35_vl_4b_sft_2gpu_h100_bf16_config,
    "9b": qwen35_vl_9b_sft_4gpu_h100_bf16_config,
    "27b": qwen35_vl_27b_sft_16gpu_h100_bf16_config,
    "35b_a3b": qwen35_vl_35b_a3b_sft_16gpu_h100_bf16_config,
}


def _get_recipe_config(model_size: str):
    """Return the recipe config builder for the requested Qwen3.5-VL size."""
    if model_size not in _RECIPE_MAP:
        raise ValueError(
            f"--model-size must be one of {list(_RECIPE_MAP.keys())}, got {model_size!r}"
        )
    return _RECIPE_MAP[model_size]


# ---------------------------------------------------------------------------
# Feature enablers
# ---------------------------------------------------------------------------


def enable_tp_overlap(cfg: ConfigContainer) -> None:
    """Enable TP communication overlap."""
    cfg.model.sequence_parallel = True
    if cfg.comm_overlap is None:
        cfg.comm_overlap = CommOverlapConfig(tp_comm_overlap=True)
    else:
        cfg.comm_overlap.tp_comm_overlap = True


def enable_grad_overlap(cfg: ConfigContainer) -> None:
    """Overlap gradient reduce and parameter gather."""
    cfg.ddp.overlap_grad_reduce = True
    cfg.ddp.overlap_param_gather = True
    # Bridge reapplies explicit communication settings to DDP during setup.
    if cfg.comm_overlap is not None:
        cfg.comm_overlap.overlap_grad_reduce = True
        cfg.comm_overlap.overlap_param_gather = True


def enable_full_recompute(cfg: ConfigContainer, block_layers: int | None = None) -> None:
    """Recompute all decoder layers, or the first block_layers on each pipeline stage."""
    if block_layers is not None and not 1 <= block_layers <= cfg.model.num_layers:
        raise ValueError(f"--block-recompute-layers must be between 1 and {cfg.model.num_layers}")
    cfg.model.recompute_granularity = "full"
    cfg.model.recompute_method = "uniform" if block_layers is None else "block"
    cfg.model.recompute_num_layers = 1 if block_layers is None else block_layers


def enable_recompute(cfg: ConfigContainer) -> None:
    """Selective activation recompute on core_attn only."""
    cfg.model.recompute_granularity = "selective"
    cfg.model.recompute_method = None
    cfg.model.recompute_num_layers = None
    cfg.model.recompute_modules = ["core_attn"]


def enable_cuda_graph_te(
    cfg: ConfigContainer,
    warmup_steps: int = 3,
    scope: list[str] | None = None,
) -> None:
    """CUDA graph: Transformer Engine scoped. Auto-detects scope for MoE vs dense."""
    if scope is None:
        num_experts = getattr(cfg.model, "num_moe_experts", None)
        scope = ["attn", "moe_router", "moe_preprocess"] if num_experts else ["attn"]
    cfg.model.cuda_graph_impl = "transformer_engine"
    cfg.model.cuda_graph_scope = scope
    cfg.model.cuda_graph_warmup_steps = warmup_steps
    cfg.model.use_te_rng_tracker = True


def enable_full_iteration_graph(cfg: ConfigContainer, warmup_steps: int = 3) -> None:
    """Full iteration CUDA graph (entire fwd+bwd as one graph)."""
    cfg.model.cuda_graph_impl = "full_iteration"
    cfg.model.cuda_graph_warmup_steps = warmup_steps
    cfg.model.use_te_rng_tracker = True
    cfg.ddp.check_for_nan_in_grad = False


def enable_fp8(cfg: ConfigContainer) -> None:
    """FP8 blockwise mixed precision (requires Hopper+ GPU)."""
    cfg.mixed_precision = MixedPrecisionConfig(
        bf16=True,
        params_dtype=torch.bfloat16,
        pipeline_dtype=torch.bfloat16,
        fp8="te",
        fp8_recipe="tensorwise",
        fp8_param_gather=True,
    )


def enable_pytorch_profiler(
    cfg: ConfigContainer,
    step_start: int,
    step_end: int,
    output_dir: str,
) -> None:
    """PyTorch profiler: rank 0 only."""
    cfg.profiling.use_pytorch_profiler = True
    cfg.profiling.profile_step_start = step_start
    cfg.profiling.profile_step_end = step_end
    cfg.profiling.pytorch_profiler_collect_shapes = True
    cfg.profiling.pytorch_profiler_collect_callstack = True
    cfg.profiling.profile_ranks = [0]
    cfg.logger.tensorboard_dir = output_dir


def enable_full_activation_offload(cfg: ConfigContainer) -> None:
    """Enable layer-level CPU activation offloading."""
    cfg.model.cpu_offloading = True
    cfg.model.cpu_offloading_num_layers = max(
        1, getattr(cfg.model, "num_layers", 32) - 1
    )
    cfg.model.cpu_offloading_activations = True
    cfg.model.cpu_offloading_weights = False


def enable_fine_grained_activation_offload(cfg: ConfigContainer) -> None:
    """Enable fine-grained (TE module-level) activation offloading."""
    cfg.model.fine_grained_activation_offloading = True
    cfg.model.offload_modules = [
        "core_attn",
        "qkv_linear",
        "attn_proj",
        "attn_norm",
        "mlp_norm",
    ]


# ---------------------------------------------------------------------------
# MoE config overrides
# ---------------------------------------------------------------------------


def _apply_moe_overrides(cfg: ConfigContainer, args: argparse.Namespace) -> None:
    """Override MoE config from CLI (recipe sets defaults, CLI takes priority)."""
    num_experts = getattr(cfg.model, "num_moe_experts", None)
    if not num_experts:
        return

    if args.ep is not None:
        cfg.model.expert_model_parallel_size = args.ep
    if args.etp is not None:
        cfg.model.expert_tensor_parallel_size = args.etp

    cfg.model.moe_token_dispatcher_type = args.moe_dispatcher_type
    if args.moe_dispatcher_backend:
        cfg.model.moe_flex_dispatcher_backend = args.moe_dispatcher_backend
    cfg.model.moe_grouped_gemm = args.moe_grouped_gemm
    cfg.model.moe_router_fusion = True
    cfg.model.moe_permute_fusion = args.moe_permute_fusion
    cfg.model.use_transformer_engine_op_fuser = args.use_te_op_fuser
    cfg.model.moe_shared_expert_overlap = args.moe_shared_expert_overlap
    if hasattr(cfg.model, "moe_router_force_load_balancing"):
        cfg.model.moe_router_force_load_balancing = args.moe_force_load_balancing
    if hasattr(cfg.model, "moe_router_padding_for_fp8"):
        cfg.model.moe_router_padding_for_fp8 = False
    if hasattr(cfg.model, "overlap_moe_expert_parallel_comm"):
        cfg.model.overlap_moe_expert_parallel_comm = False
    if hasattr(cfg.model, "delay_wgrad_compute"):
        cfg.model.delay_wgrad_compute = False

    if args.moe_deepep_num_sms is not None and hasattr(cfg.model, "moe_deepep_num_sms"):
        cfg.model.moe_deepep_num_sms = args.moe_deepep_num_sms

    if args.enable_deepep_autotune:
        if hasattr(cfg.model, "moe_deepep_autotune"):
            cfg.model.moe_deepep_autotune = True
        cfg.model.moe_flex_dispatcher_backend = args.moe_dispatcher_backend

    logger.info(
        f"MoE config applied: num_experts={num_experts}, "
        f"dispatcher={args.moe_dispatcher_type}, backend={args.moe_dispatcher_backend}, "
        f"grouped_gemm={args.moe_grouped_gemm}, force_load_balancing={args.moe_force_load_balancing}"
    )


# ---------------------------------------------------------------------------
# Config builder
# ---------------------------------------------------------------------------


def build_config(args: argparse.Namespace) -> ConfigContainer:
    """Build ConfigContainer from CLI args and the variable-length data source."""
    world_size = int(os.environ.get("WORLD_SIZE", "8"))
    cp = args.cp
    tp = args.tp
    pp = args.pp
    if min(tp, pp, cp, args.mbs, args.ga) < 1 or world_size % (tp * pp * cp):
        raise ValueError("WORLD_SIZE必须整除TP×PP×CP，MBS/GA/并行尺寸必须为正。")
    dp = world_size // (tp * pp * cp)
    gbs = args.gbs if args.gbs is not None else args.mbs * dp * args.ga
    global_packing = args.enable_global_batch_packing or args.dynamic_cp
    physical_mbs = 1 if global_packing else args.mbs
    if dp < 1 or gbs < 1 or gbs % (dp * physical_mbs):
        raise ValueError(
            f"GBS={gbs} must be a positive multiple of DP ({dp}) * physical MBS ({physical_mbs})."
        )
    if global_packing and args.pad_to_max_length is True:
        raise ValueError("global packing要求未填充样本，不能启用pad_to_max_length。")

    cfg = _get_recipe_config(args.model_size)()
    cfg.model.seq_length = args.seq_length
    cfg.model.tensor_model_parallel_size = tp
    cfg.model.pipeline_model_parallel_size = pp
    cfg.model.virtual_pipeline_model_parallel_size = args.vpp
    cfg.model.context_parallel_size = cp
    # The 35B-A3B recipe pins a 2-stage layer split (17/23) for 16 GPUs; with
    # PP=1 all layers live on the single stage, so drop the split.
    if pp == 1:
        cfg.model.num_layers_in_first_pipeline_stage = None
        cfg.model.num_layers_in_last_pipeline_stage = None
    # The fused pre-GDR path requires the causal-conv1d package. Keep it off by
    # default so a missing/incompatible build cannot break training; enable it
    # explicitly with --enable-gdn-pregdr-fusion.
    if hasattr(cfg.model, "gdn_pre_gated_delta_rule_fusion"):
        cfg.model.gdn_pre_gated_delta_rule_fusion = args.enable_gdn_pregdr_fusion
        logger.info(
            f"gdn_pre_gated_delta_rule_fusion={cfg.model.gdn_pre_gated_delta_rule_fusion}"
        )

    # 逻辑MBS/GA先确定GBS，再将每个实际计算microbatch设为一个pack。
    cfg.train.micro_batch_size = physical_mbs
    cfg.train.global_batch_size = gbs
    cfg.train.train_iters = args.train_iters
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100

    cfg.validation.eval_interval = 0
    cfg.validation.eval_iters = 0
    cfg.logger.log_interval = args.log_interval
    cfg.logger.tensorboard_dir = os.path.join(args.output_dir, "tensorboard")
    cfg.logger.log_throughput_to_tensorboard = True
    cfg.logger.log_timers_to_tensorboard = True
    cfg.logger.log_memory_to_tensorboard = True

    # DDP config
    cfg.ddp.check_for_nan_in_grad = True
    cfg.rerun_state_machine.check_for_nan_in_loss = False
    cfg.ddp.grad_reduce_in_fp32 = True
    cfg.ddp.overlap_grad_reduce = args.enable_grad_overlap
    cfg.ddp.overlap_param_gather = args.enable_grad_overlap
    cfg.ddp.average_in_collective = True
    cfg.ddp.data_parallel_sharding_strategy = "optim_grads_params"
    cfg.ddp.use_distributed_optimizer = True
    cfg.ddp.nccl_ub = os.getenv("ENABLE_COPY_ENGINE", "0") == "1"

    # Variable-length JSONL source; packing happens in the Qwen collate and is
    # consumed by vlm_step through cu_seqlens/position_ids.
    data_jsonl = args.data_jsonl or os.path.join(args.data, "train.jsonl")
    schema_adapter = (
        None if args.schema_adapter.lower() in ("", "none") else args.schema_adapter
    )
    cfg.dataset.seq_length = args.seq_length
    cfg.dataset.source = HFDatasetSourceConfig(
        path_or_dataset="json",
        split="train",
        schema_adapter=schema_adapter,
        load_kwargs={"data_files": data_jsonl},
    )
    cfg.dataset.enable_in_batch_packing = True
    if args.pad_to_max_length is not None:
        cfg.dataset.pad_to_max_length = args.pad_to_max_length
    cfg.dataset.defer_in_batch_packing_to_step = False
    cfg.dataset.in_batch_packing_pad_to_multiple_of = 64
    cfg.dataset.num_workers = args.num_workers
    cfg.dataset.do_validation = False
    cfg.dataset.do_test = False

    # Checkpoint: finetune() needs a pretrained checkpoint, pretrain() does not.
    cfg.checkpoint.pretrained_checkpoint = args.pretrained_checkpoint
    cfg.checkpoint.load = args.resume_checkpoint
    if args.resume_checkpoint:
        cfg.checkpoint.pretrained_checkpoint = None
        cfg.checkpoint.finetune = False
    if args.save_interval > 0:
        cfg.checkpoint.save = os.path.join(args.output_dir, "checkpoints")
        cfg.checkpoint.save_interval = args.save_interval
    else:
        cfg.checkpoint.save = None
        cfg.checkpoint.save_interval = 0

    # MoE overrides (CLI > recipe defaults)
    _apply_moe_overrides(cfg, args)
    # MTP routes are not imported/exported by the HF <-> Megatron conversion path.
    cfg.model.mtp_num_layers = None

    # CP > 1 required configuration
    if cp > 1:
        cfg.model.calculate_per_token_loss = True
        cfg.ddp.average_in_collective = False
        cfg.model.cross_entropy_loss_fusion = False

    cfg.validation.eval_micro_batch_size = None
    cfg.validation.eval_global_batch_size = None
    cfg.model.cuda_graph_impl = "none"

    # -- Apply advanced features --
    if args.enable_sp or args.enable_tp_overlap:
        cfg.model.sequence_parallel = True

    # GDN linear CP mode (chunkwise/headwise). "legacy" is the historical recipe
    # label for the zigzag + all-to-all path, which upstream Megatron calls
    # "headwise"; normalize it so Megatron only ever sees community values.
    if args.linear_cp_mode is not None:
        cfg.model.linear_cp_mode = (
            "headwise" if args.linear_cp_mode == "legacy" else args.linear_cp_mode
        )
        logger.info(f"Set linear_cp_mode={cfg.model.linear_cp_mode}")

    if args.cross_entropy_fusion_impl is not None:
        cfg.model.cross_entropy_fusion_impl = args.cross_entropy_fusion_impl
        cfg.model.cross_entropy_loss_fusion = True
        logger.info(
            f"cross_entropy_fusion_impl overridden to '{args.cross_entropy_fusion_impl}' "
            f"(cross_entropy_loss_fusion={cfg.model.cross_entropy_loss_fusion})"
        )

    if args.disable_cross_entropy_fusion:
        cfg.model.cross_entropy_loss_fusion = False
        logger.info(
            "cross_entropy_loss_fusion forced off by --disable-cross-entropy-fusion"
        )

    if args.enable_grad_overlap:
        enable_grad_overlap(cfg)

    if args.enable_tp_overlap:
        enable_tp_overlap(cfg)

    if args.enable_recompute:
        enable_recompute(cfg)
    elif args.enable_full_recompute:
        enable_full_recompute(cfg)
    elif args.block_recompute_layers is not None:
        enable_full_recompute(cfg, args.block_recompute_layers)
    elif args.disable_recompute:
        cfg.model.recompute_granularity = None
        cfg.model.recompute_method = None
        cfg.model.recompute_num_layers = None
        cfg.model.recompute_modules = None

    if args.enable_cuda_graph_te:
        scope = None
        if args.cuda_graph_scope is not None:
            scope = [s.strip() for s in args.cuda_graph_scope.split(",") if s.strip()]
        enable_cuda_graph_te(cfg, warmup_steps=args.cuda_graph_warmup, scope=scope)

    if args.enable_vision_cuda_graph:
        cfg.model.vision_cuda_graph_impl = "transformer_engine"
        if args.vision_cuda_graph_scope is not None:
            cfg.model.vision_cuda_graph_scope = [
                s.strip() for s in args.vision_cuda_graph_scope.split(",") if s.strip()
            ]
        else:
            cfg.model.vision_cuda_graph_scope = []
        if args.max_vision_cuda_graph_seq_length is not None:
            cfg.model.max_vision_cuda_graph_seq_length = (
                args.max_vision_cuda_graph_seq_length
            )
        cfg.model.use_te_rng_tracker = True
        cfg.rng.te_rng_tracker = True

    if args.enable_full_iteration_graph:
        enable_full_iteration_graph(cfg)

    if args.moe_expert_rank_capacity_factor is not None:
        cfg.model.moe_expert_rank_capacity_factor = args.moe_expert_rank_capacity_factor
        cfg.model.moe_paged_stash = True
        cfg.model.use_transformer_engine_op_fuser = True
        cfg.model.moe_flex_dispatcher_backend = "hybridep"

    if args.enable_full_offload:
        enable_full_activation_offload(cfg)

    if args.enable_fine_grained_offload:
        enable_fine_grained_activation_offload(cfg)

    if args.enable_vision_activation_offload:
        cfg.model.vision_activation_offload = True
        if args.vision_activation_offload_num_layers is not None:
            cfg.model.vision_activation_offload_num_layers = (
                args.vision_activation_offload_num_layers
            )

    if args.enable_fp8:
        enable_fp8(cfg)

    if global_packing:
        if not hasattr(cfg.model, "dynamic_context_parallel"):
            raise ValueError("当前Core不支持DCP，请加载Megatron-LM-dcp-fsdp分支。")
        cfg.model.dynamic_context_parallel = args.dynamic_cp
        cfg.model.sequence_packing_scheduler = (
            "default_dynamic_cp" if args.dynamic_cp else "dp_balanced"
        )
        cfg.model.min_dynamic_context_parallel_size = args.min_dynamic_cp
        cfg.model.max_seqlen_per_dp_cp_rank = (
            args.max_seqlen_per_rank or args.seq_length // cp
        )
        cfg.model.calculate_per_token_loss = True
        cfg.model.cross_entropy_loss_fusion = False
        cfg.ddp.average_in_collective = False
        cfg.dist.use_decentralized_pg = False
        cfg.dataset.enable_in_batch_packing = False
        cfg.dataset.defer_in_batch_packing_to_step = False
        cfg.dataset.enable_global_batch_packing = True
        cfg.dataset.fold_alignment_padding = True
        cfg.dataset.pad_to_max_length = False
        cfg.dataset.dataloader_type = "single"
        if args.enable_fsdp and args.fsdp_sharding_strategy != "optim_grads":
            if not (
                args.fsdp_sharding_strategy == "optim_grads_params"
                and args.model_size == "27b"
                and args.dynamic_cp
                and args.enable_grad_overlap
                and (world_size, tp, pp, cp) == (16, 1, 1, 1)
            ):
                raise ValueError("Packed FSDP requires ZeRO-2 or the 16-device 27B TP1 Dynamic CP ZeRO-3 profile.")
            from megatron.core.datasets.data_schedule import SequencePackingPlan

            if not hasattr(SequencePackingPlan, "validate_pack_coverage") or not getattr(
                cfg.model, "supports_packed_vision_zero3", False
            ):
                raise RuntimeError("Rebuild with the packed ZeRO-3 Core and Bridge updates.")
            cfg.model.vision_dp_when_cp = False
        logger.info(
            "GLOBAL_PACKING_CONFIG logical_MBS=%s logical_GA=%s GBS=%s physical_MBS=1 dynamic_cp=%s",
            args.mbs,
            args.ga,
            gbs,
            args.dynamic_cp,
        )

    cfg.dist.use_megatron_fsdp = args.enable_fsdp
    cfg.ddp.use_megatron_fsdp = args.enable_fsdp
    if args.enable_fsdp:
        cfg.dist.use_megatron_fsdp = True
        cfg.ddp.use_megatron_fsdp = True
        cfg.ddp.average_in_collective = False
        cfg.checkpoint.ckpt_format = "fsdp_dtensor"
        cfg.ddp.data_parallel_sharding_strategy = args.fsdp_sharding_strategy
        cfg.ddp.expert_data_parallel_sharding_strategy = args.fsdp_sharding_strategy
        cfg.ddp.megatron_fsdp_version = 1
        cfg.ddp.megatron_fsdp_main_params_dtype = torch.float32
        cfg.ddp.megatron_fsdp_main_grads_dtype = torch.float32
        cfg.ddp.megatron_fsdp_grad_comm_dtype = torch.float32
        cfg.optimizer.use_distributed_optimizer = True
        # Full-model SFT requires all target weights; partial loading may leave randomly initialized parameters.
        if (
            args.pretrained_checkpoint
            and not args.resume_checkpoint
            and hasattr(cfg.checkpoint, "strict_fsdp_dtensor_load")
        ):
            cfg.checkpoint.strict_fsdp_dtensor_load = True
            # Initialize SFT from model weights without requiring RNG or optimizer state in converted checkpoints.
            cfg.checkpoint.load_rng = False
            cfg.checkpoint.load_optim = False
            cfg.checkpoint.save_rng = False
        logger.info(f"Megatron FSDP sharding strategy: {args.fsdp_sharding_strategy}")

    if args.enable_profiler:
        enable_pytorch_profiler(
            cfg,
            step_start=args.profile_step_start,
            step_end=args.profile_step_end,
            output_dir=cfg.logger.tensorboard_dir,
        )

    if args.enable_memory_snapshot:
        cfg.profiling.record_memory_history = True
        cfg.profiling.memory_snapshot_path = args.memory_snapshot_path
        cfg.profiling.profile_step_start = args.profile_step_start
        cfg.profiling.profile_step_end = args.profile_step_end
        cfg.profiling.profile_ranks = [0]

    if getattr(args, "tuned_varlen", False):
        if args.dynamic_cp and args.linear_cp_mode is None:
            # The recipe image provides GDN headwise CP for rows spanning multiple ranks.
            cfg.model.linear_cp_mode = "headwise"
        # These are native Core/Bridge options. Backend validation owns the
        # topology and packed-input contracts before distributed initialization.
        if not hasattr(cfg.model, "project_only_supervised_tokens") or not hasattr(cfg.dataset, "prepared_sample_cache_dir"):
            raise RuntimeError("This recipe requires the SAIL Core and Bridge varlen patches from its Dockerfile.")
        dense_tp2 = args.model_size == "27b" and (world_size, tp, pp, cp) == (16, 2, 1, 1)
        expert_ep16 = args.model_size == "35b_a3b" and (world_size, tp, pp, cp, args.ep, args.etp) == (16, 1, 1, 1, 16, 1)
        zero2 = args.enable_fsdp and args.fsdp_sharding_strategy == "optim_grads" and args.enable_grad_overlap
        cfg.dataset.dataloader_type = "single"
        cfg.model.calculate_per_token_loss = True
        cfg.ddp.average_in_collective = False
        cfg.model.project_only_supervised_tokens = tp == pp == cp == 1 and not cfg.model.mtp_num_layers
        cfg.ddp.megatron_fsdp_ordered_grad_reduce = bool(dense_tp2 and zero2 and args.dynamic_cp)
        if args.dynamic_cp and (tp == pp == 1 or dense_tp2) and not args.disable_cross_entropy_fusion and args.cross_entropy_fusion_impl:
            cfg.model.cross_entropy_loss_fusion = True
            cfg.model.cross_entropy_fusion_impl = args.cross_entropy_fusion_impl
        if args.prepared_sample_cache and schema_adapter is None:
            cfg.dataset.prepared_sample_cache_dir = args.prepared_sample_cache
        stage = (args.model_size == "4b" and (dp, tp, pp, cp) == (8, 1, 1, 1)) or (
            expert_ep16 and args.seq_length == 8192 and cfg.model.moe_token_dispatcher_type == "alltoall")
        if stage and args.dynamic_cp and zero2 and args.min_dynamic_cp == 1 and gbs == args.mbs * dp * args.ga:
            cfg.dataset.packing_logical_micro_batch_size = args.mbs
        logger.info("TUNED_VARLEN native model=%s logical_microbatch=%s supervised_head=%s ordered_grad_reduce=%s cache=%s",
                    args.model_size, cfg.dataset.packing_logical_micro_batch_size, cfg.model.project_only_supervised_tokens,
                    cfg.ddp.megatron_fsdp_ordered_grad_reduce, cfg.dataset.prepared_sample_cache_dir)

    mode = "sft" if args.pretrained_checkpoint else "pretrain"
    logger.info(
        f"Qwen3.5-VL {args.model_size} variable-length: mode={mode} data={data_jsonl} "
        f"schema={schema_adapter} seq={args.seq_length} mbs={args.mbs} gbs={gbs} "
        f"ga={gbs // (args.mbs * dp)} dp={dp} tp={tp} pp={pp} cp={cp} "
        f"packing={cfg.dataset.enable_in_batch_packing} "
        f"defer={cfg.dataset.defer_in_batch_packing_to_step} "
        f"checkpoint={args.pretrained_checkpoint}"
    )

    return cfg


# ---------------------------------------------------------------------------
# CLI parser
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    """Build the argument parser."""
    p = argparse.ArgumentParser(
        description="Qwen3.5-VL variable-length training (must use torchrun)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    p.add_argument("--tuned-varlen", action="store_true", help="Use the measured Qwen3.5 varlen SFT configuration")
    p.add_argument("--prepared-sample-cache", help="Local directory for native Qwen-VL training tensors (schema adapter: none)")

    # Parallelism
    p.add_argument("--tp", type=int, default=2, help="Tensor parallel size")
    p.add_argument("--pp", type=int, default=1, help="Pipeline parallel size")
    p.add_argument("--cp", type=int, default=1, help="Context parallel size")
    p.add_argument(
        "--vpp", type=int, default=None, help="Virtual Pipeline parallel size"
    )
    p.add_argument(
        "--enable-global-batch-packing", action="store_true", help="启用全局候选池装箱"
    )
    p.add_argument(
        "--dynamic-cp",
        action="store_true",
        help="启用每pack动态CP，同时启用global packing",
    )
    p.add_argument("--min-dynamic-cp", type=int, default=1)
    p.add_argument("--max-seqlen-per-rank", type=int, default=None)
    p.add_argument(
        "--resume-checkpoint", default=None, help="恢复完整训练状态，不是重新finetune"
    )
    p.add_argument(
        "--config-check", action="store_true", help="验证并输出配置，不启动训练"
    )
    p.add_argument(
        "--precision-audit",
        action="store_true",
        help="启用独立同一步梯度/Adam参考验收，不用于性能测量",
    )
    p.add_argument(
        "--precision-audit-fused",
        action="store_true",
        help="保留生产融合梯度累积并进行同一步参考验收",
    )
    p.add_argument(
        "--ep", type=int, default=None, help="Expert parallel size (MoE models only)"
    )
    p.add_argument(
        "--etp",
        type=int,
        default=None,
        help="Expert tensor parallel size (MoE models only)",
    )

    # Model / training
    p.add_argument(
        "--model-size",
        type=str,
        default="9b",
        choices=list(_RECIPE_MAP.keys()),
        help="Qwen3.5-VL model size",
    )
    p.add_argument("--seq-length", type=int, default=8192)
    p.add_argument("--mbs", type=int, default=4, help="Micro batch size")
    p.add_argument("--ga", type=int, default=1, help="Gradient accumulation steps")
    p.add_argument(
        "--gbs",
        type=int,
        default=None,
        help="Global batch size (default: mbs * dp * ga)",
    )
    p.add_argument("--train-iters", type=int, default=20)
    p.add_argument("--log-interval", type=int, default=1)
    p.add_argument(
        "--output-dir", default="./output", help="TensorBoard / checkpoint output root"
    )

    # Variable-length dataset
    ds = p.add_argument_group("variable-length dataset")
    ds.add_argument(
        "--data", default="/cpfs/datasets/cord-v2/json", help="Dataset directory"
    )
    ds.add_argument(
        "--data-jsonl",
        default=None,
        help="Override the JSONL file (default: <data>/train.jsonl)",
    )
    ds.add_argument(
        "--schema-adapter",
        default="cord_v2",
        help="HF schema adapter; 'none' for typed conversations",
    )
    ds.add_argument("--num-workers", type=int, default=2, help="DataLoader num_workers")
    ds.add_argument(
        "--pad-to-max-length",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Force or disable fixed-width in-batch packs after config validation.",
    )

    # Checkpoint
    ckpt = p.add_argument_group("checkpoint")
    ckpt.add_argument(
        "--pretrained-checkpoint",
        default=None,
        help="Megatron checkpoint for SFT finetune; omit to run pretrain from random init",
    )
    ckpt.add_argument(
        "--save-interval",
        type=int,
        default=0,
        help="Save a Megatron checkpoint every N steps; 0 disables saving",
    )

    # MoE configuration
    moe = p.add_argument_group("MoE configuration")
    moe.add_argument(
        "--moe-dispatcher-type",
        type=str,
        default="flex",
        choices=["alltoall", "allgather", "flex"],
        help="MoE token dispatcher type",
    )
    moe.add_argument(
        "--moe-dispatcher-backend",
        type=str,
        default="deepep",
        help="Backend for flex dispatcher (default: 'deepep')",
    )
    moe.add_argument(
        "--moe-grouped-gemm",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable/disable grouped GEMM for MoE",
    )
    moe.add_argument(
        "--moe-force-load-balancing",
        action="store_true",
        help="Force even token distribution across experts (recommended for benchmarking)",
    )
    moe.add_argument(
        "--moe-deepep-num-sms",
        type=int,
        default=None,
        help="Number of SMs for DeepEP communication kernels",
    )
    moe.add_argument(
        "--moe-shared-expert-overlap",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Overlap shared expert compute with dispatch A2A",
    )
    moe.add_argument(
        "--moe-permute-fusion",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Fuse token permutation ops during dispatch",
    )
    moe.add_argument(
        "--use-te-op-fuser",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable Transformer Engine operation fuser for advanced expert FFN fusions",
    )
    moe.add_argument(
        "--enable-deepep-autotune",
        action="store_true",
        help="Auto-tune DeepEP dispatch/combine chunk sizes at startup",
    )
    moe.add_argument(
        "--moe-expert-rank-capacity-factor",
        type=float,
        default=None,
        help="Expert rank capacity factor for static MoE buffer sizing",
    )

    # Advanced features
    feat = p.add_argument_group("advanced features")
    feat.add_argument("--enable-sp", action="store_true", help="Sequence Parallel")
    feat.add_argument(
        "--enable-tp-overlap",
        action="store_true",
        help="TP comm overlap (auto-enables SP)",
    )
    feat.add_argument(
        "--enable-grad-overlap",
        action="store_true",
        help="Overlap grad-reduce + param-gather",
    )
    feat.add_argument("--enable-full-recompute", action="store_true")
    feat.add_argument("--enable-recompute", action="store_true")
    recompute = feat.add_mutually_exclusive_group()
    recompute.add_argument(
        "--block-recompute-layers",
        type=int,
        metavar="N",
        help="Recompute the first N decoder layers on each pipeline stage.",
    )
    recompute.add_argument(
        "--disable-recompute", action="store_true",
        help="Disable the base recipe's decoder activation recomputation.",
    )
    feat.add_argument(
        "--enable-gdn-pregdr-fusion",
        action="store_true",
        help="Enable the fused pre-GDR GDN path (requires the causal-conv1d package).",
    )
    feat.add_argument(
        "--disable-causal-conv1d",
        action="store_true",
        help="Do not use the pip causal_conv1d backend even if the package is installed.",
    )
    feat.add_argument(
        "--enable-cuda-graph-te",
        action="store_true",
        help="CUDA graph TE scoped (auto-detects scope for MoE vs dense)",
    )
    feat.add_argument(
        "--enable-full-iteration-graph",
        action="store_true",
        help="Full iteration CUDA graph (entire fwd+bwd as one graph)",
    )
    feat.add_argument(
        "--cuda-graph-scope",
        type=str,
        default=None,
        help="Comma-separated CUDA graph scope modules (e.g. 'attn' for dense, "
        "'attn,moe_router,moe_preprocess' for MoE). Auto-detects if omitted.",
    )
    feat.add_argument(
        "--cuda-graph-warmup", type=int, default=3, help="CUDA graph warmup steps"
    )
    feat.add_argument(
        "--enable-vision-cuda-graph",
        action="store_true",
        help="Enable CUDA graph capture for the vision encoder (full-layer by default).",
    )
    feat.add_argument(
        "--vision-cuda-graph-scope",
        type=str,
        default=None,
        help="Comma-separated vision CUDA graph scope (default: full-layer). Examples: 'attn', 'attn,mlp'.",
    )
    feat.add_argument(
        "--max-vision-cuda-graph-seq-length",
        type=int,
        default=None,
        help="Max vision sequence length for CUDA graph padding (default: auto).",
    )
    feat.add_argument(
        "--enable-full-offload",
        action="store_true",
        help="Enable layer-level CPU activation offloading",
    )
    feat.add_argument(
        "--enable-fine-grained-offload",
        action="store_true",
        help="Enable TE module-level activation offloading",
    )
    feat.add_argument(
        "--enable-vision-activation-offload",
        action="store_true",
        help="Enable layer-level CPU activation offloading for the vision encoder",
    )
    feat.add_argument(
        "--vision-activation-offload-num-layers",
        type=int,
        default=None,
        help="Number of vision layers to offload (default: num_vision_layers - 1)",
    )
    feat.add_argument(
        "--linear-cp-mode",
        type=str,
        default=None,
        choices=[None, "chunkwise", "headwise", "legacy"],
        help="GDN CP strategy: chunkwise (FLA cp_context, no all-to-all), headwise (Ulysses), legacy (zigzag+a2a)",
    )
    feat.add_argument(
        "--cross-entropy-fusion-impl",
        type=str,
        choices=["native", "te"],
        default=None,
        help="Enable cross-entropy fusion with the selected 'native' or 'te' implementation, including CP>1. "
        "--disable-cross-entropy-fusion takes precedence. 'te' uses TransformerEngine's "
        "triton cross entropy, which keeps logits in bf16 and saves only the in-place "
        "softmaxed logits for backward instead of several fp32 logits-sized buffers.",
    )
    feat.add_argument(
        "--disable-cross-entropy-fusion",
        action="store_true",
        help="Force model.cross_entropy_loss_fusion=False for any CP size, "
        "even when --cross-entropy-fusion-impl is specified.",
    )
    feat.add_argument(
        "--enable-fp8", action="store_true", help="FP8 blockwise (Hopper+)"
    )
    feat.add_argument(
        "--enable-fsdp",
        action="store_true",
        help="Enable Megatron FSDP (fully sharded data parallel). "
        "Shards params, grads, and optimizer state across DP ranks for lower memory.",
    )
    feat.add_argument(
        "--fsdp-sharding-strategy",
        type=str,
        default="optim_grads_params",
        choices=["no_shard", "optim", "optim_grads", "optim_grads_params"],
        help="Megatron FSDP sharding strategy: optim=ZeRO-1, optim_grads=ZeRO-2, "
        "optim_grads_params=ZeRO-3.",
    )

    # Profiling (Megatron PyTorch profiler; model_prof/asys uses prof.sh instead)
    pr = p.add_argument_group("profiling")
    pr.add_argument("--enable-profiler", action="store_true")
    pr.add_argument(
        "--enable-memory-snapshot",
        action="store_true",
        help="Dump memory snapshot at profile_step_end",
    )
    pr.add_argument(
        "--memory-snapshot-path", type=str, default="/tmp/mem_snapshot.pickle"
    )
    pr.add_argument("--profile-step-start", type=int, default=5)
    pr.add_argument("--profile-step-end", type=int, default=6)

    return p


def _apply_hydra_overrides(args: argparse.Namespace, overrides: list[str]) -> None:
    """Apply Hydra-style key=value overrides to an argparse Namespace.

    Keys must match argparse dest names (e.g. ``seq_length``, ``mbs``).
    Values are coerced to the type of the current default.
    """
    for override in overrides:
        if "=" not in override:
            raise argparse.ArgumentError(
                None, f"Invalid override (expected key=value): {override}"
            )
        key, value = override.split("=", 1)
        if not hasattr(args, key):
            raise argparse.ArgumentError(None, f"Unknown config key: {key}")
        current = getattr(args, key)

        if isinstance(current, list):
            if value.startswith("[") and value.endswith("]"):
                setattr(
                    args,
                    key,
                    [v.strip().strip('"').strip("'") for v in value[1:-1].split(",")],
                )
            else:
                setattr(args, key, list(current) + [value])
        elif isinstance(current, bool):
            setattr(args, key, value.lower() in ("true", "1", "yes"))
        elif isinstance(current, int):
            setattr(args, key, int(value))
        elif isinstance(current, float):
            setattr(args, key, float(value))
        elif current is None:
            v_lower = value.lower()
            if v_lower in ("true", "false", "yes", "no"):
                setattr(args, key, v_lower in ("true", "1", "yes"))
            else:
                try:
                    if "." in value:
                        setattr(args, key, float(value))
                    else:
                        setattr(args, key, int(value))
                except ValueError:
                    setattr(args, key, value)
        else:
            setattr(args, key, type(current)(value))


def main() -> None:
    """Entry point for variable-length pretrain / SFT."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        force=True,
    )
    parser = _build_parser()
    args, cli_overrides = parser.parse_known_args()
    if cli_overrides:
        _apply_hydra_overrides(args, cli_overrides)
    if args.disable_causal_conv1d:
        os.environ["DISABLE_CAUSAL_CONV1D"] = "1"
    cfg = build_config(args)
    import megatron.bridge
    import megatron.core

    if int(os.environ.get("RANK", "0")) == 0:
        logger.info(
            "TRAIN_SOURCE core=%s bridge=%s entry=%s",
            megatron.core.__file__,
            megatron.bridge.__file__,
            __file__,
        )
        logger.info(
            "RESOLVED_ARGS %s",
            json.dumps(vars(args), ensure_ascii=False, sort_keys=True),
        )
        manifest = {"args": vars(args), "sources": {}}
        for name, source in {
            "core": megatron.core.__file__,
            "bridge": megatron.bridge.__file__,
            "recipes": __file__,
        }.items():
            directory = str(Path(source).resolve().parent)
            info = {"import_path": source}
            for key, command in {
                "commit": ["rev-parse", "HEAD"],
                "branch": ["branch", "--show-current"],
                "status": ["status", "--short"],
                "diff_stat": ["diff", "--stat"],
            }.items():
                output = subprocess.run(
                    ["git", "-C", directory, *command], capture_output=True, text=True
                )
                info[key] = (
                    output.stdout.strip() if output.returncode == 0 else "非Git源码安装"
                )
            manifest["sources"][name] = info
        logger.info(
            "SOURCE_MANIFEST %s", json.dumps(manifest["sources"], ensure_ascii=False)
        )
        if not args.config_check:
            output_dir = Path(args.output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            (output_dir / "run_manifest.json").write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
            )
    if args.config_check:
        from megatron.bridge.training.config import runtime_config_update

        runtime_config_update(cfg)
        effective = {
            "model": args.model_size, "tp": cfg.model.tensor_model_parallel_size,
            "pp": cfg.model.pipeline_model_parallel_size, "cp": cfg.model.context_parallel_size,
            "ep": cfg.model.expert_model_parallel_size, "sp": cfg.model.sequence_parallel,
            "dynamic_cp": getattr(cfg.model, "dynamic_context_parallel", False),
            "capacity": getattr(cfg.model, "max_seqlen_per_dp_cp_rank", None),
            "gbs": cfg.train.global_batch_size, "physical_mbs": cfg.train.micro_batch_size,
            "sampler": cfg.dataset.dataloader_type, "num_workers": cfg.dataset.num_workers,
            "per_token_loss": cfg.model.calculate_per_token_loss,
            "average_in_collective": cfg.ddp.average_in_collective,
            "fused_ce": cfg.model.cross_entropy_fusion_impl if cfg.model.cross_entropy_loss_fusion else None,
            "zero": cfg.ddp.data_parallel_sharding_strategy, "overlap": cfg.ddp.overlap_grad_reduce,
            "recompute_layers": cfg.model.recompute_num_layers,
        }
        logger.info("VARLEN_CONFIG_CHECK_OK model=%s %s", args.model_size, json.dumps(effective, sort_keys=True))
        return
    callbacks = [MyStepCallback(args.pad_to_max_length, metrics_dir=args.output_dir)]
    forward_step = vlm_step
    if args.precision_audit or args.precision_audit_fused:
        if not (args.dynamic_cp or args.enable_global_batch_packing):
            raise ValueError(
                "同一步参考验收当前要求global packing，以记录精确的pack样本ID。"
            )
        import sys

        # 审计工具属于Bridge测试代码，不参与默认生产路径或Core的tests包。
        sys.path.insert(0, str(Path(megatron.bridge.__file__).resolve().parents[3]))
        from tests.functional_tests.test_groups.training.test_global_batch_packing import (
            make_precision_validator,
        )

        validator = make_precision_validator(
            os.path.join(args.output_dir, "precision_reference")
        )
        if not args.precision_audit_fused:
            cfg.model.gradient_accumulation_fusion = False
        cfg.ddp.overlap_param_gather = False
        cfg.optimizer.overlap_param_gather = False
        cfg.model.register_pre_wrap_hook(validator.pre_wrap)
        callbacks.append(validator)
        forward_step = validator.forward_step
    if args.pretrained_checkpoint and not args.resume_checkpoint:
        finetune(config=cfg, forward_step_func=forward_step, callbacks=callbacks)
    else:
        pretrain(cfg, forward_step, callbacks=callbacks)


if __name__ == "__main__":
    main()
