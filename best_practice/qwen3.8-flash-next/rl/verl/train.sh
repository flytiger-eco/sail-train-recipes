#!/usr/bin/env bash
# Use one fresh container per allocated node.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
die() { echo "$*" >&2; exit 2; }
[[ $# == 0 || ( $# == 1 && $1 == --dry-run ) ]] || die "Usage: bash train.sh [--dry-run]"

board=${BOARD:-810e}
band=${BAND:-32k}
case "$board" in
    810e) cards=16; sp=8; ple=0 ;;
    m890p) cards=8; sp=8; ple=1 ;;
    *) die "BOARD must be 810e or m890p" ;;
esac
nodes=1
response=4096
kv=3
if [[ -n ${PAIR_ROLE:-} ]]; then
    [[ $board == m890p && $PAIR_ROLE =~ ^(head|worker)$ ]] || die "Expected BOARD=m890p and PAIR_ROLE=head or worker"
    nodes=2; ple=0
    BATCH=${BATCH:-16}
    [[ $BATCH == 16 ]] || die "M890P two-node runs use BATCH=16"
fi
case "$band" in
    32k)
        context=32768; prompt=28600; batch=${BATCH:-16}
        [[ $batch == 2 || $batch == 16 ]] || die "32k requires BATCH=2 or 16"
        sequences=16; agents=8; bucket=256
        sampling=(algorithm.norm_adv_by_std_in_grpo=True data.shuffle=True data.seed=42 trainer.total_epochs=1)
        ;;
    64k)
        context=65536; sequences=8
        if [[ $nodes == 2 ]]; then
            prompt=61380; batch=16; agents=8; bucket=256
            sampling=(algorithm.norm_adv_by_std_in_grpo=True data.shuffle=True data.seed=42 trainer.total_epochs=1)
        else
            prompt=61440; batch=${BATCH:-2}; agents=2; bucket=1024
            [[ $batch == 2 ]] || die "Single-node 64k requires BATCH=2"
            sampling=(algorithm.norm_adv_by_std_in_grpo=False data.shuffle=False)
        fi
        ;;
    128k|256k)
        [[ $nodes == 2 ]] || die "Long contexts require two M890P nodes in this recipe"
        batch=16; response=8192; bucket=256; agents=8
        if [[ $band == 128k ]]; then
            context=131072; prompt=122800; kv=6; sequences=4
        else
            context=262144; prompt=253900; kv=10; sequences=2
        fi
        sampling=(algorithm.norm_adv_by_std_in_grpo=True data.shuffle=True data.seed=42 trainer.total_epochs=1)
        ;;
    *) die "BAND must be 32k, 64k, 128k or 256k" ;;
esac
steps=${STEPS:-5}
[[ $steps =~ ^[1-9][0-9]*$ ]] || die "STEPS must be a positive integer"
model=${HF_MODEL_PATH:-/workspace/models/Qwen3.8-Flash-Next-F0}
data=${DATA_DIR:-/workspace/data}/ready/$band
output=${OUTPUT_DIR:-/workspace/output}
run="golongrl-$board-$band-$(date -u +%Y%m%d-%H%M%S)-$$"
layers=/opt/verl-ppu/installed-layers
if [[ -f $layers ]]; then
    installed=$(cat "$layers")
elif [[ ${1:-} == --dry-run ]]; then
    installed=${DRY_RUN_LAYERS:-support}
else
    die "Missing recipe image. Build dockers/Dockerfile.Qwen38VerlGoLongRL first."
fi
grep -qw support <<<"$installed" || die "Missing basic support"
memory=0; qsa=0; operators=0
if grep -qw memory <<<"$installed"; then memory=1; fi
if grep -qw qsa <<<"$installed"; then qsa=1; fi
if grep -qw operators <<<"$installed"; then operators=1; fi
if [[ $memory == 0 ]]; then ple=0; fi
# The upstream 32K layout exhausts M890P memory before the first AdamW step.
native_adam=0
if [[ $nodes == 2 ]]; then
    # Frozen CPU PLE remains opt-in and requires patch 02 (validated below).
    sp=${M890_SP:-8}
    if [[ $memory == 0 ]]; then native_adam=1; fi
    if [[ $band == 32k || $band == 64k ]]; then sp=${M890_SP:-4}; fi
    [[ $sp == 8 || ( $sp == 4 && ( $band == 32k || $band == 64k ) ) || ( $sp == 2 && $band == 32k ) ]] || die "Unsupported SP for $band"
    # Keep the communication settings aligned across the two Ray nodes.
    export CUDA_DEVICE_MAX_CONNECTIONS=1 TORCH_NCCL_BLOCKING_WAIT=1
    M890_ROLLOUT=${M890_ROLLOUT:-standard}
    case "$M890_ROLLOUT" in
        standard) ;;
        wide)
            case "$band" in
                64k)  kv=14; sequences=16 ;;
                128k) kv=24; sequences=12 ;;
                256k) kv=28; sequences=8 ;;
            esac
            ;;
        *) die "M890_ROLLOUT must be standard or wide" ;;
    esac
    CHANNELS=${CHANNELS:-4}
    if [[ $CHANNELS != default ]]; then
        [[ $CHANNELS =~ ^(2|4|8)$ ]] || die "CHANNELS must be default, 2, 4 or 8"
        export PCCL_MAX_NCHANNELS=$CHANNELS PCCL_MAX_P2P_NCHANNELS=$CHANNELS
    fi
    run=${PAIR_RUN_ID:-pair-dry-run}
    [[ $run =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]{1,79}$ ]] || die "Invalid PAIR_RUN_ID"
elif [[ $board == m890p && $band == 32k ]]; then
    if [[ $memory == 0 ]]; then
        [[ ${M890_SP:-8} == 8 ]] || die "Single-node 32K without 02 requires M890_SP=8"
        sp=8
        native_adam=1
    else
        sp=${M890_SP:-4}
        [[ $sp == 4 || $sp == 8 ]] || die "M890_SP must be 4 or 8"
    fi
fi
actor_tokens=$((context / sp))
if [[ -n ${M890_ACTOR_TOKENS:-} ]]; then
    [[ $nodes == 2 && $band == 32k && $sp == 4 ]] ||
        die "M890_ACTOR_TOKENS is for two-node M890P 32K SP4 runs"
    case "$M890_ACTOR_TOKENS" in
        8192|14336|16384) ;;
        *) die "M890_ACTOR_TOKENS must be 8192, 14336 or 16384" ;;
    esac
    actor_tokens=$M890_ACTOR_TOKENS
fi
export VEOMNI_PPU_FROZEN_PLE_CPU=${PLE_CPU:-$ple}
[[ $VEOMNI_PPU_FROZEN_PLE_CPU =~ ^[01]$ ]] || die "PLE_CPU must be 0 or 1"
if [[ $VEOMNI_PPU_FROZEN_PLE_CPU == 1 && ( $memory == 0 || $board != m890p ) ]]; then
    die "CPU PLE requires the memory patch and the experimental m890p layout"
fi
[[ ${DEEPEP:-0} == 0 && ${VEOMNI_PPU_DEEPEP:-0} == 0 ]] || die "The pinned VeOmni backend has no DeepEP option. Use native EP8."
export VEOMNI_PPU_QSA_SELECTED_GQA=$qsa
export VEOMNI_PPU_HC_RMS=$operators VEOMNI_PPU_HC_INJECT=$operators
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} PCCL_MNNVL_ENABLE=0 PYTORCH_ENABLE_PPU_ELEMENTWISE_OPT=0
export VERL_PPU_SWAP_ADAMW=$memory VERL_PPU_LAZY_MOMENTS=$memory VERL_PPU_RESIDENT_DENSE=$memory
export VERL_PPU_BIND_LAYOUT=off
export BIND_CPU=${BIND_CPU:-auto}
case "$BIND_CPU" in auto|0|1) ;; *) die "BIND_CPU must be auto, 0 or 1" ;; esac
if [[ $operators == 0 ]]; then
    [[ $BIND_CPU != 1 ]] || die "BIND_CPU=1 requires WITH_OPERATORS=1 (patch 04)"
    export BIND_CPU=0
fi
export SP=$sp NNODES=$nodes NGPUS_PER_NODE=$cards EP=8 ENGRAM_TP=8
export NUM_WARMUP_BATCHES=0 SAVE_FREQ=-1 HDFS_ROOT=/workspace DATA_ROOT=/workspace
export GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-eth0} NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-eth0}
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTHONPATH=/opt/verl${PYTHONPATH:+:$PYTHONPATH}

args=(
    "actor_rollout_ref.model.path=$model"
    "data.train_files=$data/train.parquet" "data.val_files=$data/val.parquet"
    "reward.custom_reward_function.path=$here/reward.py"
    algorithm.adv_estimator=grpo "${sampling[@]}" data.dataloader_num_workers=2
    +data.apply_chat_template_kwargs.reasoning_effort=low
    data.train_batch_size="$batch" actor_rollout_ref.actor.ppo_mini_batch_size="$batch"
    data.max_prompt_length="$prompt" data.max_response_length="$response"
    data.filter_overlong_prompts=True data.filter_overlong_prompts_workers=2
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu="$actor_tokens"
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu="$context"
    actor_rollout_ref.rollout.max_model_len="$context" actor_rollout_ref.rollout.n=8
    actor_rollout_ref.rollout.tensor_model_parallel_size=8
    actor_rollout_ref.rollout.quantization.moe=null actor_rollout_ref.rollout.quantization.linear=null
    actor_rollout_ref.rollout.dtype=bfloat16 +actor_rollout_ref.rollout.engine_kwargs.vllm.moe_backend=ppu_deep_gemm
    actor_rollout_ref.rollout.gpu_memory_utilization=0.49
    actor_rollout_ref.rollout.max_num_seqs="$sequences" actor_rollout_ref.rollout.max_num_batched_tokens=2048
    actor_rollout_ref.rollout.enforce_eager=True actor_rollout_ref.rollout.enable_chunked_prefill=True
    actor_rollout_ref.rollout.agent.num_workers="$agents"
    actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes="$bucket"
    +actor_rollout_ref.rollout.engine_kwargs.vllm.kv_cache_memory_bytes="$((kv * 1073741824))"
    '+actor_rollout_ref.rollout.engine_kwargs.vllm.engram_config={cpu_offload:false}'
    skip.rollout_tq.enable=false trainer.total_training_steps="$steps" trainer.save_freq=-1 trainer.test_freq=-1
    trainer.log_val_generations=0 trainer.project_name=golongrl trainer.experiment_name="$run"
    trainer.resume_mode=disable "trainer.default_local_dir=$output/$run/checkpoints" 'trainer.logger=[console]'
)
if [[ $native_adam == 1 || $memory == 1 ]]; then
    export PYTORCH_ALLOC_CONF=expandable_segments:True,pinned_max_round_threshold_mb:1,pinned_max_cached_size_mb:16
    export PYTORCH_CUDA_ALLOC_CONF="$PYTORCH_ALLOC_CONF"
fi
if [[ $native_adam == 1 ]]; then
    # Keep the sharded actor on device. VeOmni batches CPU Adam states internally.
    args+=(
        actor_rollout_ref.actor.veomni.param_offload=False
        actor_rollout_ref.actor.veomni.forward_prefetch=False
        actor_rollout_ref.actor.veomni.optimizer_offload=False
        actor_rollout_ref.actor.veomni.activation_offload_host_cache_limit_gb=0.25
        '+actor_rollout_ref.actor.optim.override_optimizer_config.optimizer_config={_target_:veomni.arguments.arguments_types.OptimizerConfig,state_offload:cpu,state_offload_device_memory_fraction:0.45,state_offload_pin_memory:true}'
    )
elif [[ $memory == 1 ]]; then
    export TORCHINDUCTOR_COMPILE_THREADS=1 MAX_JOBS=2
    export MALLOC_ARENA_MAX=2 MALLOC_TRIM_THRESHOLD_=131072
    export VERL_PPU_SWAP_FRACTION=0.14 VERL_PPU_SWAP_FILE_MIB=16384 VERL_PPU_SWAP_SCRATCH=/swap
    args+=(
        actor_rollout_ref.actor.veomni.optimizer_offload=False
        +actor_rollout_ref.actor.optim.override_optimizer_config.fused=true
        actor_rollout_ref.actor.veomni.param_offload=False
        actor_rollout_ref.actor.veomni.forward_prefetch=False
        actor_rollout_ref.actor.veomni.activation_offload_host_cache_limit_gb=0.25
    )
fi
if [[ $nodes == 2 ]]; then
    export TORCHINDUCTOR_COMPILE_THREADS=1 MAX_JOBS=2
    export MALLOC_ARENA_MAX=2 MALLOC_TRIM_THRESHOLD_=131072
    if [[ $band == 32k ]]; then
        # Keep the actor budget sweep on the same FSDP2 and vLLM layout.
        args+=(actor_rollout_ref.actor.veomni.enable_full_shard=True
               actor_rollout_ref.rollout.data_parallel_size=1
               actor_rollout_ref.rollout.expert_parallel_size=1
               actor_rollout_ref.rollout.enable_prefix_caching=True)
    fi
    [[ ${RECOMPUTE:-True} =~ ^(True|False)$ && ${ACT_OFFLOAD:-True} =~ ^(True|False)$ ]] || die "Expected True or False"
    args+=("actor_rollout_ref.model.enable_gradient_checkpointing=${RECOMPUTE:-True}"
           "actor_rollout_ref.actor.veomni.enable_async_activation_offload=${ACT_OFFLOAD:-True}")
    printf 'NNODES=2 PAIR_ROLE=%s CHANNELS=%s M890_ROLLOUT=%s CUDA_DEVICE_MAX_CONNECTIONS=%s TORCH_NCCL_BLOCKING_WAIT=%s\n' \
        "$PAIR_ROLE" "$CHANNELS" "$M890_ROLLOUT" "$CUDA_DEVICE_MAX_CONNECTIONS" "$TORCH_NCCL_BLOCKING_WAIT"
fi
printf 'BOARD=%s BAND=%s CARDS=%s SP=%s EP=8 PLE=8 PLE_CPU=%s MEMORY=%s QSA=%s OPERATORS=%s DEEPEP=0 BIND_CPU=%s\n' \
    "$board" "$band" "$cards" "$sp" "$VEOMNI_PPU_FROZEN_PLE_CPU" "$memory" "$VEOMNI_PPU_QSA_SELECTED_GQA" "$operators" "$BIND_CPU"
if [[ ${1:-} == --dry-run ]]; then
    printf '%s\n' "${args[@]}"
    exit 0
fi

[[ -z ${RAY_ADDRESS:-} ]] || die "Use a fresh container with its own Ray head"
[[ -s $data/train.parquet && -s $data/val.parquet ]] || die "Run prepare_data.sh for $band"
HF_MODEL_PATH="$model" bash "$here/prepare_weights.sh"
if [[ $nodes == 2 ]]; then
    python3 - "$data/train.parquet" "$steps" "$batch" <<'PYDATA'
import sys
import pyarrow.parquet as pq

available = pq.ParquetFile(sys.argv[1]).metadata.num_rows
required = int(sys.argv[2]) * int(sys.argv[3])
if available < required:
    sys.exit(f"Need {required} input rows but found {available}. Prepare a full band in a fresh DATA_DIR.")
PYDATA
    # Shares the validated training arguments and exports above.
    source "$here/m890_pair.sh"
    exit 0
fi
mkdir -p "$output"
mkdir "$output/$run"
exec > >(tee "$output/$run/trainer.log") 2>&1
layout=$(python3 "$here/preflight.py" "$board" "$memory" "$operators")
export VERL_PPU_BIND_LAYOUT="$layout"
echo "CPU layout=$layout, logs=$output/$run"
cd /opt/verl
TRAIN_HEAD_IP=$(hostname -i | awk '{print $1}')
export TRAIN_HEAD_IP VLLM_HOST_IP="$TRAIN_HEAD_IP" RAY_AUTH_MODE=token
ray get-auth-token --generate >/dev/null
ray start --head --node-ip-address="$TRAIN_HEAD_IP" --port=40979 --include-dashboard=false \
    --num-gpus="$cards" --num-cpus=144 --object-store-memory=34359738368
export RAY_ADDRESS="$TRAIN_HEAD_IP:40979"
python3 - <<'PY'
import os
import ray

ray.init(address=os.environ["RAY_ADDRESS"])
nodes = [n for n in ray.nodes() if n["Alive"]]
if len(nodes) != 1 or nodes[0]["NodeManagerAddress"] != os.environ["TRAIN_HEAD_IP"] or (
    nodes[0]["Resources"].get("GPU") != int(os.environ["NGPUS_PER_NODE"])
):
    raise RuntimeError("Expected one isolated Ray node with the selected accelerator count")
ray.shutdown()
PY
exec bash examples/grpo_trainer/run_qwen3_8_flash_next_veomni.sh "${args[@]}"
