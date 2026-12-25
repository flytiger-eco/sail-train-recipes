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
# M890P: run once per host with a common NNODES, MASTER_ADDR and RUN_ID.
# Set NODE_RANK=0 on the head, then 1 through NNODES-1 on the workers.
nodes=${NNODES:-1}
rank=${NODE_RANK:-}
master=${MASTER_ADDR:-}
port=${MASTER_PORT:-40979}
self=${NODE_IP:-}
# Keep the original two-host commands usable during migration.
if [[ -n ${PAIR_ROLE:-} ]]; then
    [[ -z ${NNODES:-} && -z $rank ]] || die "Use either NNODES/NODE_RANK or PAIR_ROLE"
    nodes=2; master=${HEAD_IP:-}; port=${PAIR_PORT:-40979}; RUN_ID=${PAIR_RUN_ID:-}
    case "$PAIR_ROLE" in
        head) rank=0; self=$master ;;
        worker) rank=1; self=${WORKER_IP:-} ;;
        *) die "PAIR_ROLE must be head or worker" ;;
    esac
    if [[ ${1:-} != --dry-run ]]; then
        [[ -n $master && -n ${WORKER_IP:-} && $master != "$WORKER_IP" ]] || die "Expected two distinct node addresses"
    fi
fi
[[ $nodes =~ ^[1-9][0-9]{0,2}$ ]] || die "Invalid NNODES"
if (( nodes > 1 )); then
    [[ $board == m890p ]] || die "Multi-node profiles require BOARD=m890p"
    [[ -n $rank ]] || die "Set NODE_RANK on every node"
    [[ $port =~ ^[1-9][0-9]{3,4}$ && $port -le 65527 ]] || die "Invalid MASTER_PORT (Ray uses the next eight ports too)"
    # F0 splits 2560 / ((3 - 1) * 8) columns across the PLE FSDP dimension.
    (( 160 % nodes == 0 )) || die "With PLE8, NNODES must divide the 160 columns per F0 embedding head"
    ple=0
    BATCH=${BATCH:-16}
    [[ $BATCH =~ ^[1-9][0-9]{0,7}$ && $BATCH -ge 16 ]] || die "Multi-node full bands require BATCH >= 16"
else
    rank=${rank:-0}; port=40979
fi
[[ $rank =~ ^(0|[1-9][0-9]{0,2})$ && $rank -lt $nodes ]] || die "NODE_RANK must be in [0, NNODES)"
# Ray and the training process group must not compete for the same port.
unset MASTER_ADDR MASTER_PORT NODE_RANK
response=4096
kv=3
case "$band" in
    32k)
        context=32768; prompt=28600; batch=${BATCH:-16}
        [[ $nodes -gt 1 || $batch == 2 || $batch == 16 ]] || die "Single-node 32k requires BATCH=2 or 16"
        sequences=16; agents=8; bucket=256
        sampling=(algorithm.norm_adv_by_std_in_grpo=True data.shuffle=True data.seed=42 trainer.total_epochs=1)
        ;;
    64k)
        context=65536; sequences=8
        if (( nodes > 1 )); then
            prompt=61380; batch=$BATCH; agents=8; bucket=256
            sampling=(algorithm.norm_adv_by_std_in_grpo=True data.shuffle=True data.seed=42 trainer.total_epochs=1)
        else
            prompt=61440; batch=${BATCH:-2}; agents=2; bucket=1024
            [[ $batch == 2 ]] || die "Single-node 64k requires BATCH=2"
            sampling=(algorithm.norm_adv_by_std_in_grpo=False data.shuffle=False)
        fi
        ;;
    128k|256k)
        (( nodes > 1 )) || die "Long contexts require multiple M890P nodes in this recipe"
        batch=$BATCH; response=8192; bucket=256; agents=8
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
if (( nodes > 1 )); then
    # Frozen CPU PLE remains opt-in and requires patch 02 (validated below).
    sp=${M890_SP:-8}
    if [[ $memory == 0 ]]; then native_adam=1; fi
    if [[ $band == 32k || $band == 64k ]]; then sp=${M890_SP:-4}; fi
    [[ $sp == 8 || ( $sp == 4 && ( $band == 32k || $band == 64k ) ) || ( $sp == 2 && $band == 32k ) ]] || die "Unsupported SP for $band"
    # Keep the communication settings aligned across Ray nodes.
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
    if [[ ${1:-} != --dry-run ]]; then
        [[ -n $master && -n ${RUN_ID:-} ]] || die "Set MASTER_ADDR and a fresh shared RUN_ID on every node"
    fi
    run=${RUN_ID:-multi-dry-run}
    [[ $run =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]{1,79}$ ]] || die "Invalid RUN_ID"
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
dp=$((cards * nodes / sp))
samples=8
(( batch * samples % dp == 0 )) || die "BATCH=$batch x $samples responses must divide evenly across DP=$dp"
actor_tokens=$((context / sp))
if [[ -n ${M890_ACTOR_TOKENS:-} ]]; then
    [[ $nodes -gt 1 && $band == 32k && $sp == 4 ]] ||
        die "M890_ACTOR_TOKENS is for multi-node M890P 32K SP4 runs"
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
    actor_rollout_ref.rollout.max_model_len="$context" actor_rollout_ref.rollout.n="$samples"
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
if (( nodes > 1 )); then
    export TORCHINDUCTOR_COMPILE_THREADS=1 MAX_JOBS=2
    export MALLOC_ARENA_MAX=2 MALLOC_TRIM_THRESHOLD_=131072
    if (( memory && qsa && operators )); then
        # Back up the frozen F0 tables during vLLM sleep to avoid rereading the shards on wake.
        args+=('+actor_rollout_ref.rollout.engine_kwargs.vllm.sleep_preserve_parameter_names=["*.ngram_embedding.*"]')
    fi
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
    printf 'NNODES=%s NODE_RANK=%s DP=%s CHANNELS=%s M890_ROLLOUT=%s CUDA_DEVICE_MAX_CONNECTIONS=%s TORCH_NCCL_BLOCKING_WAIT=%s\n' \
        "$nodes" "$rank" "$dp" "$CHANNELS" "$M890_ROLLOUT" "$CUDA_DEVICE_MAX_CONNECTIONS" "$TORCH_NCCL_BLOCKING_WAIT"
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
if (( nodes > 1 )); then
    python3 - "$data/train.parquet" "$steps" "$batch" <<'PYDATA'
import sys
import pyarrow.parquet as pq

available = pq.ParquetFile(sys.argv[1]).metadata.num_rows
required = int(sys.argv[2]) * int(sys.argv[3])
if available < required:
    sys.exit(f"Need {required} input rows but found {available}. Prepare a full band in a fresh DATA_DIR.")
PYDATA
fi

# Each host publishes its own state in the shared run directory.
job="$output/$run"
if (( nodes > 1 )); then
    mkdir -p "$job"
    logdir="$job/node-$rank"
    mkdir "$logdir" || die "Duplicate NODE_RANK or reused RUN_ID"
    head="$job/node-0"
    finish_node() {
        local rc=$? i deadline
        trap - EXIT
        if (( rank == 0 )); then
            # Keep Ray alive until the workers have observed the trainer exit.
            printf '%s\n' "$rc" >"$head/done.tmp"
            mv "$head/done.tmp" "$head/done"
            deadline=$((SECONDS + 120))
            for ((i=1; i<nodes && rc==0; i++)); do
                while [[ ! -s $job/node-$i/finished && $SECONDS -lt $deadline ]]; do sleep 1; done
                if [[ ! -s $job/node-$i/finished ]] || ! grep -qx 0 "$job/node-$i/finished"; then
                    echo "Worker $i shutdown failed or unconfirmed. See $job/node-$i/trainer.log" >&2
                    rc=1
                fi
            done
            rm -f "$job/ray-token"
        fi
        printf '%s\n' "$rc" >"$logdir/finish.tmp"
        mv "$logdir/finish.tmp" "$logdir/finished"
        exit "$rc"
    }
    trap finish_node EXIT
    trap 'exit 130' HUP INT TERM
else
    mkdir -p "$output"
    mkdir "$job"
    logdir=$job
    self=${self:-$(hostname -i | awk '{print $1}')}
fi
exec > >(tee "$logdir/trainer.log") 2>&1

# Check the local allocation before starting Ray and select the patch 04 CPU layout.
check_allocation() {
    python3 - "$board" "$memory" "$1" <<'PYCHECK'
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time


def check_idle(snapshot, board):
    model, count = {"810e": ("PPU-ZW810E", 16), "m890p": ("ZW-M890P", 8)}[board]
    if "no running processes found" not in snapshot.lower():
        raise SystemExit("Cannot confirm that all devices are idle")
    for card in range(count):
        match = re.search(
            rf"\|\s*{card}\s+{model}[^\n]*\n[^\n]*?\|\s*(\d+)MiB /[^\n]*?\|\s*(\d+)%",
            snapshot,
        )
        if not match or int(match[1]) >= 128 or int(match[2]) != 0:
            raise SystemExit(f"Device {card} is busy, not visible or does not match {model}")


def topology_matches(board):
    count, physical = {"810e": (16, 96), "m890p": (8, 128)}[board]
    high, low = ("48-95,144-191", "0-47,96-143") if board == "810e" else ("64-127,192-255", "0-63,128-191")
    topo = subprocess.check_output(["ppu-smi", "topo", "-m"], text=True, timeout=20)
    rows = [line.split() for line in topo.splitlines()]
    for card in range(count):
        expected = high if card % 8 < 4 else low
        if not any(len(row) > 3 and row[0] == f"PPU{card}" and row[-3] == expected for row in rows):
            return False
    if not set(range(physical * 2)) <= os.sched_getaffinity(0):
        return False
    for core in range(physical):
        root = Path(f"/sys/devices/system/cpu/cpu{core}")
        siblings = (root / "topology/thread_siblings_list").read_text().strip()
        if siblings != f"{core},{core + physical}":
            return False
        if board == "m890p":
            start = core // 8 * 8
            shared = (root / "cache/index3/shared_cpu_list").read_text().strip()
            if shared != f"{start}-{start + 7},{start + 128}-{start + 135}":
                return False
    return True


def check_host(board, memory):
    layout = "off"
    if memory:
        scratch = Path("/swap")
        if not os.path.ismount(scratch) or not os.access(scratch, os.W_OK):
            raise SystemExit("Mount a writable local SSD at /swap")
        if shutil.disk_usage(scratch).free < 2**40:
            raise SystemExit("Reserve at least 1 TiB on the swap SSD")
        available = next(
            s for s in Path("/proc/meminfo").read_text().splitlines() if s.startswith("MemAvailable:")
        )
        if int(available.split()[1]) < {"810e": 1_350_000_000, "m890p": 1_800_000_000}[board]:
            raise SystemExit("Insufficient available host memory for optimizer staging")
    bind = os.environ["BIND_CPU"]
    if bind != "0":
        try:
            matches = topology_matches(board)
        except (OSError, subprocess.SubprocessError):
            matches = False
        if matches:
            layout = board
        elif bind == "1":
            raise SystemExit("Unsupported CPU topology or CPU allocation")
        else:
            print("Topology differs from reference. Leaving CPU affinity unchanged.", file=sys.stderr)
    for attempt in range(3):
        if attempt:
            time.sleep(15)
        check_idle(subprocess.check_output(["ppu-smi"], text=True, timeout=20), board)
    return layout


if __name__ == "__main__":
    if sys.argv[3] == "idle":
        check_idle(subprocess.check_output(["ppu-smi"], text=True, timeout=20), sys.argv[1])
    else:
        print(check_host(sys.argv[1], sys.argv[2] == "1"))
PYCHECK
}
layout=$(check_allocation setup)
export VERL_PPU_BIND_LAYOUT="$layout" RAY_AUTH_MODE=token
echo "CPU layout=$layout, logs=$logdir"

# Establish cluster membership before starting a Ray service. Only rank 0 starts the trainer.
if (( nodes > 1 )); then
    if [[ -z $self ]]; then
        if (( rank == 0 )); then
            self=$master
        else
            # UDP route selection does not send a packet.
            self=$(python3 - "$master" "$port" <<'PY'
import socket, sys
with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
    sock.connect((sys.argv[1], int(sys.argv[2])))
    print(sock.getsockname()[0])
PY
)
        fi
    fi
    [[ $self =~ ^[0-9]+(\.[0-9]+){3}$ && $master =~ ^[0-9]+(\.[0-9]+){3}$ ]] || die "Expected IPv4 addresses for MASTER_ADDR and NODE_IP"
    [[ $rank != 0 || $self == "$master" ]] || die "Rank 0 NODE_IP must be MASTER_ADDR"
    printf '%s\n' "$self" >"$logdir/ip"
    {
        printf '%s\n' "$nodes" "$master" "$port" "$SP" "$layout" "${args[@]}"
        printf '%s\n' "$memory" "$qsa" "$operators" "$OMP_NUM_THREADS" "${PCCL_MAX_NCHANNELS:-default}" "${PCCL_MAX_P2P_NCHANNELS:-default}"
        printf '%s\n' "$M890_ROLLOUT" "$CUDA_DEVICE_MAX_CONNECTIONS" "$TORCH_NCCL_BLOCKING_WAIT" "$VEOMNI_PPU_FROZEN_PLE_CPU"
        sha256sum "$layers" /opt/verl-ppu/*.patch "$here/"{train.sh,prepare_weights.sh,reward.py}
        sha256sum "$data"/{train,val}.parquet "$model"/{model.safetensors.index.json,config.json,tokenizer.json,tokenizer_config.json}
        if [[ -f $model/chat_template.jinja ]]; then sha256sum "$model/chat_template.jinja"; fi
    } >"$logdir/manifest.tmp"
    mv "$logdir/manifest.tmp" "$logdir/ready"
    join_deadline=$((SECONDS + 300))
    wait_for() {
        while [[ ! -s $1 ]]; do
            [[ ! -s $head/done ]] || die "Head exited before cluster startup"
            if compgen -G "$job/node-*/finished" >/dev/null; then die "A peer exited before cluster startup"; fi
            (( SECONDS < join_deadline )) || die "Timed out waiting for $1"
            sleep 1
        done
    }
    if (( rank == 0 )); then
        for ((i=1; i<nodes; i++)); do
            wait_for "$job/node-$i/ready"
            cmp "$head/ready" "$job/node-$i/ready" || die "Configuration mismatch on node $i"
        done
        [[ $(cat "$job"/node-*/ip | sort -u | wc -l) -eq $nodes ]] || die "Expected NNODES distinct node IPs"
    else
        wait_for "$head/listening"
    fi
    # A different job may have started while this host waited for its peers.
    check_allocation idle
else
    master=$self
fi

cd /opt/verl
export VLLM_HOST_IP="$self" TRAIN_HEAD_IP="$master"
common=(--node-ip-address="$self" --num-gpus="$cards" --object-store-memory=34359738368)
if (( nodes > 1 )); then
    common+=(--num-cpus=112
             --node-manager-port="$((port+4))" --object-manager-port="$((port+3))"
             --dashboard-agent-listen-port="$((port+5))" --dashboard-agent-grpc-port="$((port+6))"
             --runtime-env-agent-port="$((port+7))" --metrics-export-port="$((port+8))")
    if (( rank > 0 )); then
        export RAY_AUTH_TOKEN_PATH="$job/ray-token"
        ray start --address="$master:$port" "${common[@]}" --block &
        service=$!
        while [[ ! -s $head/done ]]; do
            kill -0 "$service" 2>/dev/null || die "Ray worker exited before the trainer"
            sleep 3
        done
        kill -TERM "$service" 2>/dev/null || true
        wait "$service" || true
        exit "$(cat "$head/done")"
    fi
    common+=(--dashboard-port="$((port+1))" --ray-client-server-port="$((port+2))")
else
    common+=(--num-cpus=144)
fi

ray get-auth-token --generate >/dev/null
if (( nodes > 1 )); then
    install -m 600 "$HOME/.ray/auth_token" "$job/ray-token"
    export RAY_AUTH_TOKEN_PATH="$job/ray-token"
fi
ray start --head --port="$port" --include-dashboard=false --dashboard-host=127.0.0.1 "${common[@]}"
export RAY_ADDRESS="$master:$port"
if (( nodes > 1 )); then echo ready >"$head/listening"; fi
python3 - "$job" <<'PY'
import os
from pathlib import Path
import sys
import time

import ray

job = Path(sys.argv[1])
count = int(os.environ["NNODES"])
cards = int(os.environ["NGPUS_PER_NODE"])
expected = {os.environ["TRAIN_HEAD_IP"]: cards}
for i in range(1, count):
    expected[(job / f"node-{i}/ip").read_text().strip()] = cards
if len(expected) != count:
    raise SystemExit("Each host must have a distinct NODE_IP")
ray.init(address=os.environ["RAY_ADDRESS"])
for _ in range(90):
    nodes = [node for node in ray.nodes() if node["Alive"]]
    seen = {node["NodeManagerAddress"]: node["Resources"].get("GPU", 0) for node in nodes}
    if len(nodes) == count and seen == expected:
        print("Verified Ray nodes", seen)
        break
    if count == 1 or set(seen) - set(expected) or any(job.glob("node-*/finished")):
        raise RuntimeError(f"Expected {expected}, got {seen}")
    time.sleep(2)
else:
    raise RuntimeError(f"Expected {expected}, got {seen}")
ray.shutdown()
PY
trainer=examples/grpo_trainer/run_qwen3_8_flash_next_veomni.sh
if (( nodes == 1 )); then exec bash "$trainer" "${args[@]}"; fi
# Return through the EXIT trap so all workers receive the trainer's status.
bash "$trainer" "${args[@]}"
