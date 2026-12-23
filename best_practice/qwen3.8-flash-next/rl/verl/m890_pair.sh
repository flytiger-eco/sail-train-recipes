#!/usr/bin/env bash
# Sourced by train.sh only. Each host runs in its own fresh container.
set -euo pipefail
: "${PAIR_RUN_ID:?Set a fresh, shared PAIR_RUN_ID}" "${HEAD_IP:?Set HEAD_IP}" "${WORKER_IP:?Set WORKER_IP}"
[[ $HEAD_IP != "$WORKER_IP" ]] || die "Expected two distinct node addresses"
port=${PAIR_PORT:-40979}
[[ $port =~ ^[1-9][0-9]{3,4}$ && $port -le 65527 ]] || die "Invalid PAIR_PORT"
self=$HEAD_IP; peer=worker
if [[ $PAIR_ROLE == worker ]]; then self=$WORKER_IP; peer=head; fi
job="$output/$run"
umask 077
mkdir -p "$job"
mkdir "$job/$PAIR_ROLE" || die "Use a fresh PAIR_RUN_ID on both nodes"
exec > >(tee "$job/$PAIR_ROLE/trainer.log") 2>&1
finish_pair() {
    local rc=$? i
    trap - EXIT
    printf '%s\n' "$rc" >"$job/$PAIR_ROLE/finish.tmp"
    mv "$job/$PAIR_ROLE/finish.tmp" "$job/$PAIR_ROLE/finished"
    if [[ $PAIR_ROLE == head ]]; then
        # Keep GCS reachable while the worker notices the shared marker and drains Ray.
        if [[ $rc == 0 ]]; then
            for ((i=0; i<60; i++)); do
                [[ -s $job/worker/finished ]] && break
                sleep 2
            done
            if [[ ! -s $job/worker/finished ]]; then
                echo "Worker shutdown unconfirmed. Check $job/worker/trainer.log" >&2
            elif [[ $(cat "$job/worker/finished") != 0 ]]; then
                echo "Worker failed. Check $job/worker/trainer.log" >&2
                rc=1
            fi
        fi
        rm -f "$job/ray-token"
    fi
    exit "$rc"
}
trap finish_pair EXIT
trap 'exit 130' HUP INT TERM
wait_pair() {
    local i
    for ((i=0; i<300; i++)); do
        if [[ -s $1 ]]; then return; fi
        [[ ! -e $job/$peer/finished ]] || die "The other node exited. See $job/$peer/trainer.log"
        sleep 1
    done
    die "Timed out waiting for $1"
}
layout=$(python3 "$here/preflight.py" "$board" "$memory" "$operators")
export VERL_PPU_BIND_LAYOUT="$layout" VLLM_HOST_IP="$self" TRAIN_HEAD_IP="$HEAD_IP" TRAIN_WORKER_IP="$WORKER_IP"
echo "CPU layout=$layout, logs=$job"
{
    printf '%s\n' "$HEAD_IP" "$WORKER_IP" "$port" "$SP" "$layout" "${args[@]}"
    printf '%s\n' "$memory" "$qsa" "$operators" "$OMP_NUM_THREADS" "${PCCL_MAX_NCHANNELS:-default}" "${PCCL_MAX_P2P_NCHANNELS:-default}"
    printf '%s\n' "$M890_ROLLOUT" "$CUDA_DEVICE_MAX_CONNECTIONS" "$TORCH_NCCL_BLOCKING_WAIT"
    printf 'PLE_CPU=%s\n' "$VEOMNI_PPU_FROZEN_PLE_CPU"
    sha256sum /opt/verl-ppu/installed-layers /opt/verl-ppu/*.patch "$here/"{train.sh,m890_pair.sh,preflight.py,reward.py}
    sha256sum "$data"/{train,val}.parquet "$model"/{model.safetensors.index.json,config.json,tokenizer.json,tokenizer_config.json}
    if [[ -f $model/chat_template.jinja ]]; then sha256sum "$model/chat_template.jinja"; fi
} >"$job/$PAIR_ROLE/tmp"
mv "$job/$PAIR_ROLE/tmp" "$job/$PAIR_ROLE/ready"
wait_pair "$job/$peer/ready"
cmp "$job/head/ready" "$job/worker/ready" || die "Two-node configuration mismatch"

cd /opt/verl
common=(--node-ip-address="$self" --num-gpus=8 --num-cpus=112 --object-store-memory=34359738368
        --node-manager-port="$((port+4))" --object-manager-port="$((port+3))"
        --dashboard-agent-listen-port="$((port+5))" --dashboard-agent-grpc-port="$((port+6))"
        --runtime-env-agent-port="$((port+7))" --metrics-export-port="$((port+8))")
export RAY_AUTH_MODE=token
if [[ $PAIR_ROLE == head ]]; then
    ray get-auth-token --generate >/dev/null
    install -m 600 "$HOME/.ray/auth_token" "$job/ray-token"
fi
export RAY_AUTH_TOKEN_PATH="$job/ray-token"
if [[ $PAIR_ROLE == worker ]]; then
    wait_pair "$job/head/listening"
    ray start --address="$HEAD_IP:$port" "${common[@]}" --block &
    service=$!
    while [[ ! -s $job/head/finished ]]; do
        kill -0 "$service" 2>/dev/null || die "Ray worker exited before the trainer"
        sleep 3
    done
    kill -TERM "$service" 2>/dev/null || true
    wait "$service" || true
    exit "$(cat "$job/head/finished")"
fi
ray start --head --port="$port" --include-dashboard=false --dashboard-host=127.0.0.1 \
    --dashboard-port="$((port+1))" --ray-client-server-port="$((port+2))" "${common[@]}"
export RAY_ADDRESS="$HEAD_IP:$port"
echo ready >"$job/head/listening"
python3 - <<'PY'
import os
import time

import ray

expected = {os.environ["TRAIN_HEAD_IP"]: 8, os.environ["TRAIN_WORKER_IP"]: 8}
ray.init(address=os.environ["RAY_ADDRESS"])
for _ in range(90):
    nodes = [node for node in ray.nodes() if node["Alive"]]
    seen = {node["NodeManagerAddress"]: node["Resources"].get("GPU", 0) for node in nodes}
    if len(nodes) == 2 and seen == expected:
        print("Verified two Ray nodes", seen)
        break
    if set(seen) - set(expected):
        raise RuntimeError(f"Unexpected cluster membership: {seen}")
    time.sleep(2)
else:
    raise RuntimeError(f"Expected {expected}, got {seen}")
ray.shutdown()
PY
bash examples/grpo_trainer/run_qwen3_8_flash_next_veomni.sh "${args[@]}"
