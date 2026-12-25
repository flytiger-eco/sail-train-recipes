# NUMA-Local CPU & Memory Binding Tool (`tools/numa_bind`)

Model-agnostic, topology-aware worker wrapper for multi-accelerator training and inference on Zhenwu PPUs (and NVIDIA GPUs).

`numa_bind.sh` binds each local worker process to disjoint physical cores / L3 cache domains on the same NUMA node as its assigned accelerator, applies a local NUMA memory policy via `numactl`, and configures `OMP_NUM_THREADS` automatically without modifying model code, parallelism, or optimizer hyperparameters.

## Supported Platforms & Launchers

- **CPU topologies** (auto-detected via standard Linux `sysfs` — no hardcoded core tables):
  - **AMD EPYC**: assigns disjoint contiguous whole CCD (L3 cache) domains + SMT siblings per rank.
  - **Intel Xeon**: aligns to local Socket or SNC (Sub-NUMA Clustering) node and evenly slices contiguous physical cores + HT siblings per rank.
  - **Hygon**: detects 4-core CCX L3 domains and multi-NUMA die layouts (supports `NUMA_MEM_POLICY=local-socket` or `preferred` for tight per-node memory under CPU offload).
- **Accelerators**: Zhenwu PPU (`ppu-smi`) with automatic fallback to `nvidia-smi`; honors `CUDA_VISIBLE_DEVICES`, `PPU_VISIBLE_DEVICES`, and `HIP_VISIBLE_DEVICES` (indices, reordered lists, subsets, or UUIDs).
- **Launchers**: `torchrun` (`LOCAL_RANK`), Slurm `srun` (`SLURM_LOCALID`), OpenMPI/MPICH (`OMPI_COMM_WORLD_LOCAL_RANK`, `MPI_LOCALRANKID`, `PALS_LOCAL_RANKID`), or explicit `--rank`.
- **Quotas**: strictly intersects with `/proc/self/status` `Cpus_allowed_list` and `Mems_allowed_list` (Docker `--cpuset-cpus`, cgroups, Slurm, Kubernetes).

## Quick Start

### 1. Inspect the Node Binding Plan (No Model Needed)

```bash
bash tools/numa_bind/numa_bind.sh --plan
```

### 2. Run Pre-Flight Verification Across All Local Ranks (~2 s)

Validates that every rank receives a disjoint CPU mask matching its plan and that `numactl` memory binding is permitted by the container:

```bash
bash tools/numa_bind/verify_numa_bind.sh --preflight
```

### 3. Wrap Any `torchrun` / `srun` / `mpirun` Command

Insert `numa_bind.sh` directly in front of the **worker** command (never wrap the outer `torchrun` launcher):

```diff
- torchrun "${DIST_ARGS[@]}" --no-python python3 -u "$ENTRY" "${ARGS[@]}"
+ torchrun "${DIST_ARGS[@]}" --no-python tools/numa_bind/numa_bind.sh python3 -u "$ENTRY" "${ARGS[@]}"
```

To integrate into a recipe script with a one-flag toggle, pass `NUMA_BIND_DISABLE=1` to bypass binding without changing the command line:

```bash
# Enabled (default)
torchrun --nproc_per_node=8 --no-python tools/numa_bind/numa_bind.sh python3 -u train.py ...

# Disabled pass-through for A/B comparison
NUMA_BIND_DISABLE=1 torchrun --nproc_per_node=8 --no-python tools/numa_bind/numa_bind.sh python3 -u train.py ...
```

### 4. Verify Live Training Workers

While training is running, check all worker PIDs (main thread, worker threads, DataLoader child processes, and `/proc/<PID>/numa_maps`):

```bash
bash tools/numa_bind/verify_numa_bind.sh --log /path/to/train.log
# Or inspect a single worker PID:
bash tools/numa_bind/verify_numa_bind.sh --pid <WORKER_PID>
```

## Configuration Knobs

| Environment Variable | Default | Description |
| --- | --- | --- |
| `NUMA_BIND_DISABLE` | `0` | Set `1` to bypass binding and `exec "$@"` directly. |
| `NUMA_MEM_POLICY` | `bind` | Memory policy: `bind` (`--membind=<local>`), `preferred` (`--preferred=<local>`), `local-socket` (`--membind=<same-socket nodes>`), `interleave`, or `none`. |
| `NUMA_SMT` | `1` | `1` includes SMT/HT sibling threads; `0` binds physical cores only. |
| `NUMA_RESERVE_CORES` | `0` | Number of physical cores reserved per NUMA node for OS/IRQ housekeeping. |
| `NUMA_OMP_THREADS` | `auto` | `auto` sets `OMP_NUM_THREADS` to allocated physical cores; `<N>` overrides; `keep` preserves caller value. |
| `NUMA_UNSET_OMP_BIND` | `1` | `1` unsets `OMP_PLACES` and `OMP_PROC_BIND` so helper threads and DataLoader workers do not inherit single-core masks. |
| `NUMA_QUIET` | `0` | Set `1` to suppress the stderr `bind-plan` summary line. |
| `NUMA_SMI_BIN` | *(auto)* | Explicit path to `ppu-smi` or `nvidia-smi`. |

## Measured Impact (8x ZW-M890P, Qwen3.6-35B-A3B SFT)

Compared against the default unbound launch (`torchrun` default `OMP_NUM_THREADS=1`, `TP2 / PP1 / EP2 / ETP1`, BF16, `--optimizer_cpu_offload true`):

| Workload Regime | Default (unbound, `OMP=1`) | `numa_bind.sh` (local dual-CCD, `OMP=16`) | Speedup |
| --- | ---: | ---: | --- |
| Long-sequence recompute (`max_length=15000`, `MBS2 / GBS128`) | 41.88 s/step | **35.36 s/step** | **−15.57%** (Optimizer −72.3%, Idle −57.8%) |
| Short-sequence host-bound (`max_length=512`, `MBS1 / GBS32`, no recompute) | 15.14 s/step | **7.71 s/step** | **−49.1%** (Forward −11.1%, Backward −5.6%, Optimizer −72.3%, Post-Opt sync −90.5%) |
