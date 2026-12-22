# B · Humanoid AMP Walk on M890

A 28-joint humanoid learns to imitate a walk from a recorded motion. The policy receives joint and body state, PhysX advances the robot, and the AMP discriminator rewards motion that resembles the demonstration. The task does not require a camera or RTX rendering.

**Validated in a prepared single-device environment.** Both platforms completed 3 independent training runs with shared starting weights. All 144 evaluation episodes per platform finished without a fall. M890 reached **68.8% of baseline throughput** after excluding the first update.

**Deployment scope.** Use the version matrix below for this result. The checked-in build and setup scripts do not provision the entire measured stack. Reproduction requires the staged runtime and matched initialization described here. A clean installation and the full 80,000-step training budget remain unverified for this configuration.

[Software](#software-and-installation) · [Run settings](#run-settings) · [Accuracy](#walking-accuracy) · [Performance](#single-device-performance)

## Software and installation

| Component | baseline | M890 |
| --- | --- | --- |
| Python | 3.12 | 3.12 |
| PyTorch distribution | `2.11.0+cu130` | `2.11.0+v0.2.0.ppu2.2.0` |
| Torchvision distribution | `0.26.0+cu130` | `0.26.0+v0.1.0.ppu2.2.0` |
| Runtime | CUDA 13.0 | SAIL SDK 2.2.0 with CUDA 13.0 compatibility |
| Isaac Lab | [v3.1.0](https://github.com/isaac-sim/IsaacLab/releases/tag/v3.1.0) | Same release and commit |
| FP32 matrix multiplication in training and evaluation | `high` | `high` |
| Trainer | skrl 2.1.2, AMP | Same |
| Physics | PhysX in Isaac Sim 6.2 | Prepared Kit and PPU PhysX runtime |
| Supporting packages | Warp 1.20.1, warp-nn 0.5.0, Newton 1.9.0, ovstorage 0.3.0 | Same versions with a PPU build of the Warp runtime |

Both runs use the PhysX solver. Isaac Lab imports Warp and Newton on this path. Installing Newton does not switch the physics engine. The Torch builds use device-specific kernels. The matrix settings were read directly in the training workers. PyTorch [documents these modes](https://docs.pytorch.org/docs/2.11/generated/torch.set_float32_matmul_precision.html) as controls on internal computation for FP32 matrix products. AMP here means adversarial motion priors. Mixed-precision training was disabled.

In each M890 training and evaluation process, match the baseline setting after runtime initialization and before creating the skrl runner. The validation harness applied this setting inside the worker. A separate Python preflight process cannot set it for the launcher.

```python
import torch
torch.set_float32_matmul_precision("high")
assert torch.get_float32_matmul_precision() == "high"
```

### Prepare a separate environment

1. **M890.** Start with a compatible SAIL SDK image in an isolated build. The validation image inherited the prepared application dependencies. It installed the PPU Torch wheel from the matching FlyTiger SDK image, replaced both the Torchvision package and its distribution metadata from that same image, and pinned `setuptools==80.9.0`. Use the device-specific packages in the table. The public [SAIL Torch repository](https://github.com/flytiger-eco/pytorch-for-sail) and a generic `pip install torch` do not identify this tested build.
2. **baseline.** Keep the existing CUDA environment if the versions match. In a separate CUDA 13.0 environment, the [official CUDA wheels](https://pytorch.org/get-started/previous-versions/) can be selected with `python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu130`. This command is for baseline only.
3. **Both.** Select the [Isaac Lab source](https://github.com/isaac-sim/IsaacLab/tree/ea68a5be7af4e4bc6d8f9d8d24f51c2a189af278) shown below. The tests mounted the source read-only and placed its `source/isaaclab*` packages ahead of older installs in each worker. Verify the imported modules come from that checkout. Leave external quaternion conversion disabled. The [v3.1.0 loader](https://github.com/isaac-sim/IsaacLab/blob/ea68a5be7af4e4bc6d8f9d8d24f51c2a189af278/source/isaaclab_tasks/isaaclab_tasks/contrib/humanoid_amp/motions/motion_loader.py#L41-L44) already converts WXYZ to XYZW.
4. **Runtime dependencies.** Keep the compatible Kit, PhysX plugins, robot USD, referenced meshes and ground assets available to the worker. M890 used a PPU-built `warp.so` linked to the SDK runtime with the matching Warp Python package. The tests reused staged components. A fresh end-to-end Docker build with these new pins is still unverified.

```bash
git clone --branch v3.1.0 --depth 1 https://github.com/isaac-sim/IsaacLab.git IsaacLab-v3.1.0
export ISAACLAB_ROOT="$PWD/IsaacLab-v3.1.0"
test "$(git -C "$ISAACLAB_ROOT" rev-parse HEAD)" = ea68a5be7af4e4bc6d8f9d8d24f51c2a189af278
```

The M890 wheel was `torch-2.11.0+v0.2.0.ppu2.2.0-py3-none-any.whl` with SHA-256 `05fbb466b3d1be597539af5bf7a3ac09b08d895feded9d4b8999ece74bc10b6d`. The wheel reports Torch source revision `37555a6295910ae9bf31ac4fe77da1254df3db77`. The corresponding CUDA build reports `70d99e998b4955e0049d13a98d77ae1b14db1f45`. The PPU image retained 17 pre-existing package conflicts from the application image. The run validates this task only.

<details>
<summary>Check the active interpreter, package builds and mounted task files</summary>

Run in the application container with its Python environment active. Set `TARGET` to `M890` or `baseline` and `ISAACLAB_ROOT` to the source directory inside the container. These checks cover package metadata and source files. A device smoke test and the drive checks remain necessary.

```bash
python - "$TARGET" "$ISAACLAB_ROOT" <<'PY'
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
import sys

if not __debug__:
    raise RuntimeError("Run this check without Python optimization")
target, path = sys.argv[1:]
expected = {
    "M890": ("2.11.0+v0.2.0.ppu2.2.0", "0.26.0+v0.1.0.ppu2.2.0"),
    "baseline": ("2.11.0+cu130", "0.26.0+cu130"),
}[target]
actual = (version("torch"), version("torchvision"))
lab = Path(path)
task = lab / "source/isaaclab_tasks/isaaclab_tasks/contrib/humanoid_amp"
loader = task / "motions/motion_loader.py"
config = task / "agents/skrl_walk_amp_cfg.yaml"
assert sys.version_info[:2] == (3, 12)
assert actual == expected, (actual, expected)
assert (lab / "VERSION").read_text().strip() == "3.1.0"
assert sha256(loader.read_bytes()).hexdigest() == "058b4c55b57289c530b0733edc15a3c215b2e5b6d31b6562db76c82c84b05144"
assert sha256(config.read_bytes()).hexdigest() == "2c7ae0c263d569a674a9360d5a2e476701cc04901d07a38917c736268743c140"
if target == "M890":
    assert version("setuptools") == "80.9.0"
print(target, actual, "Isaac Lab 3.1.0 source checks passed")
PY
```

</details>

## Run settings

Use one idle device per container, one process per training run and a separate output directory per seed. Accept the Kit EULA before enabling `OMNI_KIT_ACCEPT_EULA=yes`. Keep the reference motion, policy architecture, optimizer, action scaling and physics settings fixed.

| Setting | Value |
| --- | --- |
| Task | `IsaacContrib-Humanoid-AMP-Walk-Direct` with the [skrl walk configuration](https://github.com/isaac-sim/IsaacLab/blob/ea68a5be7af4e4bc6d8f9d8d24f51c2a189af278/source/isaaclab_tasks/isaaclab_tasks/contrib/humanoid_amp/agents/skrl_walk_amp_cfg.yaml) |
| Training seeds | 43, 44, 45 |
| Parallel environments | 4,096 per device |
| Per-run budget | 16,384 vector steps, 16 steps per rollout, 1,024 updates, 12,288 optimizer steps |
| Total environment transitions | 67,108,864 per policy |
| Evaluation | Seeds 1001, 1002 and 1003, 16 identical motion start times per seed across devices |
| Episode | First episode only, deterministic mean actions, up to 300 steps at 30 Hz |

The host launcher settings corresponding to the measured budget are `NUM_ENVS=4096`, `TRAIN_STEPS=16384`, `EVAL_NUM_ENVS=16` and `EVAL_STEPS=300`. Select each training seed with `SEED`. The validation harness loaded the same initial policy, value and discriminator parameters on both devices. Matching only the seed cannot guarantee identical weights. The [run records](reports/walk/timing.csv) identify the starting checkpoint and each trained checkpoint. The weights and staged runtime are external inputs.

Before comparing policies, verify the 15 rigid bodies, 18 colliders, 56 drive checks and 4,096 upright resets. Each run passed these checks, updated all three networks with finite gradients, reloaded its checkpoint exactly and exited normally. The M890 harness released the remaining PhysX subscriptions and handles during Kit shutdown.

### Host launcher on a prepared M890 system

Use the [training entry point](train_EmbodiedAI.Humanoid-AMP-isaac-sim.sh) from the repository root. The container needs the task scripts under `/opt/EmbodiedAI.Humanoid-AMP-isaac-sim`, a writable model directory and the same absolute workspace mount as the host. Set `WORKROOT`, `CONTAINER` and the idle host card index `PPU`. Set `CONTAINER_PPU` to the matching device index in the container. The launcher compares their UUIDs.

The example passes the measurement budget to the host launcher. It assumes the engine and staged Kit environment are ready. The preflight checks above do not install the required components or inject the shared starting weights.

```bash
set -eu
NAME=EmbodiedAI.Humanoid-AMP-isaac-sim
: "${WORKROOT:?Set the absolute staged workspace path}"
: "${CONTAINER:?Select the running application container}"
: "${PPU:?Select the idle host card}"
: "${OMNI_KIT_ACCEPT_EULA:?Confirm the Kit license before running}"
export WORKROOT CONTAINER PPU OMNI_KIT_ACCEPT_EULA
export CONTAINER_PPU="${CONTAINER_PPU:-0}"
for seed in 43 44 45; do
    MODE=effect NUM_ENVS=4096 TRAIN_STEPS=16384 SEED="$seed" \
        EVAL_NUM_ENVS=16 EVAL_STEPS=300 RUN_NAME="walk_${seed}_$(date +%s)" \
        bash "best_practice/embodied_ai/$NAME/train_$NAME.sh"
done
```

## Walking accuracy

The table averages the 48 starts per trained policy and weights the training seeds equally. The last column compares the two device means. Lower values in the first three rows indicate closer imitation.

| Metric | baseline | M890 | M890 vs baseline |
| --- | ---: | ---: | ---: |
| Joint RMSE (rad) | 0.06460 | 0.06416 | -0.68% |
| Hand and foot RMSE (mm) | 30.71 | 30.21 | -1.64% |
| 3D torso velocity error (m/s) | 0.20513 | 0.20963 | +2.20% |
| Mean forward speed (m/s) | 1.52474 | 1.52112 | -0.24% |
| Falls | 0 / 144 | 0 / 144 | 0 |

![Walking errors and forward speed by paired training seed](reports/walk/accuracy.png)

For each pose, the closest recorded joint pose selects one reference frame for the joint, hand and foot, and velocity measurements. The hand and foot metric covers 12 position components relative to the torso. Velocity error measures the distance between two 3D vectors. Forward speed measures only motion along the X axis.

| Training seed | Joint RMSE gap | Hand and foot RMSE gap | Velocity error gap |
| --- | ---: | ---: | ---: |
| 43 | -1.18% | -3.82% | +1.69% |
| 44 | +1.07% | -1.05% | +6.31% |
| 45 | -1.89% | -0.14% | -1.25% |

Positive gaps mean higher error on M890. The policies share one starting model and the starts cover one walking clip. These measurements cannot establish equivalence across new motions or arbitrary training seeds. [Per-policy measurements](reports/walk/accuracy.csv)

**Same policy on both devices.** We also replayed the baseline seed 43 checkpoint from the same 48 motion starts on both devices. Relative to baseline, the M890 joint RMSE changed by -0.08% and the 3D velocity error by +0.16%. Neither device recorded a fall. This [separate replay](reports/walk/replay.csv) removes retraining as a source of variation.

## Single-device performance

The table reports the median of the per-run measurements. Each update collected 65,536 environment transitions. Rates divide total transitions in the stated window by elapsed time, including stalls and checkpoint writes. The first update is reported separately.

| Training measurement | baseline | M890 | M890 / baseline |
| --- | ---: | ---: | ---: |
| Updates 2–1,024 (env steps/s) | 162,318 | 111,741 | 68.84% |
| Updates 17–1,024 (env steps/s) | 162,434 | 139,146 | 85.66% |
| First update (s) | 0.66 | 127.74 | 194.19× |
| Training process (min) | 11.28 | 14.58 | 1.29× |

Updates 2–16 took a median of 6.35 s on baseline and 122.23 s on M890. The first throughput row includes this interval. The second shows the remaining training window.

Higher rates and shorter times are better. Process time includes initialization, checks, optimization and shutdown. It excludes the evaluation workers. Runs used shared hosts and may include concurrent workloads on other devices. [Per-run timing and checkpoint hashes](reports/walk/timing.csv)
