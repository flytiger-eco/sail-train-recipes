# Contributing a recipe to sail-train-recipes

Use this page only in a checkout of sail-train-recipes. Paths below are
relative to the repository root. Read `CONTRIBUTING.md` and verify behavior
at the target revision before reusing any launcher.

## Choose a template by workload

Use `docs/README.md` to browse by model. Pick the case that matches the task
before building an image. Two cases can use the same launcher filename.

| Workload | Case directory | What to check |
| --- | --- | --- |
| Qwen3.5 MCore | `benchmark/mcore/qwen3.5/` | Fixed-length text and image presets with mock data |
| Qwen3.5 Bridge SFT | `best_practice/sft/qwen3.5/` | Variable-length packing, data preparation and checkpoint loading |
| GoLongRL with slime | `best_practice/rl/qwen3.5_golongrl_slime/` | JSONL and offline weight conversion with `CONVERT_TP` matching training TP. The launcher starts Ray. |
| GoLongRL with verl | `best_practice/rl/qwen3.5_golongrl_verl/` | Parquet and an HF snapshot. The runtime uses `use_mbridge=True` and starts Ray in its entry point. |
| Qwen3-Omni Thinker | `best_practice/sft/qwen3_omni/` | Processor, model mirror and frozen modules |
| Cosmos3 | `benchmark/cosmos_framework/cosmos3/` | Nano and Super launchers, video shape and parallel layout |
| Wan 2.2 | `benchmark/videox_fun/wan2.2/` | Frame count, resolution and FSDP settings |
| FastWAM | `best_practice/embodied/fastwam/` | LIBERO and RoboTwin datasets and task metrics |

Read the case's own `README.md`. Use that directory as the Docker build
context so the local `Dockerfile` can copy files from `patches/`. For example,
for the MCore case, build from `benchmark/mcore/qwen3.5/` following
`benchmark/mcore/qwen3.5/docs/setup.md`. Reuse compatible assets and get
authorization before changing shared interfaces, images or CI.

## Inspect before previewing

| Entry point | Behavior to check in the current checkout |
| --- | --- |
| Qwen3.5 benchmark `tune_*.sh` | `TUNE_DRY_RUN=1` writes metadata and prints the assembled launch command without starting training. |
| Qwen3.5 SFT `tune_*.sh` | Rejects `TUNE_DRY_RUN=1`. Inspect statically. A benchmark preview cannot validate the SFT command. |
| GoLongRL `run.sh` | No preview contract. Execution can start services and real training. Read the selected script only. |
| Qwen3-Omni `train_qwen3Omni_thinker_full.sh` | `DRY_RUN=1` is checked after setup that can create directories and a model mirror. Inspect those effects first. |

For an offline benchmark preview in a clean shell, first confirm the early
return in `benchmark/mcore/qwen3.5/internal/common.sh`. Run from the
repository root with a fresh output directory.

```sh
preview_dir=$(mktemp -d) &&
TUNE_DRY_RUN=1 OUTPUT_DIR="$preview_dir" NUM_IMAGES=0 SEQ_LEN=4096 \
  bash benchmark/mcore/qwen3.5/tune_2b.sh
```

Expect `TUNE_DRY_RUN_CMD` and inspect the resulting arguments. This checks
command assembly only. The proxy launcher at
`benchmark/mcore/qwen3.5/internal/smoke.sh` performs actual training
in normal mode. Its `HF_MODEL` can provide just the tokenizer.

For either RL case, inspect `prepare_data.sh`, `prepare_weights.sh` and
`run.sh` in the same case directory. Use that case's image and data format.

For either HF snapshot, an index alone can list the required shards but
cannot confirm tensor shapes or dtypes. Use the [inventory tool](../scripts/inspect_checkpoint.py)
with `--tensors` to read the shard headers. If the shards are unavailable,
leave geometry and loading unverified.

## Keep the change small and testable

- Put benchmarks in `benchmark/<framework>/<model>/` and training practices
  in `best_practice/<task>/<case>/`. Set variant
  defaults before sourcing shared helpers. Keep paths configurable and keep
  data outside the repository. A new preview mode should return before any
  worker, service or asset preparation starts.
- For the Qwen3.5 benchmark pattern, keep upstream settings and PPU extensions
  separately testable. Removing the entire extension can also change data or
  vision defaults. Treat that as compatibility coverage only.
- Use [PPU software discovery](ppu-stack.md) to check a recipe's base image
  and any overrides against its target board. For the Qwen3.5 benchmark,
  inspect `benchmark/mcore/qwen3.5/Dockerfile` for version pins. Keep build patches
  in the case's `patches/` with upstream, baseline revision, reason, test and
  removal condition. For runtime patches use `git apply --check` and
  `git apply --reverse --check` in the correct source tree. Apply only a
  clean forward patch, skip a verified already-applied change and stop on
  conflicts or ambiguity. Check imports again in a fresh runtime.
- Add CPU tests under `tests/` for affected paths, including a failing case.
  See `tests/test_qwen35_layout.py`, `tests/test_qwen35_optimization_modes.py`
  and `tests/test_docker_patches.py`. Run `bash -n` on changed shell scripts
  and `python3 -m unittest discover -s tests -v` from the repository root.
  A structurally valid patch still needs checking against its pinned source.
- When hardware CI is requested, use `.github/workflows/qwen35-train-ci.yml`
  as an example of a scheduler declaration. Keep image selection and asset
  locations in deployment configuration. A declaration alone proves no run.

## Record evidence for the actual entry point

- **Benchmark.** The Qwen3.5 benchmark writes `meta/run.env` and
  `meta/cmd.txt`. Actual training also records `TUNE_STATUS`. The metadata
  is partial. Check the final command and capture only relevant worker
  settings after all launcher exports and argument construction. The parent
  shell can miss overrides. Never archive an unfiltered environment.
- **RL or custom training.** Record the resolved training and rollout
  settings, checkpoint revision, output status, useful metrics and worker
  exits using that launcher's own outputs. The RL templates print
  `TUNE_STATUS` without the benchmark metadata pair.
- **Measured rows.** For compatible fixed-length results, follow
  `benchmark/mcore/qwen3.5/docs/benchmarks.md` and the header of
  `benchmark/mcore/qwen3.5/docs/performance.csv`.
  That convention takes medians over steps 12–20 of 20 with profiling and
  checkpoint writes off. Check that those steps have stabilized. Report any
  deviation and use the [measurement guide](runtime-triage.md#measure-a-baseline)
  for variable lengths and FLOPs accounting. Do not invent missing values.

Document prerequisites, setup, asset preparation, reproducible commands,
tested hardware and software, limitations and actual results in the case
README. Link the case from `docs/<model>/README.md`. When adding a model,
update `docs/README.md` and the root supported-model table. For a
requested PR, follow the linked-issue rule and conventional commit style.
Inspect every proposed file, generated example and diff for private names,
endpoints, machine paths, identifiers, secrets and raw outputs before sharing.
Keep publication separate from local preparation.
