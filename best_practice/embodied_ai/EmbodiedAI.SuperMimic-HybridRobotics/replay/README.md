# Optional SuperMimic training and paired replay

Use this path for the four-motion comparison. The [default recipe](../README.md) and its standing trainer stay unchanged. These scripts run inside an already prepared Python 3.12 environment. They neither create containers nor select physical devices.

## Inputs

- Use the pinned SuperMimic and mjlab research sources, the simulation overlay and their matching device runtime. Expose exactly one assigned device to each training or replay process. Its logical index is zero. Keep the same simulator, solver settings and evaluation device for both policies.
- Mount this recipe directory read-only, with its `assets` and `replay` directories. Only the standing clip ships with the recipe. For walking, turning and jumping, supply authorized training and held-out clips yourself. Use trusted, read-only inputs and keep checkpoints and logs private. This launcher downloads no data. Use the [LAFAN-G1 recording windows and conversion instructions](../../performance/policy.md#inputs-and-protocol) through step 1 only. Place the outputs under `$CLIPS/{seen,held}/{walk,turn,jump}.npz` for the corresponding motion and split. The separate short-run study uses different training settings.
- `run.py` checks the file SHA256 against the seven reference digests in `CLIPS` before starting. The check compares the exact archive bytes. Re-encoding identical arrays with different compression or metadata can produce a different digest. `stand` has only a `seen` split. Use `walk`, `turn` or `jump` with either `seen` or `held`.
- Use a new output location per run. The final directory must not already exist. The launcher creates the final directory, refuses to overwrite it and writes `run.json` only on success. Keep training logs and compare the checkpoint digests to your own records. File hashes alone do not establish model provenance.

## Offline input and launcher checks

The unit tests use NumPy for synthetic first-episode traces. Clip checks use only the Python standard library.

Run these commands from the recipe directory that contains `replay` and `assets` with Python 3.12. The seven checks require no training dependencies.

```bash
python -B -m unittest discover -s replay -p 'test_run.py'
python -B replay/run.py check --motion stand --clip assets/stand_motion.npz
```

## Train

Example inside the prepared M890 container. Set `ROOT` to the workspace from setup, `RECIPE` to the mounted recipe directory and `RESULTS` to a writable output root. The container must already provide the SDK libraries and graphics dependencies required by the simulator. Start a separate one-device container for this comparison. Export `ROOT`, `RECIPE` and `RESULTS` in its shell. The default setup container may expose multiple devices and does not mount the replay scripts. Use the matching research paths in a baseline environment.

```bash
work="$ROOT/ppu_work"
scope="$work/customer_scope"
overlay="$work/EmbodiedAI.SuperMimic-HybridRobotics/overlays_mjlab"
export PYTHONPATH="$scope/mjlab_research/src:$scope/supermimic/src:$overlay"
py="$ROOT/venv/bin/python"
runner="$RECIPE/replay/run.py"
"$py" -B "$runner" train --motion stand --clip "$RECIPE/assets/stand_motion.npz" \
  --out "$RESULTS/stand-train"
```

For a dynamic motion, set `CLIPS` to the external input root and use a separate output for its training clip.

```bash
"$py" -B "$runner" train --motion walk --clip "$CLIPS/seen/walk.npz" \
  --out "$RESULTS/walk-train"
```

Training uses 4,096 environments, seed 42 by default (override with `--seed`), 1,501 sampling iterations and a save interval of 1,500. `direct_policy.py` keeps the pinned policy learner on its eager update path through a process-local class substitution. This changes policy graph capture only. The world model retains its graph and both upstream source trees stay untouched. This relies on private interfaces in the pinned versions.

Torch compilation is disabled by default. To reproduce the optional training experiment, pass `--compile` to `train` with a fresh output. This allows the upstream compile calls and uses a private Inductor cache with two compiler threads. Replay keeps compilation disabled. Compare like-for-like cache states. `run.json` records process time including startup, learning and checkpoint writes. For steady training throughput divide 6,103,040 transitions by the sum of the logged `Iteration time` values in seconds over complete logging blocks 2 through 150. Exclude the initial sample and the first learning block. Component times round independently.

## Record and score

Use both trained policies on the same prepared runtime. Set `BASELINE` to the corresponding baseline checkpoint directory containing `actor.pt`, `critic.pt` and `world_model.pt`. The candidate directory is relative to its training output. For this walking example set `CLIPS` to the external input root containing `seen` and `held`.

```bash
train="$RESULTS/walk-train"
candidate="$train/$("$py" -c 'import json,sys; print(json.load(open(sys.argv[1]))["folder"])' "$train/run.json")"
for split in seen held; do
  "$py" -B "$runner" record --motion walk --split "$split" --clip "$CLIPS/$split/walk.npz" \
    --candidate "$candidate" --baseline "$BASELINE" --out "$RESULTS/walk-$split"
done
```

Each policy reloads its three models in a fresh process. The recorder uses 64 starts per evaluation seed (42, 1337 and 2026) and 498 actions at 50 Hz. It checks the termination functions, captures initial state and context digests, and records errors before each action until the first termination. The launcher checks the actual first-step policy inputs (history and goal tensors) as well as the raw simulator observation, state and context before publishing a result. The optional `--play` flag selects play resets with observation corruption enabled for both policies. Keep play traces separate. The `position` field stores reference and actual anchors in that order, with the environment origin removed. Only frames before the logged episode length are valid.

For a repeatability check, pass the same checkpoint folder for both models. The `paired_counts` entry in `run.json` reports how many matched starts changed outcome or stop step, even when the two completion totals agree. It also counts frames with an exact difference in either anchor's XYZ coordinates during the shared first episode. Frames after a slot resets are excluded. These counts require NumPy and measure repeatability only. With different checkpoints they describe differences between policies.

Score the two trace directories on any CPU host with NumPy. Use the [pinned tracking scorer](https://github.com/flytiger-eco/sail-train-recipes/tree/7f5a1ddbe0c212b73af39a6193d8f820d6eca29d/best_practice/embodied_ai/tests/tracking) from a separate checkout. Set `TRACKING` to the linked directory and `RESULTS` to the recorded results.

```bash
python -B "$TRACKING/score_replay.py" "$RESULTS/walk-seen" --split seen
python -B "$TRACKING/score_replay.py" "$RESULTS/walk-held" --split held
```

Require matching inputs before comparing errors. Completion requires motion end with no height or orientation failure. It can coexist with substantial horizontal drift. Check the final anchor error alongside the completion count and common-window metrics. One training seed cannot establish equivalence.
