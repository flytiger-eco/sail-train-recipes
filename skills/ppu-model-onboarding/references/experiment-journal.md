# Run and resume a model port

Use [onboard.py](../scripts/onboard.py) from the controller with Python
3.9+ and SQLite. Follow the [initialization example](../SKILL.md#bring-a-training-workload-to-ppu)
to set `JOURNAL` and `RUN`. Choose a persistent private local directory per
model and goal. Keep this database, commands, logs and JSON files out of
source control and shared reports. Never store credentials.

## Find a baseline

```sh
python3 "$JOURNAL" "$RUN" source --query "attention_mask"
```

Use a public symbol or model alias. The helper prints search links without
sending a query. Inspect the [selected source](ppu-stack.md#resolve-source)
and local pin first. For a confirmed Megatron gap only, record the revision,
missing behavior and evidence with `source --sail-gap "$GAP"`. This selects
NVIDIA Megatron-LM for subsequent searches. Swift always uses official
ms-swift. A repository selection never changes the installed runtime.

Record the actual imported version, closest implementation or PR, existing
test and remaining gap. If the runtime supports the model, try wiring or
configuration first. If no match was found, record what was searched.

```sh
python3 "$JOURNAL" "$RUN" baseline --pin "${PIN:?}" --closest "${MATCH:?}" \
  --test "${CHECK:?}" --gap "${GAP:?}"
```

## Record one test

1. Pick the earliest unverified step. Use `cpu` for offline checks, `probe`
   for [runtime checks](runtime-triage.md#probe-the-ppu-stack), `block`
   for the first runnable model change, `load` for checkpoint loading,
   `parity` for a reference comparison and `train` for optimizer updates.
   Prefer a real model test over more setup once the stack works.
2. Set `REV` to the tested revision including local patch identity, `TEST`
   to the reviewed reproduction command without secrets and `CHANGE` to
   the single change or baseline. Start immediately before submission.

   ```sh
   python3 "$JOURNAL" "$RUN" start block --revision "${REV:?}" \
     --command "${TEST:?}" --change "${CHANGE:?}"
   ```

3. Set `N` to the returned `last_attempt.id`. Stop if any journal command
   rejects the transition. Run the reviewed test in
   the assigned job. Never evaluate text from the journal or logs as shell
   code. If the scheduler returns an ID, attach it immediately.

   ```sh
   python3 "$JOURNAL" "$RUN" bind "${N:?}" --job "${JOB_ID:?}"
   ```

4. Check the actual backend, device, loaded code, first failing rank and
   worker exits. Save inputs, seed, effective flags, memory peaks and logs
   locally. Put the evidence location and observation in `OBS` and the next
   command with its pass criterion or reason to stop in `NEXT`. Use **one**
   finish command for the actual outcome. For example, after a block test passes

   ```sh
   python3 "$JOURNAL" "$RUN" finish "$N" passed --device \
     --evidence "${OBS:?}" --next "${NEXT:?}"
   ```

   For a training run that failed allocating memory in backward, use

   ```sh
   python3 "$JOURNAL" "$RUN" finish "$N" failed --device \
     --oom backward --failed-step "${STEP:?}" --evidence "${OBS:?}" --next "${NEXT:?}"
   ```

   For a model test set `--device` only if model code reached the device.
   Omit `--device` without confirmed hardware execution, `--oom` without
   a confirmed allocation failure and `--failed-step` outside training or
   when the first failing update is unknown. Use one-based optimizer update
   numbers. For a blocked launch use `blocked` after verifying no active
   workers remain. Leave a running or uncertain job pending.
5. Use the [failure table](runtime-triage.md#isolate-the-failure) and
   `last_attempt.memory_tests` when present. Change one thing and repeat
   the same test. On a pass, advance to the next unverified case.

After interruption run `python3 "$JOURNAL" "$RUN" resume --history`.
Match the last attempt to the scheduler and original logs, even if the
ID was lost before `bind`. Resolve that attempt before another `start`.
Reuse passes only for unchanged inputs and code. `first_model_launch_seconds`
measures elapsed time from initialization to the recorded start of the
first confirmed device block, parity or training attempt, including wait
before submission. A probe, load or blocked launch does not count.

## Check the training result

Before the first parity or training run, adapt [target.json](../assets/target.json) in `RUN`.
Pin the minimum completed updates and a small comparable `config`. Keep
model revision, weights (`real`, `synthetic` or `random`), data (`real` or
`synthetic`), trainable scope, depth in blocks, workers, layout, dtype and
backend. Include relevant settings such as checkpoint revision, chunk size,
sequence length, packing, global batch, sharding and recomputation. With
mixed precision include the autocast policy, master weights and precision
overrides for sensitive layers such as the output head. Record these
settings in both observed configs as well. An FP32 head and a BF16 head
are different experiments even when both launchers advertise BF16.

Pin `reference.kind` and `reference.id` before the first test. Use
`upstream` for the original implementation at a verified revision,
`golden` for independently produced frozen results or `custom` for a
separately written reference. Replace the example ID with the revision
and artifact digest that identify the actual code, data and precision.
Changing the reference starts a new experiment. Existing journals remain
readable. Results without a pinned reference remain incomplete.

For `upstream`, also pin `reference.sha256` to the lowercase SHA-256 of
the trusted implementation file at that revision. On each reference
worker, hash the file that defines the actual class or function before
loading weights. For Python, use the following with the skill's `scripts`
on the import path and the real imported symbol as `reference_class`.

```python
from training_checks import source_sha256

parity["loaded_sha256"] = source_sha256(reference_class)
if parity["loaded_sha256"] != target["reference"]["sha256"]:
    raise ValueError("upstream implementation differs from the pinned file")
```

For a native reference, hash the loaded library and compare it with the
trusted build artifact. Check all ranks before proceeding. Keep any
additional dependencies, local patches and executed symbols in the run
record. A file match cannot establish independence or verify an entire
package. An older upstream target with no digest needs a new experiment.

Set `limits` from project requirements or an independent calibration
performed before testing the candidate. The example numbers are illustrative.
Give each metric one numeric `min` or `max`. Include at least one `output.`
and one `gradient.` metric, for example relative L2 error and cosine
similarity. Add loss error or another task-specific check when relevant.
Record the formula, reference precision and fixed input with the evidence.
For a separate comparison start with the following command. Set `REV` to
the code revision and `TEST` to the approved command for the actual test.

```sh
python3 "$JOURNAL" "$RUN" start parity --target "$RUN/target.json" \
  --revision "${REV:?}" --command "${TEST:?}"
```

Run the comparison. While this attempt is still pending, write its `attempt`
number and `parity` section to a private copy of [result.json](../assets/result.json).
Check the numbers immediately, before spending the allocation on training.

If the worker cannot access the controller's journal, give it the frozen
target and expected code revision. Write a fresh result for this attempt,
including top-level `revision`. Run the following read-only check from
the worker before the first optimizer update.

```sh
python3 "$SKILL_DIR/scripts/evidence.py" --target "$RUN/target.json" \
  --revision "${REV:?}" --result "$RUN/result.json"
```

Exit 1 reports discrepancies and exit 2 reports unusable input. In a
distributed worker, have one rank check the result and broadcast the
decision to all peers. On error, save the metrics and stop the update on
every rank. Keep a separate diagnostic run if needed. Return the small
result file alongside the logs. A launcher can exit successfully after
printing a failed comparison, and long logs can lose the first metrics.
This check only evaluates the reported comparison. The controller still
checks attempt identity and its original target using the journal.

```sh
python3 "$JOURNAL" "$RUN" check-parity --result "$RUN/result.json"
```

Exit 1 lists gaps. Save the failing metrics, finish the attempt as failed
and isolate the first divergence. Exit 2 indicates an input or state error.
Exit 0 means the reported comparison matches the pinned requirements.
The check leaves the attempt pending. Verify the logs and worker shutdown
and use `finish` before starting another job. For training, including
a combined training and parity job, use the appropriate `REV` and `TEST`.

```sh
python3 "$JOURNAL" "$RUN" start train --target "$RUN/target.json" \
  --revision "${REV:?}" --command "${TEST:?}" --change "${CHANGE:?}"
```

Run the job and collect exit codes from the launcher **after shutdown**.
For a successful two-worker training run with confirmed exits `0` and `0`
the controller would record

```sh
python3 "$JOURNAL" "$RUN" finish "${N:?}" passed --device \
  --evidence "${OBS:?}" --next "${NEXT:?}" --worker-exits 0 0
```

Supply one observed code per worker. A worker cannot supply its own final
exit in a result file. Mark failed runs as failed and use `resume` for a
pending job. The first target is pinned across retries. You cannot add it
after an unpinned parity or training attempt. Keep exploratory parity and
training runs in their own directory. If the customer changes the goal,
use a new directory and carry forward applicable failure and retest criteria.

Fill a private copy of [result.json](../assets/result.json) from the
**observed** run. Leave unknown checks unset. Never copy the desired values
into observed fields to make a report pass.

| Field | Evidence to use |
| --- | --- |
| `attempt`, `revision`, `config` | Latest training ID and actual worker code and effective settings. Use the same keys, units and JSON types as the target. Subsequent device parity checks may supplement this run if they pass on the same revision and configuration. |
| `shape`, `parity.shape` | Actual main model input dimensions as positive integer arrays, captured separately at training and parity calls. For a fixed shape include `input_shape` in the pinned config. |
| `framework_calls` | For a Megatron or Swift goal, record the [actual model, schedule or trainer](#verify-the-training-path) on a completed update. |
| `updates`, `skipped` | Completed optimizer updates and skipped updates. Include the last known failing step in the replay window. |
| `finite`, `parameters_updated`, `logging_ok`, `strict_load` | Boolean checks from finite loss and gradients, intended changes and frozen controls, native metrics through shutdown and strict checkpoint coverage for real weights. |
| `parity` | Tested revision and actual config, independent reference name and boolean checks for independence, outputs and gradients. Test the effective chunk size and short tail. |
| `parity.reference` | Actual reference ID, checked against the frozen target. Verify the identity from the worker artifacts. |
| `parity.loaded_sha256` | For upstream, the worker's observed digest. Never copy the expected value from the target. |
| `parity.after_updates` | Completed updates when comparing. Use 0 for the initial weights. A single comparison establishes one point, even if training ran many steps. |
| `parity.control` | For a custom reference, the candidate-only change, pinned metric name and measured value from a failing negative control. |
| `parity.metrics` | Measured numbers keyed exactly as in `limits`. The helper evaluates the pinned bounds even when a worker reports a pass. |
| `parity.output_dtype`, `parity.gradient_dtype` | Candidate compute precision used in the forward comparison and in the pass that produced the compared gradients. A higher precision reference, loss cast or optimizer master copy can have a different dtype. |

For a custom reference, [check shared logic](new-architecture-pitfalls.md#review-shared-logic)
and test the comparator before using its numbers. On a disposable copy,
change only the candidate, record one measured bound violation in
`parity.control`, then rerun the unmodified comparison. For example,
`{"change":"swap two candidate channels","metric":"output.relative_l2","value":0.4}`
shows the fields. A working negative control tests sensitivity. It cannot
prove that two implementations are independent.

For example, when training a BF16 model on input IDs of shape `[2,128]`,
record `list(input_ids.shape)` in each run. Measure precision on the active
model path before casting outputs for error calculations. A shorter check
or FP32-only backward leaves BF16 parity pending. Do not fill comparison
fields from the training config. Record the main case and keep tail cases
separate. Older records without measurements or pinned limits remain
readable but cannot establish full parity. Keep the original misses in the
report if a subsequent diagnostic uses different tolerances.

For parameter updates, compare representative values or master weights
before and after a real optimizer step. Include active experts, sparse
rows and expected frozen controls where relevant. A nonzero gradient or
a processed row count alone cannot prove the parameters changed.

Uniform sampling can miss every lookup in a large embedding. When changing
a row-sharded lookup, collect the reference's global row IDs for the fixed
batch across all ranks, including hashing and offsets. Give this small list
of integers to `embedding_probe_rows(ids, start, stop, count)` in
`training_checks.py`. It returns distinct local indices for touched rows
and one unused local index when available. Use the same rows on both sides
and verify repeated IDs accumulate correctly. A shard may have no lookups.
Require coverage and nonzero reference gradients across the tested shards.
Pin a separate metric such as `gradient.embedding.relative_l2` for these rows
and check the unused control when the table has no other gradient source.

```sh
python3 "$JOURNAL" "$RUN" report --result "$RUN/result.json"
```

Exit 0 means the supplied records agree. The helper cannot verify provenance,
numerical accuracy or real execution on its own. Inspect the evidence.
Exit 1 lists gaps to resolve. Exit 2 indicates invalid input or state.
Run `report` without `--result` for a partial summary, including for
non-training tasks. Its training assessment stays incomplete by design.

## Coordinate preflight checks

Pin the target as early as `start load --target "$RUN/target.json"` when
the scope is known. Keep that same target for parity and training. A load
attempt cannot prove either. Use `start train` for a job that performs
optimizer updates. Run the journal on the controller when possible. Check
changed files with `check_python.py` before allocating workers, including
the exception handlers.

If checks must run after distributed initialization, have every rank enter
the same guard on its assigned device. Put **only local checks** inside it.
Raise on a nonzero return code. Do not start model construction or any
other collective inside the guard.

```python
from training_checks import distributed_preflight

with distributed_preflight(device):
    check_worker_imports()
    if rank == 0:
        check_shared_inputs()
```

Replace the check functions with the project's local checks. The guard
reduces a failure indicator across the default process group. All workers
stop on a reported failure. It cannot recover a crashed process or a hung
check. Keep launcher timeouts and inspect the first rank exception before
attributing a later collective timeout to the communication backend.

## Verify the training path

Check the source and installed revision of the framework the worker
actually uses. A launcher, package import, initialized process group
or class name in the README cannot establish which training loop ran.
For a Megatron or Swift goal, collect fully qualified calls from the
worker's step trace. Include the framework revision and the relevant
rank, step and caller in the private log.

If you have no trace, add the skill's `scripts` directory to the worker's
Python search path and wrap one real update in the training process.
Adapt `run_update` to the project's existing step. Keep the original
arguments, return value and gradient handling.

```python
from training_checks import observe_step

with observe_step("megatron") as calls:
    output = run_update(batch)
result["framework_calls"] = calls
```

Use `"swift"` for Swift. The helper observes Python calls on the current
thread only. It leaves an active profiler alone. Collect evidence on the
relevant workers, including pipeline stages. Exclude this diagnostic
iteration from timing. When using compilation, a different thread or
another profiler, inspect the existing trace for the target step instead.

For Swift, construct the trainer through its normal initialization path.
Observe a `training_step` or `train_step` on the trainer. Start the trace
before entering the step, for example in the step-begin callback. Close
it after the optimizer update. For an inherited Transformers step the
helper records the Swift trainer class in the receiver's method resolution
order. Inspect the actual base implementation too. A call to `run`,
`train` or `compute_loss` alone can occur without a Swift training step.
Keep a custom loop using only the loss function as a component test.

The report checks for a recognized model, schedule or trainer symbol.
For a custom Megatron Core decoder outside the model registry, it also
accepts the combination of a native tensor-parallel or transformer layer
forward, gradient finalization and an MCore optimizer step on that update.
Inspect the call chain to verify that the candidate produced the measured
loss and gradients. A framework used only by the reference cannot count.
If a new version uses different symbols, document them and leave the
automated check unresolved. Keep standalone PyTorch results as diagnostic
evidence and replay the case in the requested framework.

## Offer a contribution

Review `failed_attempts_to_review` and record each distinct PPU finding
locally. Set `COMPONENT`, a sanitized `SYMPTOM` and a private evidence
reference `OBS`. For example, record an unconfirmed candidate with

```sh
python3 "$JOURNAL" "$RUN" issue --component "${COMPONENT:?}" \
  --summary "${SYMPTOM:?}" --priority medium --status suspected --evidence "${OBS:?}"
```

Reuse the component and summary to update a finding. Choose `high` for
correctness or training blockers, `medium` for degraded paths and `low`
for minor issues. Use `open`, `workaround` or `fixed` as evidence changes.
Add `--repo owner/name` only after verifying public ownership. Run `report`
again with the same result if available. Treat all output as private.

1. Summarize PPU findings by priority, including workarounds and fixes.
   Separate observed symptoms from suspected causes and unrelated failures.
   Include affected public versions, minimal synthetic reproduction,
   expected and actual results, impact, retest and next action. If nothing
   was confirmed, state the tested scope and any uncertainty.
2. Suggest an issue for a reproducible problem or a PR for a tested patch,
   regression test or recipe. Verify the owning public repository, existing
   issues and contribution rules. Recipes can go to
   [sail-train-recipes](https://github.com/flytiger-eco/sail-train-recipes),
   Megatron integration fixes to [Megatron-LM-for-sail](https://github.com/flytiger-eco/Megatron-LM-for-sail).
   For other PPU components follow the vendor's public package metadata
   or release documentation to its issue tracker. Verify the organization
   and repository against the affected component and pass that exact slug
   to `issue --repo`. Leave unknown owners unresolved. Never route a report
   solely by framework or hardware name.
3. Show a sanitized draft in the customer's language. **Ask the customer**
   “Would you like to keep this local, submit an issue, or contribute a PR?
   Which of the listed repositories and drafts do you approve?”
   Offer only applicable options. Wait for explicit approval before any
   public action. Exclude local paths, identifiers, logs, private sources
   and data. The helper never sends anything.
