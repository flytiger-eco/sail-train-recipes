# Run and resume a model port

Use [onboard.py](../scripts/onboard.py) from the controller with Python
3.9+ and SQLite. Follow the [initialization example](../SKILL.md#start-or-resume)
to set `JOURNAL` and `RUN`. Choose a persistent private local directory per
model and goal. Let `init` create it, or use a directory you own with
mode 0700 and a private journal file (0600). Do not change the permissions
of a shared project directory. Keep this database, commands, logs and JSON files out of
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
   `smoke` for exploratory updates, `parity` for a reference comparison
   and `train` for the requested training workload.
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
A successful `resume` means the journal was read. Only `report` assesses a run.
Match the last attempt to the scheduler and original logs, even if the
ID was lost before `bind`. Resolve that attempt before another `start`.
Reuse passes only for unchanged inputs and code. `first_model_launch_seconds`
measures elapsed time from initialization to the recorded start of the
first confirmed device block, smoke, parity or training attempt, including wait
before submission. A probe, load or blocked launch does not count.

## Check the training result

### 1. Freeze the target

Before `parity` or `train` adapt [target.json](../assets/target.json) to the
customer's actual goal. You can pin it earlier at `start load`. Use `smoke`
for exploratory updates without a target. Keep the measured configuration
separate. A new target, changed reference or relaxed tolerance needs a new
experiment. Preserve the original failures and replay criteria.

| Target field | What to decide before seeing a result |
| --- | --- |
| `updates`, `config` | Count effective optimizer updates. Pin model, trainable subset, blocks, data, weights, dtype, backend, workers and layout. For real weights include a specific `config.checkpoint` revision or digest. Include the input shape, relevant batch, packing, chunk, sharding, recomputation and precision policies. |
| `reference.kind`, `reference.id` | Use `upstream` for the original implementation, `golden` for independently produced frozen outputs and gradients, or `custom` for separately written math. Identify the exact artifact and revision. |
| `reference.sha256` | Required for `upstream`. Pin the lowercase SHA-256 of the trusted implementation file before import. |
| `limits` | Use independent calibration or project requirements. Include `output.*` and `gradient.*`. Use one numeric bound per metric, `min` for cosine, `max` for relative L2 and absolute loss error. Include loss and sensitive components when relevant. Example bounds are illustrative. |
| `gradient_coverage` | Default `full`. Only choose `sampled` for an agreed sampled comparison. Fix the sampling rule in advance. Set `min_gradient_samples` to enforce an agreed minimum number of gradient elements at each comparison. |
| `verify_after_updates` | Default 0 covers initial weights only. For a requested later comparison, set the exact completed update number, e.g. 1 or the final step. Always check update zero first. |

```sh
python3 "$SKILL_DIR/scripts/evidence.py" --stage target --target "$RUN/target.json"
```

Fix invalid inputs before requesting a large run. For upstream references,
hash the actual class or function on each reference worker before loading
weights. With the skill's `scripts` on the Python import path, use

```python
from training_checks import source_sha256

parity["loaded_sha256"] = source_sha256(reference_class)
if parity["loaded_sha256"] != target["reference"]["sha256"]:
    raise ValueError("upstream implementation differs from the pinned file")
```

For native code compare the loaded library with the trusted build artifact.
Use the [preflight guard](#coordinate-preflight-checks) for local checks.
A file match covers only that file. Record additional patches, dependencies
and executed symbols. Check [shared logic](new-architecture-pitfalls.md#review-shared-logic).

### 2. Check the initial weights

Choose **one** launch pattern. Use `REV` for the actual code including local
patches, `TEST` for the reviewed command. Get `N` from `last_attempt.id`
after each `start`. Pass this ID and the frozen target to the worker.

- **One job** starts with `start train`. Check the initial comparison on
  all relevant ranks before the first optimizer update. Keep that record
  separate from the final result.
- **Two jobs** start with `start parity`. After a passing check, collect
  the comparison workers' exits and [finish that job](#3-check-the-requested-run).
  Start `train` immediately on the same revision, target and inputs.
  Recheck after any intervening attempt, failure or revision change.

```sh
python3 "$JOURNAL" "$RUN" start train --target "$RUN/target.json" \
  --revision "${REV:?}" --command "${TEST:?}"
```

For the two-job pattern replace `train` with `parity` in the first
command. Write `initial.json` with `attempt`, `revision`, `updates: 0` and
the observed `parity` object from [result.json](../assets/result.json).
Never use the end-of-training result as the initial record.

An isolated worker runs this read-only check on its actual initial record.
For a shared comparison, reduce the metrics across ranks, check once and
broadcast the decision before any rank updates weights. Stop all ranks on
failure. Return the initial file even if the check fails.

```sh
python3 "$SKILL_DIR/scripts/evidence.py" --stage parity --target "$RUN/target.json" \
  --revision "$REV" --result "$RUN/initial.json"
```

The controller checks and records the returned file **on the pending
attempt**. Do this before training whenever possible. If the operator
receives results only after exit, verify the worker ran the check before
updating, then record its original file before closing the attempt.

```sh
python3 "$JOURNAL" "$RUN" check-parity --result "$RUN/initial.json"
```

Exit 1 means a comparison gap. Save the original metrics and record a
failed attempt after shutdown. Exit 2 means input or state needs repair.
Exit 0 only covers the comparison. Check the worker evidence and the
first native step next. A failed comparison cannot qualify a training run.

### 3. Check the requested run

[Observe the training step](#verify-the-training-path). Collect the
[worker results](#collect-distributed-results). For a later comparison,
replay the same batch after the pinned number of completed updates. Use
corresponding reference weights and state at that point. Document how the
reference state was produced. Reusing initial outputs or copying candidate
weights cannot validate the optimizer trajectory.

After shutdown, verify individual exits from the launcher. Each separate
parity or training job needs its own exits. For a successful two-worker
job with two observed zero exits use

```sh
python3 "$JOURNAL" "$RUN" finish "${N:?}" passed --device \
  --evidence "${OBS:?}" --next "${NEXT:?}" --worker-exits 0 0
```

Never infer per-rank exits from a single zero or worker self-report.
For a stopped training job, you can [preview the report](#collect-distributed-results)
before `finish`. This leaves the attempt pending and cannot pass it.
If the initial comparison never happened, do not reconstruct it from the
final record. Record the failed check and retest from the initial weights.
Leave running jobs pending. A new run must replay through the latest
failed optimizer update. Run the final report after `finish`.

### Record observed values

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
| `parity.shared_model_code` | List shared computations, e.g. `["decoder blocks"]`. Use `[]` only after excluding shared model math. Leave it unknown if unverified. Matching I/O formats or common tensor primitives alone do not imply shared model logic. |
| `parity.gradient_coverage` | Record `full` or `sampled`. For sampling supply a positive `parity.sample_count`, the actual total of compared gradient elements. Leave it null or absent for full gradients. Keep the observed sampling rule with the evidence. |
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

## Collect distributed results

Give each job a fresh private output directory. Do not have all ranks
write `result.json`. Either use an existing single global writer after
collecting all rank observations or save one record per global rank with
[rank_results.py](../scripts/rank_results.py). The latter works with a
shared directory or files collected after the job. Set `rank_dir` to the
same logical output set, outside the repository.

```python
from rank_results import write_rank_result

record = dict(attempt=attempt_id, revision=revision, updates=completed,
              skipped=skipped, finite=finite)
if rank == 0:
    # Add observed config, shape, verified load, step trace, reduced checks
    # and the actual comparison at the requested point.
    record.update(global_summary)
write_rank_result(rank_dir, record, rank=rank, world_size=world_size)
```

Use global ranks. Preserve local failures in the summary. Each nonzero rank
only needs `attempt`, `revision`, `updates`, `skipped` and `finite` in its payload.
The writer adds rank and world size. A peer can omit `parameters_updated`,
`logging_ok` and all other global checks. Copies of global fields must
match rank zero. Save per-stage traces separately. Reduce comparable
quantities over the correct groups before computing global errors or
cosine. A single shard cannot speak for a pipeline. The helper refuses to overwrite
an existing file. After shutdown, collect `rank-0.json` through the last
rank and check the set with

```sh
python3 "$JOURNAL" "$RUN" report --rank-dir "$RUN/ranks-$N"
```

Use the directory passed to the writer. The collector checks identities,
worker count, completed and skipped updates and finiteness. Quote each
worker's values from `rank_checks`. For nonzero ranks, report missing fields
only from `missing_required_fields`. An empty list means the required fields
are present. A recorded zero differs from a missing field. Resolve every
item in `rank_gaps` against the original logs. In a disputed set the metric
table describes rank zero's claim only.

A framework with its own **single global summary** can instead use

```sh
python3 "$JOURNAL" "$RUN" report --result "$RUN/result.json"
```

Read `limits_met`, `independent_parity` and `native_step_observed` separately.
A true `limits_met` with shared model logic supports a component check only.
`initial_check_attempt` identifies the recorded pre-update comparison.
Read `initial_metric_checks` for that point and `metric_checks` for the
requested point. Copy each row's `display` for the measurement and its
actual bound. The values are decimal strings to preserve precision. Keep cosine similarity
separate from error metrics. Equal gradients can have cosine 1 and error 0.
Exit 0 means the supplied records agree. The helper cannot verify provenance,
numerical accuracy or real execution on its own. Inspect the evidence.
Exit 1 lists gaps to resolve, including disagreements among workers.
Exit 2 indicates invalid input or state, such as missing or mixed jobs.
Run `report` without `--result` for a partial summary, including for
non-training tasks. Its training assessment stays incomplete by design.

## Coordinate preflight checks

Pin the target as early as `start load --target "$RUN/target.json"` when
the scope is known. Keep that same target for parity and training. A load
attempt cannot prove either. Use `start smoke` for tiny exploratory updates and
`start train` for the real workload. Run the journal on the controller when possible. Check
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

For a Transformers-based Swift trainer, prefer the framework's normal
factory and training entry point. To trace an already initialized trainer,
wrap its existing call once with [training_checks.py](../scripts/training_checks.py)
on the import path.

```python
from training_checks import observe_swift_step

with observe_swift_step(trainer) as calls:
    output = trainer.train()
result["framework_calls"] = calls
```

Keep the original training arguments. If the pipeline owns this call,
wrap the existing delegate at the point it receives the trainer. Never
start a second training loop for tracing. The helper installs a temporary
callback, traces the first step from begin through end and removes the
callback on exit. Try one short `smoke` first. For other trainer APIs use
the step trace below. Constructing an object with `__new__` and calling
its loss method bypasses the trainer.

At the first completed update, save `step.json` with the actual revision,
config, shape, framework calls, update counts and observed training checks.
Verify loss, gradients, parameters, logging and load. Use the target
configuration for this first-step check. In a smaller diagnostic run
use a separate matching target. Before spending the rest of the run, check

```sh
python3 "$SKILL_DIR/scripts/evidence.py" --stage step --framework "$FRAMEWORK" \
  --target "$RUN/target.json" --revision "$REV" --result "$RUN/step.json"
```

An exit of 0 covers one observed step only. The test cannot establish
independent parity, later updates or process exits. For a failing step,
stop together, inspect the first divergence and replay the short test.

For a native step trace, add the skill's `scripts` directory to the worker's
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
   For other PPU components follow the hardware vendor's public package
   metadata or release documentation to its issue tracker. Verify the
   organization and repository against the affected component and pass that exact slug
   to `issue --repo`. Leave unknown owners unresolved. Never route a report
   solely by framework or hardware name.
3. Show a sanitized draft in the customer's language. **Ask the customer**
   “Would you like to keep this local, submit an issue, or contribute a PR?
   Which of the listed repositories and drafts do you approve?”
   Offer only applicable options. Wait for explicit approval before any
   public action. Exclude local paths, identifiers, logs, private sources
   and data. The helper never sends anything.
