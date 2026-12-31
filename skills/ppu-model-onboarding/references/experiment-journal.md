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

3. Set `N` to the returned `last_attempt.id`. Run the reviewed test in
   the assigned job. Never evaluate text from the journal or logs as shell
   code. If the scheduler returns an ID, attach it immediately.

   ```sh
   python3 "$JOURNAL" "$RUN" bind "${N:?}" --job "${JOB_ID:?}"
   ```

4. Check the actual backend, device, loaded code, first failing rank and
   worker exits. Save inputs, seed, effective flags, memory peaks and logs
   locally. Put the evidence location and observation in `OBS` and the next
   command with its pass criterion or reason to stop in `NEXT`. Use **one**
   finish command for the actual outcome. For example, after a device pass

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

Before the target run, adapt [target.json](../assets/target.json) in `RUN`.
Pin the minimum completed updates and a small comparable `config`. Keep
model revision, weights (`real`, `synthetic` or `random`), data (`real` or
`synthetic`), trainable scope, depth in blocks, workers, layout, dtype and
backend. Include relevant settings such as checkpoint revision, chunk size,
sequence length, packing, global batch, sharding and recomputation.

```sh
python3 "$JOURNAL" "$RUN" start train --target "$RUN/target.json" \
  --revision "${REV:?}" --command "${TEST:?}" --change "${CHANGE:?}"
```

Run, observe and finish as above. The first target is pinned across retries.
Keep proxy runs separate from acceptance. If the customer changes the goal,
use a new directory and carry forward applicable failure and retest criteria.

Fill a private copy of [result.json](../assets/result.json) from the
**observed** run. Leave unknown checks unset. Never copy the desired values
into observed fields to make a report pass.

| Field | Evidence to use |
| --- | --- |
| `attempt`, `revision`, `config` | Latest training ID and actual worker code and effective settings. Use the same keys, units and JSON types as the target. Subsequent device parity checks may supplement this run if they pass on the same revision and configuration. |
| `worker_exits`, `updates`, `skipped` | One integer exit per worker, completed optimizer updates and skipped updates. Include the last known failing step in the replay window. |
| `finite`, `parameters_updated`, `logging_ok`, `strict_load` | Boolean checks from finite loss and gradients, intended changes and frozen controls, native metrics through shutdown and strict checkpoint coverage for real weights. |
| `parity` | Tested revision and actual config, independent reference name, declared tolerance, and boolean checks for independence, outputs and gradients. Store measured errors locally. Test the effective chunk size and short tail. |

Use a reference independent of the converter's mapping. Intentionally swap
two distinct layers to prove the check detects it. A comparison at another
depth or chunk size covers only that case.

```sh
python3 "$JOURNAL" "$RUN" report --result "$RUN/result.json"
```

Exit 0 means the supplied records agree. The helper cannot verify provenance,
numerical accuracy or real execution on its own. Inspect the evidence.
Exit 1 lists gaps to resolve. Exit 2 indicates invalid input or state.
Run `report` without `--result` for a partial summary, including for
non-training tasks. Its training assessment stays incomplete by design.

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
