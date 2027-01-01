---
name: ppu-model-onboarding
description: Adapt a training workload to PPU by testing changes on assigned devices as you go. Use for new architectures, checkpoint conversion, pretraining, SFT, multimodal or RL bring-up, and PPU package, image or source selection. Supports offline preparation without devices. For tuning an already validated workload, use the project's performance workflow.
---

# Bring a training workload to PPU

Start with the smallest test that can answer the user's question. Reuse the
customer's framework, launcher and deployment method when they support the
target. Keep each model's changes and evidence separate. No step here grants
permission to download data, allocate devices, change shared software or publish.

**For an implementation request, use the customer's assigned PPUs as soon as
the first relevant test is ready.** Run it, inspect the result, change one
thing and rerun the same case. Keep going within the agreed scope and time.
Do not wait for the whole port or a full checkpoint to test a changed block.
If the execution environment returns logs only after exit, send a small
first test, then use the result to choose the next one. A single script
can expose separate probe, load, parity and training modes.

When an operator runs your patch, stay within the available tools. Submit
one runnable change using the requested entry point and exact patch format.
Keep prose in a separate permitted file. Print a compact result with the
phase, rank, checks and first error before exit. Read the returned log
before changing the next stage. If a source file is missing, request its
public name and revision through the agreed channel.

When the user names a framework, start with its native model factory or
training schedule. Port one missing block inside that path. Keep a standalone
PyTorch implementation as a reference or reproducer. Before scaling up,
verify a native update, independent outputs and gradients on the assigned
devices. Save the result file even when the launcher exits successfully.

Keep the project as the working directory. Set `SKILL_DIR` to the absolute
directory containing this file. From the root of sail-train-recipes, use
`SKILL_DIR="$PWD/skills/ppu-model-onboarding"`. Both `.agents/skills` and
`.claude/skills` point to this checkout's `skills/` directory. The offline checks use
Python 3.9+ and the standard library. The optional device probe uses the
job's installed PyTorch. Keep outputs local.

For a port, start or resume the [experiment journal](references/experiment-journal.md)
in a private directory outside the repository. Use the same `RUN` for the
same model and goal. Set `FRAMEWORK` to `megatron`, `swift` or `other` and
`GOAL` to the requested endpoint. Run from the controller, once per test.

```sh
JOURNAL="$SKILL_DIR/scripts/onboard.py"
if test -f "${RUN:?Set a private run directory}/progress.sqlite3"; then
  python3 "$JOURNAL" "$RUN" resume --history
else
  python3 "$JOURNAL" "$RUN" init --framework "${FRAMEWORK:?}" --goal "${GOAL:?}"
fi
```

If a job is pending, locate it before starting another. The helper records
decisions and checks evidence. **Run the actual test** with the approved
launcher between `start` and `finish`. No journal command launches a job.

## Choose the starting point

| Request or current evidence | First action | Finish when |
| --- | --- | --- |
| Add a model with an authorized allocation | Start the [device loop](#1-test-each-change-on-the-ppu) and [trace the first change](references/first-change.md) | Verify the requested workload on the target devices |
| Waiting for authorized devices | [Implement and test locally](references/first-change.md). Switch to the assigned devices as soon as they are ready | Continue to the requested endpoint or report the access limit and next test |
| CPU-only request or no permission to use devices | [Implement and test locally](references/first-change.md). Stay on CPU even if devices are visible | Report CPU evidence and the first pending device test |
| Missing environment, package, image or source | Follow [PPU software discovery](references/ppu-stack.md) | Return a sourced candidate for the target board with exact versions and any unresolved requirements |
| Feasibility only | Inspect config, stack, layout and memory on CPU | Report gaps, a capacity estimate or its missing inputs, and the next test |
| New checkpoint format | [Map and verify the bridge](references/new-architecture-pitfalls.md#audit-the-bridge-independently) | Check strict loading and independent parity for the claimed scope |
| Failed import, load, first step or scale-out | Locate the earliest failing rank and phase in [runtime triage](references/runtime-triage.md) | Reproduce the failure cheaply, then repeat the failed test with the fix |
| Contribution to sail-train-recipes | Choose a [case template](references/recipe-delivery.md#choose-a-template-by-workload) under `benchmark/` or `best_practice/` | The case, its model guide and its tests agree on the launch and build paths |

Reuse evidence only while its inputs still match. After a change, repeat the
affected checks and their dependents. Do not restart a successful download or
conversion just to debug a launcher.

## 1. Test each change on the PPU

1. **Check the job.** Recover the allowed devices, execution environment,
   time or cost limit and target. Ask once for any missing permission
   needed to run. Inspect the customer's approved launcher
   and [check prerequisites for this run](#3-check-prerequisites-for-the-next-run).
   [Check placement and runtime](references/runtime-triage.md#preflight-the-environment)
   in the actual worker. A visible device alone grants no permission.
2. **Get a first result.** [Check changed Python files](references/first-change.md#check-changed-python-files)
   before spending a multi-rank launch on a missing import.
   Check the [source order](#2-resolve-the-stack-when-needed)
   before implementing a replacement. If the stack is untested, run the relevant
   [small probes](references/runtime-triage.md#probe-the-ppu-stack). Then run
   the smallest case that exercises the change on the PPU. Reproduce the
   old failure first when possible. If the model cannot build yet, test the
   risky operation in isolation while implementing the missing path.
   If no test reaches it, add a focused regression test to the customer's
   project and run it in the job. Confirm the intended backend executed.
   Before writing a decoder, inspect the worker's local registry. For a
   Transformers snapshot run `python3 "$SKILL_DIR/scripts/find_transformers_provider.py" "$SNAPSHOT"`
   there with `SNAPSHOT` set to the local model directory or config file.
   Test a matching implementation with a small load, forward and
   backward. Record the specific gap before replacing a supported path.
   Test a real block's forward and backward on synthetic inputs while
   independent checkpoint, data and deployment work continues.
3. **Edit and replay.** Find the [first failing phase and rank](references/runtime-triage.md#isolate-the-failure).
   Save the case, make one targeted change, verify the worker loaded it,
   and rerun with the same inputs, seed, precision, layout and tolerances.
   Inspect actual outputs, gradients or load coverage as applicable.
   Log the first failure and the exact next test. For confirmed memory
   failures, use `finish ... failed --oom` with the [failing phase](references/runtime-triage.md#isolate-the-failure).
   A new failure later in the run leaves that later phase open.
4. **Advance on evidence.** After a pass, integrate the change into the
   real entry point and [increase coverage](#4-verify-the-requested-workload).
   Continue through the requested endpoint without pausing for approval
   between in-scope tests. A successful probe or CPU test alone cannot
   complete a device port.

Use sections 2 and 3 as needed for the **next** test. Run independent CPU
checks while a job runs, keeping its code and inputs fixed. If the same
failure recurs, isolate a smaller case or test a different hypothesis.
Avoid unchanged retries. When time runs short, leave room to stop workers
and release resources as required by the scheduler. On lost access, preserve
the last result and continue offline. Resume from the first unverified case.

## 2. Resolve the stack when needed

Recover the model revision, workload, reference implementation, data shape,
precision, trainable subset, PPU type/count and runtime versions from the
request and project. Confirm only missing choices that affect correctness,
cost or permission. Identify the requested end point, such as a proxy smoke,
full-weight SFT, or a measured baseline. Keep missing evidence explicit.

**Source order.** Inspect what the worker imports. For Megatron, start with
[Megatron-LM-for-sail](https://github.com/flytiger-eco/Megatron-LM-for-sail).
Only after documenting a verified gap consult
[NVIDIA Megatron-LM](https://github.com/NVIDIA/Megatron-LM). For Swift go
directly to [official ms-swift](https://github.com/modelscope/ms-swift).
Apply the Megatron rule separately to its backend. Search implementations,
aliases, tests and open and closed PRs before writing missing code.

For a new environment, missing dependency or version conflict, consult the
[public software guide](references/ppu-stack.md) before writing patches.
Offline, use local pins and cached metadata. Mark live availability unverified.
Online, check the [package catalog](https://www.flytiger-eco.com/download?businessType=PIP)
against the [package index](https://pkg.flytiger-eco.com/artifactory/api/pypi/pypi_index/simple/).
Compare standalone and bundled [images](https://www.flytiger-eco.com/download?businessType=DOCKER)
with the target board and the recipe's pinned dependencies. For a lookup-only
request, return a sourced recommendation with its verification status and any
gaps. Stop there. Do not install, pull or launch.

- Inspect the released config, tokenizer/processor and actual checkpoint format.
  Match the host driver, PPU SDK, framework build, communication library and
  operator packages to the deployment. Check **imported** files against the
  intended pins and patches. Reuse a compatible public PPU image where possible.
- For a local Transformers snapshot and an installed Transformers runtime,
  use the [provider lookup](references/first-change.md#1-trace-the-actual-path)
  in the worker before implementing a substitute. A registry match is a
  candidate for a small load and execution test.
- For Swift, run [the Swift inspection](references/first-change.md#inspect-the-swift-worker)
  once inside the training environment. Check the loader, group requirements
  and the actual implementation used for the reference before scaling out.
- Search the pinned providers, tests and upstream implementations. For each
  gap record **reuse, configure, port or implement**, the reason and the
  cheapest test. A working spec or config translation can eliminate a port.
  Check kernel support for this PPU, dtype, mask and backward path separately.
- For custom layers, quantization, pipeline splits or weight conversion, use
  [architecture and checkpoint checks](references/new-architecture-pitfalls.md).
  Keep an eager reference for new fused paths.

## 3. Check prerequisites for the next run

1. Inspect the launcher before running it. A preview flag is safe only if the
   selected path exits before starting workers, services or downloads. Otherwise
   inspect statically. Check shell syntax, resolve defaults and parse the final
   arguments through a known side-effect-free parser when available.
   [Bind constructor arguments in the worker](references/first-change.md#check-changed-python-files)
   against the installed framework before starting all ranks.
2. Validate batch math, data geometry and **stage dependencies**. Check model
   and optimizer memory on the heaviest rank before staging large weights.
   Use [the memory worksheet](references/runtime-triage.md#estimate-before-loading)
   and, for fixed-batch Megatron, the [layout check](references/new-architecture-pitfalls.md#prove-the-layout-before-converting).
   Supply model-derived `--constraints` for cross-layer dependencies.
   Treat `not_checked` as unresolved until independently checked.
3. For a trusted local safetensors snapshot, run the bundled standard-library
   [inventory tool](scripts/inspect_checkpoint.py).
   Set `SNAPSHOT` to a local directory, index or single file.

   ```sh
   python3 "$SKILL_DIR/scripts/inspect_checkpoint.py" "${SNAPSHOT:?Set SNAPSHOT first}"
   ```

   A directory selects `model.safetensors.index.json` or `model.safetensors`.
   Add `--tensors` for a local name, shape and dtype inventory. The index
   routes names to files. Headers supply geometry. Investigate missing files,
   [inconsistent split widths](references/new-architecture-pitfalls.md#audit-the-bridge-independently),
   bad offsets and `unchecked_dtypes` before conversion. This reads no tensor
   payloads and cannot validate values or predict training memory directly.
   With just a safetensors index, add `--index-only` to list referenced
   files and all missing shards (exit 1 if any are missing). Even exit 0 in
   that mode proves only file presence. Run the full check once staged.
   For cached or mirrored HF weights, [verify the pinned file contents](references/new-architecture-pitfalls.md#verify-a-cached-hf-snapshot)
   before comparing numerical results. A matching index can still point
   at a different revision of a shard.
   Before rewriting a loader, distinguish learned weights from saved
   runtime buffers. Check all source names with the
   [loader trace](references/new-architecture-pitfalls.md#account-for-every-source-tensor).
   For other formats use the pinned reader's metadata API.
4. Test config translation, invalid layouts and custom math on CPU where feasible.
   Compare forward and backward against an independent small reference. Report
   skipped tests. Without weights, continue local implementation and synthetic
   tests. With no device authorization, stop at offline evidence.

## 4. Verify the requested workload

Use the smallest legal device count for each test. Exercise distributed
features on the required ranks. Check communication before distributed
conversion or scale-out. After a reduced reproducer passes, replay the
original failing case within the allocation.

| Test | What to run | Evidence to keep |
| --- | --- | --- |
| Changed path | One representative layer or data path on the intended backend, using synthetic inputs if necessary | Actual kernel, device, dtype, shape and independent output and gradient checks |
| Execution | Smallest legal topology, representative layers and data, typically two updates without saves | Forward, backward, optimizer update, native logging and clean exit on every worker |
| Loading, when required | Strictly load the requested checkpoint on the target layout, reject missing weights and random fallback | Source coverage, per-rank key counts, transforms, mismatches and serialization checks |
| Semantics | Compare a fixed batch with an independent implementation or trusted golden outputs | Input alignment, logits or task outputs, loss and relevant gradients against predeclared tolerances |
| Target workload | Restore the requested depth, features, trainable set, data and precision for a short run | Verified load when applicable, finite metrics, expected updates, skipped steps, peak memory and all exit codes |

Exercise the risky paths early, including packing boundaries, routing, vision,
recomputation or rollout. Use the smallest multi-device proxy when the feature
requires it. A full model need not fit on one node before a multi-node test.
If blocked, stop the affected path. Record what passed, what failed and the
smallest experiment that would resolve it. Never silently change precision,
freeze weights, disable modules or reduce the target size.

**Keep the claims separate.** A synthetic round-trip tests conversion plumbing.
A real subset covers only the layers tested. Full weights with frozen experts
are partial-parameter training. A strict load and a finite loss can both pass
with swapped layers. [Check for shared logic](references/new-architecture-pitfalls.md#review-shared-logic)
before accepting parity. Without an independent comparison, mark parity pending.

For a training goal, [pin the target, reference and numeric limits](references/experiment-journal.md#check-the-training-result)
**before the first comparison**. For upstream references, pin the trusted
file digest and compare it with the implementation loaded by the worker.
Use `check-parity` on the pending attempt
to catch misses before training. With separate workers, [check the result
file](references/experiment-journal.md#check-the-training-result) in the
worker and return it even on success. Keep the original limits after a
failure. Changing the reference, precision or tolerance starts a separate
experiment. Explain which original checks still fail.
Use the same input shape and candidate precision for the main output
and gradient comparisons as for training. Keep smaller cases and higher
precision checks as supplementary evidence. Collect exit codes outside
the worker after it stops. Pass them to `finish --worker-exits`.
For Megatron or Swift, [observe the requested framework during an update](references/experiment-journal.md#verify-the-training-path).
A distributed PyTorch loop launched by `torchrun` can run without using
either framework. Treat it as a proxy until the native path is exercised.
Replay at least through the latest known failing update, including native
logging and worker shutdown. Report the largest depth tested. An untested
larger model may still fit.

## 5. Deliver the result

Report the first failing device test, the change it motivated and the
measured result of its replay when applicable. Separate CPU, synthetic PPU,
real-weight and full-workload results. Give a reproducible entry point,
prerequisites, exact changes and their removal conditions.
Include measured time spent by phase if available,
the tested scope, failed or skipped checks and the highest-priority remaining
blocker. For each reported limitation, give a symptom, a discriminating test
and the next action. A partial result might read as follows.

> The proxy completed two updates. Four real blocks loaded with no missing
> keys. Independent logits and full-depth training remain unverified.
> Next, compare one fixed batch on the first block after the pipeline split.

Measure performance only if requested and the relevant correctness checks
pass. Follow [baseline measurement](references/runtime-triage.md#measure-a-baseline)
before starting a separate tuning pass. Keep evidence local. Share only
reviewed, sanitized summaries and portable commands using configuration
variables. Exclude private identifiers, endpoints, credentials, host paths,
raw logs, traces, datasets and weights from deliverables.

**End a port with PPU findings**, even on a partial port. Run
`python3 "$JOURNAL" "$RUN" report` (add `--result` for training).
Review every failed attempt,
summarize impact, repro, fix or workaround, and retest status by priority.
If none were confirmed, say so. Then [ask the customer](references/experiment-journal.md#offer-a-contribution)
whether to keep the result local, file an issue or contribute a PR to the
relevant Flytiger or PPU component maintainer's public repository. Name the
verified owner and repository in the question. Wait for approval of the
destination and content before any external action.
