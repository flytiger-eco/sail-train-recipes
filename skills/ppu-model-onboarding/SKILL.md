---
name: ppu-model-onboarding
description: Find a compatible PPU software stack and adapt a training workload. Use for PPU package, wheel, Docker image and source selection, version mismatches, new architectures, checkpoint conversion, pretraining, SFT, multimodal or RL bring-up. Covers offline feasibility through a verified training step and baseline. For tuning an already validated workload, use the project's performance workflow.
---

# Bring a training workload to PPU

Start with the smallest test that can answer the user's question. Reuse the
customer's framework, launcher and deployment method when they support the
target. Keep each model's changes and evidence separate. No step here grants
permission to download data, allocate devices, change shared software or publish.

Keep the project as the working directory. Set `SKILL_DIR` to the absolute
directory containing this file. From the root of sail-train-recipes, use
`SKILL_DIR="$PWD/skills/ppu-model-onboarding"`. The bundled checks use
Python 3.9+ and the standard library. Keep their output local.

## Choose the starting point

| Request or current evidence | First action | Finish when |
| --- | --- | --- |
| Add a model or variant | Follow [the first local change](references/first-change.md) to compare configs, locate the edit and test it | Verify each changed path and the requested scope below |
| Missing environment, package, image or source | Follow [PPU software discovery](references/ppu-stack.md) | Return a sourced candidate for the target board with exact versions and any unresolved requirements |
| Feasibility only | Inspect config, stack, layout and memory on CPU | Report gaps, a capacity estimate or its missing inputs, and the next test |
| New checkpoint format | [Map and verify the bridge](references/new-architecture-pitfalls.md#audit-the-bridge-independently) | Check strict loading and independent parity for the claimed scope |
| Failed import, load, first step or scale-out | Locate the earliest failing rank and phase in [runtime triage](references/runtime-triage.md) | Reproduce the failure cheaply, then repeat the failed test with the fix |
| Contribution to sail-train-recipes | Also read [repository conventions](references/recipe-delivery.md) | The scoped recipe, tests and docs match the repository |

Reuse evidence only while its inputs still match. After a change, repeat the
affected checks and their dependents. Do not restart a successful download or
conversion just to debug a launcher.

## 1. Find a compatible PPU stack before porting

Recover the model revision, workload, reference implementation, data shape,
precision, trainable subset, PPU type/count and runtime versions from the
request and project. Confirm only missing choices that affect correctness,
cost or permission. Identify the requested end point, such as a proxy smoke,
full-weight SFT, or a measured baseline. Keep missing evidence explicit.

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
- Search the pinned providers, tests and upstream implementations. For each
  gap record **reuse, configure, port or implement**, the reason and the
  cheapest test. A working spec or config translation can eliminate a port.
  Check kernel support for this PPU, dtype, mask and backward path separately.
- For custom layers, quantization, pipeline splits or weight conversion, use
  [architecture and checkpoint checks](references/new-architecture-pitfalls.md).
  Keep an eager reference for new fused paths.

## 2. Reject expensive failures offline

1. Inspect the launcher before running it. A preview flag is safe only if the
   selected path exits before starting workers, services or downloads. Otherwise
   inspect statically. Check shell syntax, resolve defaults and parse the final
   arguments through a known side-effect-free parser when available.
2. Validate batch math, data geometry and **stage dependencies**. Check model
   and optimizer memory on the heaviest rank before staging large weights.
   Use [the memory worksheet](references/runtime-triage.md#estimate-before-loading)
   and, for fixed-batch Megatron, the [layout check](references/new-architecture-pitfalls.md#prove-the-layout-before-converting).
3. For a trusted local safetensors snapshot, run the bundled standard-library
   [inventory tool](scripts/inspect_checkpoint.py).
   Set `SNAPSHOT` to a local directory, index or single file.

   ```sh
   python3 "$SKILL_DIR/scripts/inspect_checkpoint.py" "${SNAPSHOT:?Set SNAPSHOT first}"
   ```

   A directory selects `model.safetensors.index.json` or `model.safetensors`.
   Add `--tensors` for a local name, shape and dtype inventory. The index
   routes names to files. Headers supply geometry. Investigate missing files,
   bad offsets and `unchecked_dtypes` before conversion. This reads no tensor
   payloads and cannot validate values or predict training memory directly.
   With just a safetensors index, add `--index-only` to list referenced
   files and all missing shards (exit 1 if any are missing). Even exit 0 in
   that mode proves only file presence. Run the full check once staged.
   For other formats use the pinned reader's metadata API.
4. Test config translation, invalid layouts and custom math on CPU where feasible.
   Compare forward and backward against an independent small reference. Report
   skipped tests. Without weights, continue local implementation and synthetic
   tests. With no device authorization, stop at offline evidence.

## 3. Prove one thing per run

Use an authorized, idle allocation. Check the image, mounts and available
space. Run the relevant [PPU probes](references/runtime-triage.md#probe-the-ppu-stack)
before loading weights or starting a distributed conversion.

| Test | What to run | Evidence to keep |
| --- | --- | --- |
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
with swapped layers. Without an independent comparison, mark parity pending.

## 4. Deliver the result

Give the user a reproducible entry point, prerequisites, exact changes and
their removal conditions. Include measured time spent by phase if available,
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
