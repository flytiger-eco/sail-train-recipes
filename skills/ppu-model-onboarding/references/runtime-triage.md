# PPU training diagnostics

Start with the **earliest failure**, then check its peers. A collective timeout
can be the last symptom of a different rank's import error, compilation stall,
missing file or out-of-memory failure. Keep one local record per attempt.
Use the previous result to pick the next test.

| Record | What to capture |
| --- | --- |
| Reproduce | Code and image revisions, launch command, assigned topology, seed, input shape, dtype, backend and acceptance criteria |
| Observe | Earliest failing rank, phase and step, first error or numerical mismatch, peak memory, completed updates and worker exits |
| Act | One hypothesis, the change tested, the result on the same case and the next decision |

## Estimate before loading

Estimate bytes per rank and per phase. Use actual local parameter shapes and
placement. A global average hides replicated weights, uneven pipeline stages,
large embeddings and expert imbalance. Compare with usable capacity on each
allocated device, including headroom for workspaces and runtime variation.

| Term | How to estimate it |
| --- | --- |
| Resident weights | Local elements × **training** bytes per element, including replicated and frozen weights. Count tied storage once per device. Include temporary expansion during dequantization or loading. |
| Gradients | Local trainable elements × actual gradient-buffer bytes, plus separate reduction buckets when allocated. One billion FP32 gradients alone occupy about 3.73 GiB. |
| Optimizer | Account for master copies and each moment at its real dtype and sharding factor. Include lazy allocation on the first update and host RAM for offload. |
| Activations | Use local microbatch, local sequence length, saved layers, in-flight microbatches and recomputation policy. Measure a representative proxy if the schedule is unclear. |
| Transient allocations | Include peak live gathers, scores, probabilities, masks, communication buffers and allocator overhead. Track setup, forward, backward and update peaks separately. |

For RL, account for any colocated actor, reference, critic and rollout
workers. Include the generation cache and temporary weight synchronization
buffers. Sum allocations that overlap in time on the same device.

For FSDP, inspect the largest logical parameters **before wrapping**.
The checkpoint may split one embedding across many files. Its dense
gradient can still materialize in full on each worker before reduction.
Run this on the unwrapped model, including a meta-device model if available.

```python
from heapq import nlargest

sizes = ((p.numel() * p.element_size(), name, tuple(p.shape))
         for name, p in model.named_parameters() if p.requires_grad)
for size, name, shape in nlargest(5, sizes):
    print(name, shape, size / 2**30, "GiB at parameter dtype")
```

Recalculate at the actual gradient dtype. Compare with the failed allocation
and a phase trace. An equal size suggests a tensor to investigate. It cannot
identify the allocation by itself. Reserved but unused memory may be split
across blocks. For a sharded embedding, check repeated token IDs across
ranks, partitions with no hits and data-parallel scaling against an
independent dense result before crediting the memory change.

For a dense attention reference with batch 1, 32 local heads
and 4096 queries and keys, one FP32 score tensor takes
`1 × 32 × 4096 × 4096 × 4 / 2^30 = 2 GiB`. Probabilities or masks can coexist
with scores. A sparse algorithm with a dense reference can still hit this
peak. Estimate the actual kernel's intermediate shapes.

When the target cannot fit, identify the binding term before retrying. A small
proxy should retain the difficult paths. A real-weight truncation should keep
the original widths, representative layer types and valid dependencies.
Record retained blocks, missing features, trainable counts and any frozen
subset. Do not silently replace a full-size preset with a smaller one.

## Preflight the environment

- Use [PPU software discovery](ppu-stack.md) to resolve missing packages,
  incompatible builds or unknown image contents before changing model code.
  In the actual worker context check imported module locations and file
  digests against the pin plus intended patches. A stale bind mount can mask
  a correct image. Check each node after syncing a fix.
- If installation reports no matching version, distinguish unsupported Python
  or wheel tags from DNS, TLS, authorization and second-stage wheel fetch
  errors. Compare approved build and runtime access. Use a verified offline
  wheel set where appropriate. Keep access settings out of recipes.
- Check space and quotas for source, conversion, temporary files, caches and
  output under the actual run identity. Verify mount visibility and write
  access in the designated output area. For device initialization failures,
  check device access, runtime compatibility and user mapping with the
  operator. Do not elevate privileges to work around a failed probe.
- Recheck availability at launch, including memory and competing processes
  on assigned cards where `ppu-smi` is available. Respect the allocation.
  After a failed attempt verify that its workers and monitors have stopped.
  Leave other jobs untouched. Record per-rank exits and use fresh output
  locations for retries.

Run the bundled probe in a fresh process **before** the first inline
`torch.cuda.is_available()` call on an unfamiliar stack. On POSIX it checks
that the effective UID resolves in the container's user database before
importing PyTorch. Some builds can crash during device discovery when it
doesn't. If this check fails, use an approved mapped non-root identity
with access to the assigned device and writable output directory. Repeat
with the same image and card when available. Record any difference as an
environment finding. A crash alone cannot establish its cause. The CLI
routes native diagnostics to stderr so stdout contains just the JSON result.

## Probe the PPU stack

Use only the checks that apply to the workload, inside the authorized job
with its normal runtime and device visibility. Stop at the first failed layer.

| Layer | Small probe | What a pass establishes |
| --- | --- | --- |
| Runtime | Compare the assigned devices and free memory with `ppu-smi` where available. On PPU builds exposing `torch.cuda`, inspect the visible count and current device after the launcher binds the local rank. | Workers see the intended devices. Logical indices can differ from physical slots. |
| Compute | On the bound device multiply two 2 × 2 matrices of ones in the requested dtype, sum the output and run backward. Synchronize. Each output and each input gradient should be 2. | Device allocation, basic math and autograd work. This does not test model-specific kernels. |
| Framework | For a Megatron-LM-for-sail path, verify the actual `megatron.core` and `transformer_engine.pytorch` imports where used. Run one representative attention or expert block including backward. Confirm which kernel executed. | The chosen backend handles that shape, dtype and mask. Import success alone misses dispatch failures. |
| Communication | In a small job using the deployment's backend, sum one FP32 scalar of value 1 per rank. Every participant must see the group size. Repeat across the intended nodes before scale-out. For expert routing also test the relevant all-to-all with known destinations. | The tested process groups and operations work. On stacks using a PCCL compatibility layer, check the loaded library even when the API reports NCCL. |

For the compute row on a PPU build exposing `torch.cuda`, run the
[PyTorch probe](../scripts/probe_torch.py) inside one assigned worker.
Use its verified **logical** index and the requested `bf16`, `fp16` or
`fp32` dtype. Keep the scheduler's visibility settings intact. For another
API or precision, use the corresponding native test in that environment.

```sh
python3 "$SKILL_DIR/scripts/probe_torch.py" \
  --device-index "${DEVICE_INDEX:?Set the assigned logical index}" \
  --dtype "${PROBE_DTYPE:?Set the requested dtype}"
```

For a standalone launcher that advertises the local hostname, add
`--check-hostname` **before** launching the ranks, inside the same job
environment. It checks name resolution without printing the hostname.
It cannot prove connectivity. A `TCPStore` timeout before any worker
starts can indicate an unresolvable container name. For one node in a
single network namespace, use an approved resolvable local hostname or
an explicit loopback rendezvous address supported by that launcher.
Keep network isolation intact. Across network namespaces or nodes,
use a reachable coordinator instead. Replay the same worker entry
and distinguish failures before that entry from model failures.

On a nonzero exit, inspect the failure before running the model. On success,
check the reported device name and build against the allocation. The API
name alone cannot identify the hardware. Continue immediately to a changed
layer using the actual model code. This probe checks only a tiny matrix
product and both gradients. It loads no model, optimizer or process group.

If the eager block passes but a fused implementation fails, record the
smallest failing dimensions, dtype, strides, layout, selected backend and
software revisions. Keep the fallback explicit and recheck parity and memory
before using it. Do not copy compiler architecture flags, device capacity
assumptions or collective settings from a different PPU model.

## Isolate the failure

For an allocator failure use the [journal](experiment-journal.md#record-one-test)
with `--oom load`, `--oom forward`, `--oom backward` or `--oom optimizer`.
Follow one returned `memory_tests` item at a time. Compare per-rank peaks
and correctness before keeping the change. A timeout, device fault or
killed worker alone does not identify an OOM. Leave the cause open.

| Symptom | Discriminating check | Smallest useful next test |
| --- | --- | --- |
| Only some workers progress | Align timestamps for all ranks. Check the first exception, worker exit, CPU compile activity, I/O and the rank that emits step metrics, often the last pipeline stage. | Test a tiny collective in the same runtime. If compilation is active, warm a representative shape or try a supported eager path. Avoid increasing timeouts blindly. |
| OOM before the first forward | Separate checkpoint staging, module construction and distributed wrapping. Check dequantization, full gradient buffers and replicated tables. | Load one representative partition or test wrapping alone. Check actual sharding and allocated dtypes after framework validation. |
| OOM during backward | Compare saved activations, recomputed temporaries and gradient bucket allocation times on the failing rank. | Isolate one backward with the same packing, dtype and sharding. Verify gradient parity after each memory change. |
| OOM on first optimizer update | Check lazy moments, master parameters, flat buffers and offload staging. | Try supported optimizer sharding or approved CPU offload with host headroom. Verify optimizer type, precision and update parity. |
| OOM inside attention despite recomputation | Match the failed allocation in bytes to a gather, logits or mask shape. Outer recomputation can still recreate the full temporary. | If the operation allows independent query rows, test query chunks with intact key context, masks and positions. Bound saved intermediates per chunk. Compare outputs and gradients at the exact chunk size, including a short tail. |
| Recompute rejected or ineffective | Check combinations with packed metadata, context parallelism and multi-token prediction in the pinned code. A uniform group size of one can recompute every layer. | Run a tiny case with those exact options before loading weights. Verify the effective policy at each stage and measure the peak again. |
| Device fault followed by peer timeouts | Correlate the first failure with device memory, allocator peaks and runtime diagnostics. Low headroom is a hypothesis. | Retest a smaller authorized shape in isolation. If the fault persists with ample memory, reduce to a device or operator reproducer. |
| Finite loss but unexpected outputs | Verify a load actually occurred, global layer offsets, expert order, norm offsets, tokenizer, label shift and loss mask. | Compare intermediate outputs on a fixed input to locate the first divergent block. See [bridge checks](new-architecture-pitfalls.md#audit-the-bridge-independently). |
| RL reward stays near zero | Check training-to-rollout weight synchronization, conversion layout, chat template, sample decoding and reward parsing. | Inspect a known-answer synthetic example end to end and verify a policy update reaches rollout before scaling. |

For changing shapes, distinguish a new compilation from a stalled worker.
A persistent cache must be compatible with the software, architecture and
build options. Detect success from completed steps, expected parameter updates
and all worker exits. A log line about an optional checkpoint being skipped
does not establish that an optimizer update was skipped.

### When a watchdog reports a device assertion

An asynchronous fault can surface during a later event query. Preserve
the first worker error and restart the failed job in fresh processes.
For one diagnostic replay on a `torch.cuda` compatible build, place local
markers around a suspect operation with **no outstanding communication**.

```python
def mark(phase):
    print(rank, phase, "entered", flush=True)
    torch.cuda.synchronize()
    print(rank, phase, "complete", flush=True)

mark("before routing")
output = route(inputs)
mark("after routing")
```

Substitute the bound rank and actual operation. Avoid barriers or device
waits between matched sends and receives. Narrow the last failing interval
and check index ranges against local table sizes, empty selections, shape,
dtype and peer splits before dispatch. Compare with a small eager control.
Remove synchronization for the target replay. Report the reproducer and
remaining uncertainty before attributing the fault to a runtime component.

### Sample large gradients safely

Prefer a full comparison, streaming chunks if needed. When sampling is
acceptable, predeclare the tensors, active rows, positions and thresholds.
Match names, shard offsets and shapes on both sides. A missing gradient
differs from a zero gradient. Verify expected inactive parameters separately.
Compare both direction and magnitude for each role. A single global cosine
can hide scaling errors or a broken small layer.

On large tensors a floating-point grid can round the last index up to
`numel` before an integer cast. With the skill's `scripts` directory on the
Python path, use exact integer indices on a contiguous local gradient.

```python
from training_checks import sample_indices

ids = sample_indices(grad.numel(), 64)
index = torch.tensor(ids, dtype=torch.long, device=grad.device)
sample = grad.detach().view(-1).index_select(0, index).float().cpu()
```

Report the sample size and coverage. Choose extra probes for sparse rows
and experts that actually participated. A sample alone cannot establish
agreement for the remaining elements.

### Validate the comparison itself

Record individual metrics alongside aggregates, for example
`gradient.block0.gate.cosine`. The checker rejects reported `.cosine`
values outside [−1, 1] and negative `.relative_l2` values. A minimum
cosine can hide an invalid value on another tensor. Preserve the raw
measurements. Recompute dot products and both norms on the same vectors
using a higher-precision CPU reduction before attributing the discrepancy
to the model. Never clamp an impossible score into the passing range.

If gradients point in the same direction but differ in magnitude, compare
norm ratios with the parallel group sizes. Trace whether each operand
is already complete, replicated or a local contribution. Reducing an
already complete gradient across replicas can multiply it by the group
size. Verify the intended sum or mean on a small fixture.

### When a numerical check fails

1. Preserve the failing inputs, checkpoint, masks, labels, loss reduction,
   upstream gradient, precision and original limits. Inspect the **first**
   divergent tensor and layer. Compare output, loss and parameter gradients
   independently. High logit cosine similarity alone cannot establish that
   the update is correct. For softmax heads, compare the per-token spread
   with the rounding interval at the observed magnitude. Also inspect
   logits after subtracting each row's maximum in FP32. A large shared
   offset can dominate cosine similarity even when token ranks change.
   Keep the raw comparison alongside this diagnostic.
2. If the official reference fails to load, check versioned key renames
   against the installed module, including the output head and tied weights.
   Validate a one-to-one mapping and compare the corresponding gradient keys.
   Record any fallback and its independence from the candidate.
3. For mixed precision, compare both paths at the same training precision
   with identical rounding points. Then use a higher precision control to
   separate conversion error from a math or kernel discrepancy. Check
   scale-sensitive layers, autocast, accumulation and loss casts. Report
   maximum absolute error alongside normalized error and reference scale.
   For a CPU reference, move IDs, labels, masks, positions and backward
   seeds to its device. Move both detached results to a common device
   before computing errors. Test this on a tiny batch first.
4. If the original bounds fail, keep that verdict. A new noise estimate,
   a different baseline or a multiplier chosen after seeing the error is
   diagnostic evidence. Do not promote it to the original acceptance test.

## Measure a baseline

1. Freeze the model revision, task, data, precision, trainable subset, global
   batch, optimizer, layout and card count. Record effective settings after
   argument assembly. Record mock inputs, forced routing, eager fallbacks,
   offload and recomputation alongside the result.
2. Collect unprofiled per-step durations with checkpoint writes disabled.
   Separate compilation and setup from steady work. Choose a reproducible
   window and report stalls, excluded steps and the reason for exclusions.
   If repeated specialization persists, include its cost in a representative
   sustained rate. Use a separate stable-step trace to investigate bottlenecks.
3. Report median step time, window throughput, per-card throughput, peak
   memory by rank, the tightest stage, sampling method and interval. Device
   polling can miss short peaks. Include allocator peaks where available.
   Use a meaningful unit for the task, such as samples/s or rollout tokens/s.
4. For packed language workloads, sum **global non-padding tokens** across
   the measured steps and divide by the sum of their elapsed seconds. Count
   each sample once across replicas, pipeline and tensor partitions. Report
   supervised label tokens separately when masked. Divide the global rate by
   participating cards for the per-card rate. `GBS × sequence length` is
   nominal capacity unless every slot is occupied.

   For example, two steps on four cards with 6000 and 8000 real tokens over
   2 and 3 seconds give `14000 / 5 = 2800` tokens/s total, or `700` per card.
   If these two steps each had 10000 slots, the nominal rate would be
   `20000 / 5 = 4000` slots/s. For the same window, the ratio of nominal
   to real throughput is `sum(slots) / sum(real tokens) = 20000 / 14000`,
   about 1.43 times the real rate, or 43% higher. Show the calculation
   when comparing rates. An empty window or zero real tokens cannot
   support that ratio.

5. If the model's work is known, report model-accounted TFLOP/s/card as
   `sum(step FLOPs) / sum(step seconds) / cards / 10^12`. Document the
   operation count, actual lengths, active experts, frozen paths and backward
   assumptions. Separate model work from recomputation and hardware counters.
   Omit TFLOP/s when the work is unknown. Utilization additionally requires
   a matching hardware peak for the precision and execution path.
6. For an optimization claim, rerun the baseline around a single change.
   Compare final arguments, resolved config and an allowlist of relevant
   worker environment variables. Normalize timestamps, output paths and run
   IDs. Explain derived changes. If the intended switch was overridden,
   other inputs drifted or the difference is within baseline variation,
   withhold the speedup claim.
