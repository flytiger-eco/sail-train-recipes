# Architecture and checkpoint checks

Use the sections that match the change. Keep the original checkpoint read-only
and put converted outputs under a distinct, versioned destination.

## Find the smallest implementation change

Build a table with one row per component that differs from the nearest recipe.
Include the source behavior, available implementation at the image pin, gap,
chosen action and independent test. Inspect the actual module and its tests.
A matching flag or model name can hide a different algorithm.

| Observation | Action | Cheap check |
| --- | --- | --- |
| Provider already covers the model | Translate config and select the intended layer spec | Compare resolved layer sequence, active norms, gates and parameter counts with a small reference |
| Architecture exists but fused backend rejects the PPU, mask or layout | Select a supported reference backend first | Compare a tiny forward and backward for the actual dtype, mask and layout |
| Upstream implements the math but the pinned runtime lacks it | Port only the missing component, preserve attribution and record the upstream revision | Compare outputs, gradients and discrete selections such as expert or top-k indices |
| A genuinely new operation is required | Implement a recipe-local reference with explicit shape and dtype checks | Exercise boundaries, empty groups and non-divisible tails before optimizing |

If a config class is missing, inspect the released JSON and matching reference
code first. Avoid a stack-wide upgrade or enabling remote code just to inspect
a config. A model name alone cannot establish the mask convention, position
encoding, normalization or quantization scheme.

## Inspect the real integration boundary

- **Options disappear or are rejected.** Inspect generated flags as well as
  literal argument definitions. Compare the final parsed config with the
  model instance. A wrapper may forward only declared fields, a spec factory
  may run before later assignments, and a cloned config may drop overrides.
  Check integer versus float arguments and list serialization in the parser.
- **Layer construction fails.** Follow the pinned caller into the constructor
  and forward method. A builder may return a module directly while a spec
  requires a factory. Check process groups, layer numbering, hidden width,
  input IDs and packed metadata. Reject unsupported nonempty layout state
  instead of silently dropping unfamiliar arguments.
- **One shape passes but another drifts.** Check paired query/key rotary inputs,
  raw multimodal axes versus expanded angles, compressed-key positions,
  padding and sequence boundaries. Test two unequal packed sequences and
  confirm that the second cannot attend to the first. Check vision patch
  and merge divisibility, image markers and remaining text budget.
- **The first step finishes but logging fails.** A custom block may hide MoE
  layers from a metric that counts pattern symbols. Recheck layer counts,
  loss normalization and native logging through the last step after a refactor.

## Prove the layout before converting

For a conventional Megatron layout with fixed accumulation, let `W` be the
number of training workers. Check these assumptions against the pinned
implementation. Dynamic packing and other parallel schemes may differ.

- Require positive dimensions and integral `DP = W / (TP × PP × CP)`. Check
  `GBS = microbatch_size × accumulation_steps × DP`. Expert parallelism (EP)
  may reuse data-parallel ranks. Do not divide the batch by EP again.
- Check expert tensor parallelism (ETP), `W % (ETP × EP × PP) == 0` where
  applicable, and expert ownership. Validate head, group and vocabulary
  divisibility as implemented. Check the stack's FSDP and pipeline constraints.
- Draw the ordered **global blocks**, their sublayers and dependencies. Include
  embeddings, output head and auxiliary prediction layers. Shared keys, index
  selections or residual state must stay with their consumers unless a tested
  inter-stage transfer exists. Check virtual pipeline chunks too. Choose a
  legal non-uniform split if necessary and size the heaviest stage.
- A stage-local layer index can restart at zero. Record the source block,
  sublayer, pipeline stage, virtual chunk, expert and tensor slice for each
  destination. Derive offsets from the actual partition. For a split of
  3 + 5 blocks, stage 1's local block 0 maps to global block 3. A formula
  based on half the total would silently select block 4. Reject out-of-range
  indices. Verify that every expected block is covered exactly as intended,
  including any deliberate weight sharing.

For the fixed-batch case, run the [layout check](../scripts/check_megatron_layout.py)
with the **resolved** sizes. For ordinary contiguous decoder partitions,
also pass the expected depth and the observed source IDs in local order,
one list per stage. Read the IDs from the loader's mapping. Recalculating
them from the intended split could hide a converter bug.

```sh
python3 "$SKILL_DIR/scripts/check_megatron_layout.py" \
  --world-size 16 --tp 2 --pp 2 --cp 1 --ep 4 --etp 1 \
  --micro-batch 2 --accumulation 6 --global-batch 48 \
  --layers 8 --stage-blocks 0,1,2 3,4,5,6,7
```

Expect DP 4, computed batch 48 and no errors. Changing accumulation to 3
gives 24. Replacing the second list with `4,5,6,7,8` must flag stage 1,
local 0. Exit 1 means inconsistent inputs, 2 means invalid arguments.
Omit both expert flags for dense models.

Batch arithmetic alone leaves `model_constraints` at `not_checked`. Read
the pinned layer constructor and forward pass. For each global block, list
the source of each reused tensor or selection. If the runtime cannot send it
across stages, add a `[producer, consumer]` pair to `same_stage`. Put blocks
requiring stage-zero inputs in `first_stage`. Take `stage_sizes` from the
planned split independently of the loader. Use zero-based IDs and omit
inapplicable fields. For example, save this as `$RUN/rules.json`.

```json
{"first_stage":[3],"same_stage":[[2,3],[4,7]],"stage_sizes":[4,4]}
```

```sh
python3 "$SKILL_DIR/scripts/check_megatron_layout.py" \
  --world-size 16 --tp 2 --pp 2 --cp 1 --ep 4 --etp 1 \
  --micro-batch 2 --accumulation 6 --global-batch 48 \
  --layers 8 --stage-blocks 0,1,2,3 4,5,6,7 --constraints "$RUN/rules.json"
```

This split passes the supplied rules. Repeat with the earlier 3 + 5 split
and the same rules. Expect three errors for size, block 3 placement and
its dependency on block 2. Use a known bad split to test each new rule set.
When a split fails, replan boundaries or sharding, recompute accumulation
at fixed global batch and repeat before converting weights.

The script checks only supplied constraints. Confirm completeness against
the framework's own validator or a tiny model build. For virtual, shared or
non-contiguous layouts omit the block and constraint flags and verify those
mappings separately. Check ownership, actual transfers, physical weights
and peak memory independently. Use the scheduler's own rules for dynamic
batches and other frameworks.

## Audit the bridge independently

1. Inventory the source. The safetensors index contains filenames for keys.
   Read dtype and shape from each shard header using the
   [offline inventory](../scripts/inspect_checkpoint.py). Its index mode
   expects shard basenames alongside the index. A single-file check covers
   only that file. Missing shards, overlapping byte ranges and truncated
   payloads must be resolved before conversion. Check trusted checksums
   separately when available.
2. Inspect the actual target module before training wrappers obscure names.
   Use the smallest representative instance or supported meta-device
   construction. This PyTorch snippet runs inside the model builder with
   `model` bound to the local module. Keep its output local.

   ```python
   for name, value in model.state_dict(keep_vars=True).items():
       if hasattr(value, "shape") and hasattr(value, "dtype"):
           print(name, tuple(value.shape), value.dtype, value.requires_grad)
   ```

   Inspect tied parameters, persistent buffers and extra state separately.
   Exclude transient counters deliberately. A distributed checkpoint may use
   different global names from the local state dictionary.
3. Map every consumed source key and expected destination. Record splits,
   concatenation axes, order, transposes, padding, aliases, dtype conversions
   and intentionally omitted components. Sort numbered shards numerically.
   Check fused QKV ordering, grouped versus interleaved heads, gate/up order,
   routed versus shared experts and auxiliary layer prefixes.
4. Validate each normalization convention. When the source applies gamma and
   the target applies `1 + offset`, store `gamma - 1`. Copy directly when the
   conventions match. Verify required FP32 buffers after mixed-precision
   wrapping. For packed weights, test nibble order, block scales, axes and
   tails against an independent dequantizer before extrapolating to a shard.
5. Reload through the training loader on the proposed topology. Require
   nonzero expected coverage, no unexplained missing, unexpected or unmapped
   keys, and successful exit on every worker. Compare every covered tensor
   after its documented transformations. Use exact matches for lossless
   copies and a justified error bound for lossy conversions. Report the
   denominator, mismatches and maximum error. Replicas can inflate counts.
6. Cross-check against a **separate source of truth**. A converter and verifier
   that share an indexing function can agree on the wrong layer. Use a fixture
   with distinct known values per layer and expert. Check both sides of every
   stage boundary from an independently written expectation. Deliberately
   swap two equal-shaped blocks and require detection. Then compare a fixed
   reference batch with dropout controlled, matching masks, token IDs, seed,
   reduction and precision. Check task outputs, loss and relevant gradients.
   A synthetic fixture alone cannot certify real-model parity.

After a structural change or resharding, regenerate the affected mapping,
verify the new load plan and rerun parity and native logging. For resume
support, also restore optimizer, scheduler, step, random state and data
position. Compare the next update with an uninterrupted control.

## Account for every source tensor

When a strict load reports extra keys, compare the checkpoint inventory
with the source module's parameters and buffers at the pinned revision.
Some releases save causal masks, masking constants or rotary frequencies
that a newer loader recreates. A name ending in `bias` can also be a learned
weight. Never filter all tensors with a matching suffix or disable strict
loading. Preserve the original failure as a regression test.

1. Trace each source name actually read for a target parameter or persistent
   buffer. Record a split or reused source once. Collect the union across
   ranks and check destination coverage separately.
2. For each regenerated buffer, verify the full name, type, shape and
   contents against the implementation. Compare the actual triangle and
   mask convention, scalar or frequency values. If a buffer differs,
   resolve it before training. Never use the same filter to drop unknown
   keys from both the loader and the reference.
3. Export the loader trace as `$RUN/coverage.json`. Use the shape and
   safetensors dtype of the original buffer and a local comparison record.

```json
{
  "loaded": ["unit.weight", "unit.bias"],
  "regenerated": {
    "unit.mask": {"shape":[2,2],"dtype":"BOOL","verified":true,"evidence":"mask test, all four entries equal"}
  }
}
```

```sh
python3 "$SKILL_DIR/scripts/inspect_checkpoint.py" "$SNAPSHOT" --coverage "$RUN/coverage.json"
```

Exit 1 flags missing or unknown names, invalid buffer records or inventory
errors. Exit 0 checks the supplied trace against headers only. Inspect the
value comparisons and strict target load independently. In a negative
control, swap each pair **once** and assert that the fixture actually
changed before expecting the comparison to fail.

## Decide which files each node needs

Use the actual reader's load plan for the **target** topology. With shared
storage, verify every worker can read the same completed revision. With
node-local storage, ensure each node can read all required global metadata,
common state and payload shards. A stage that fits on one node may need
only local payloads. A replicated parameter saved once can require peer files
even when all local expert shards are present.

Use trusted framework APIs to enumerate dependencies. If the reader cannot
list them, stage the complete approved set when storage permits or use shared
storage. Verify a manifest of relative names, lengths and available checksums
per node, excluding partial files. Resume interrupted transfers into temporary
files and rename only after verification. Require a strict load on every rank
before training. Never assume metadata alone is enough or blindly replicate
every shard across all nodes.
