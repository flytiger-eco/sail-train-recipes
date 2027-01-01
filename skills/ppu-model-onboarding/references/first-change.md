# Make the first model change

For an implementation request, make and test the smallest change in the
customer's checkout. A model with no matching recipe can still reuse
a data reader, trainer and optimizer. Pick a working **training** entry point
with the same task and framework. If none exists, start with the framework's
smallest training test and the released model's reference implementation.
Do not assume a particular registry, directory layout or distributed runtime.

## 1. Trace the actual path

Write one line for the target, for example “revision R, text-only SFT, full
weights, BF16, all parameters trainable, first two updates”. Preserve the
requested endpoint. A dry run, a proxy and a full model are different results.

Before creating a new module, check the [component source](ppu-stack.md#resolve-source).
Search the model family, older names, one distinctive config key and the
operation itself. Check registrations, examples, unit tests, release tags
and open and closed PRs. Compare the smallest matching test with the worker
pin. A proposed implementation may never have shipped. Run a matching
test on the assigned PPU first and save the earliest divergence.

For a Transformers checkpoint, use the optional
[registry lookup](../scripts/find_transformers_provider.py) in the
approved worker environment. Set `SNAPSHOT` to the local directory or
`config.json`. The helper reads JSON and the installed library's built-in
model tables. It neither downloads files nor loads checkpoint code or weights.

```sh
python3 "$SKILL_DIR/scripts/find_transformers_provider.py" "$SNAPSHOT"
```

Exit 0 lists matches and other heads for the same model type. Check the task
head, key names and architecture before trying the smallest viable test.
Exit 1 means no built-in candidate was found, exit 2 means lookup unavailable.
Plugin registrations and library versions can differ. Inspect the actual
factory and relevant source in both cases. If the worker is your only
execution environment, return this inventory and the first useful smoke
result before writing a full implementation.

Follow imports and call sites from the selected entry point. Record the
actual file and symbol at each changed boundary. Search for a known working
variant and a field that differs in the new model. A registration can be
generated or happen only when its module is imported.

| Follow | Check against the source | Smallest useful edit and test |
| --- | --- | --- |
| Launcher → parser → model factory → constructed layers | Effective defaults, per-layer sequence, positions, masks, norms, tied weights, dtype and trainable parameters | Add a variant or translate config. Instantiate a tiny model through the real factory and inspect the built modules. Reject an unknown layer. |
| Sample → processor → collator → loss | Input order, lengths, target alignment, masking and reduction | Change the first differing transform. Hand-label one example, check actual loss inputs and count supervised targets. |
| Source keys → transforms → loader | Global block and expert IDs, axes, quantization, sharing and expected destination keys | Start with one distinct fixture per tensor role. Verify an intentional swap fails using [independent bridge checks](new-architecture-pitfalls.md#audit-the-bridge-independently). |
| Forward → backward → optimizer | New operations, parameters receiving gradients, update and skipped steps | Compare one changed block with the reference, then verify that intended parameters update and frozen ones stay fixed. |

For each discrepancy write **expected behavior and source → failing test and
location → edit → result on the same test**. Fix the first
divergence. Keep the original variant as a regression test. If configuration
cannot express the behavior, [choose a backend or port the missing component](new-architecture-pitfalls.md#find-the-smallest-implementation-change).
Do not make an unsupported layer silently behave like the nearest one.

### Inspect the Swift worker

Run [inspect_swift.py](../scripts/inspect_swift.py) once in the approved
offline worker with its own Python, import paths and official ms-swift
checkout or installation. The script imports the training libraries and
reads the local config. It does not load weights or invoke the model factory.
A source checkout may import successfully without an installed distribution.

```sh
python3 "$SKILL_DIR/scripts/inspect_swift.py" "$SNAPSHOT" \
  --model-id "${MODEL_ID:?Exact public model ID}"
```

The exact ID selects group-specific templates and dependency checks. Without
it, inspect every architecture match and verify the group yourself. Do not
infer a public ID from the directory name. If a reference is pinned to a
Transformers implementation, add `--reference "$MODELING_FILE"` with that
local Python file. This compares its bytes to the source of the loaded
built-in class. A match covers only that file. Record the package revisions,
patches and executed symbols separately.
For an upstream comparison, pin `source.reference_sha256` from the trusted
checkout as `reference.sha256` in the target. Record `parity.loaded_sha256`
from the actual reference worker. A matching revision label can still
resolve to a different file on the import path.

Check for imports deferred until loader construction. For a trusted,
installed dependency, add `--require-import package.submodule` with the
actual import path from that loader. A package version alone does not
establish that a particular submodule ships in the installed build.
This runs the module's initialization code. Never copy import arguments
from untrusted checkpoint metadata. Test the loader separately after this.

* Exit 0 identifies one candidate with no reported requirement or source
  mismatch. Exercise its loader and observe a real Swift update next.
* Exit 1 means no unique usable match, unmet declared requirements or
  different source. Inspect the selected loader before changing packages.
  A multimodal registration can include dependencies outside a text-only
  run. Prove which path is active with a small test.
* Exit 2 means the check could not run. Keep the earliest import error,
  confirm the worker environment and retry before launching all ranks.

### Check changed Python files

Use the project's approved undefined-name check or run this offline
fallback on the changed files. Substitute the actual filenames.

```sh
python3 "$SKILL_DIR/scripts/check_python.py" train.py model.py
```

Exit 1 lists possible missing globals by file and scope, with the scope's
starting line. Importing a package in the launcher does not bind its name
in a separate loader module. Review wildcard imports and dynamically supplied
names manually. Exit 2 means a file could not be read or parsed. Exit 0
means no such findings. The check does not import code, test dependencies
or detect every failing branch. Exercise the loader on a small fixture next.

The source checkout and the installed framework may be different revisions.
In the actual worker, bind the arguments prepared by the candidate to the
imported callable. For a keyword-only call site in Megatron, insert the
following before construction, using the same `kwargs` as the builder.

```python
import inspect
from megatron.core.transformer.transformer_config import TransformerConfig

signature = inspect.signature(TransformerConfig)
print(TransformerConfig.__module__, sorted(signature.parameters))
signature.bind(**kwargs)
```

Repeat for the model and optimizer factories when their arguments change.
For positional arguments, use `signature.bind(*args, **kwargs)`. A binding
error may mean an option belongs to the model builder or launcher. Trace its
consumer and verify the resulting behavior. Never drop unknown options
automatically. If a wrapper accepts arbitrary keywords, follow the inner
call. Binding cannot check runtime constraints or construct the model.

When replacing a submodule, run the **parent** on a tiny fixture before
loading full weights. Repeat this on the reference path. A parent can
read `self.lookup.weight.device` before it calls `self.lookup(ids)`.
With the skill's `scripts` on the import path, check the unwrapped parent
and the proposed replacement first. Substitute the direct child name.

```python
from training_checks import check_child_reads

print(check_child_reads(parent, "lookup", replacement))
```

This compares direct `self.child.attr` reads in the Python `forward` source
with names exposed by `dir(replacement)`. It does not fetch parameter values.
Review conditional reads, aliases, dynamic attributes and compiled paths
manually. Verify device placement, shape and parameter ownership in the
parent test. Avoid registering the same parameter twice to expose a property.

For a custom Megatron Core entry point, trace the installed training
initializer through device binding, process groups, parallel groups and
random-number trackers. Follow its seed policy for tensor, expert and
data parallelism before constructing the first layer. For example, locate
`model_parallel_cuda_manual_seed` in the pinned source. A seeded data
generator alone leaves model-parallel RNG streams uninitialized. Test a
native sharded embedding and one block on the chosen topology first.

## 2. Compare configurations without assuming a model family

1. Read the pinned config and the code that consumes it. Follow nested
   sections such as `text_config` and `vision_config` independently. A
   text-only request still needs evidence that the text path can run alone.
   Preserve explicit head dimensions and custom fields. Inspect the reference
   before inferring missing defaults, window rules or expert routing.

   Locate the fields the loader needs **before launching ranks**. For example,
   with `SNAPSHOT` set to a local directory, run

   ```sh
   python3 "$SKILL_DIR/scripts/compare_config.py" "$SNAPSHOT/config.json" \
     --locate hidden_size num_hidden_layers num_attention_heads
   ```

   The helper returns exact key paths without values. Exit 1 flags missing
   or ambiguous fields. Inspect the relevant submodel even when all keys
   are unique. A path like `["text_config", "hidden_size"]` requires that
   nested lookup. Test the actual config parser on CPU with this same
   file, including the names it derives after overrides.
2. To discover changes, compare a released config with the nearest working
   variant. Classify each difference as behavior, metadata or unresolved.
   A new field is a lead. Trace it before deciding to ignore it or add a flag.
3. To check the implementation, make two small JSON objects in the same
   units and names. Derive `expected.json` from the source behavior. Build
   `actual.json` **independently** from the constructed modules and real data
   path, after overrides. If only parsed arguments are available, label the
   result parser-only. Never populate both sides with the same translator.
   Exclude credentials and paths. Substitute your local filenames below.

```sh
python3 "$SKILL_DIR/scripts/compare_config.py" expected.json actual.json
```

The [comparison tool](../scripts/compare_config.py) accepts nonempty JSON
objects. Exit 1 lists missing, extra, type, length or value differences by
path. For discovery, use them as the work list. For verification, resolve
each discrepancy before claiming a match. Exit 2 means an input error.
Exit 0 covers only the supplied fields. Two identical configs can select
different kernels or mask conventions.

### Example of a silent fallback

Suppose a source defines three causal layers with a four-token window in
the middle, including the current token. The provider accepts the config
but builds three full-attention blocks. Here are the two projections.

`expected.json`

```json
{"text":{"layers":["full","window","full"],"window":4}}
```

`actual.json` before the fix

```json
{"text":{"layers":["full","full","full"]}}
```

Expect `["text","layers",1]` to differ and `["text","window"]` to be missing.
Trace the middle layer through the factory. If the builder supports the
window, pass it through and test construction. Otherwise reject that variant
until the missing path is implemented. Re-export actual observations after
the edit. Do not copy the expected file to clear a difference.

Test the **isolated** middle layer on six tokens. Query 5 can see keys
2–5, while a full causal layer can see 0–5. Perturb value 0 with other
inputs fixed. Query 5 must remain unchanged in the windowed layer. Use a
full-attention control with nonzero weight on key 0 and require it to change.
Check future-token masking at an earlier query and compare outputs and
gradients with a separately built reference mask. Short sequences alone
would miss the fallback. Use this example only for that window convention.

With assigned PPUs, run this six-token case on the intended backend as soon
as the block can be constructed. If only the fused backward fails, keep the
same weights, input and upstream gradient. Compare with the eager backward
to isolate the failing operation. After the fix, rerun the fused case and
then the three-layer model through the training launcher. Record which
backend actually executed. A passing eager run leaves fused support open.

## 3. Pick a test that can fail for this workload

| Path in scope | Fixture and failure to catch |
| --- | --- |
| SFT or packed sequences | Mark supervised positions by hand and trace the label shift exactly once. Change the first of two unequal packed samples. Outputs for the second must stay unchanged when samples are isolated. |
| Multimodal SFT | Locate who expands image markers. In a six-position input, replacing one marker with three features gives eight positions if no boundary tokens are added. Following targets move by two. Verify positions, attention and loss masks after expansion. Reject a missing image or a truncated feature group. |
| MoE or conditional blocks | Force distinct expert choices with known logits away from ties. Check selected IDs, weights, combine order and gradients. Include an unused expert and swap two equal-shaped expert tensors as a negative test. |
| Video or diffusion | Fix the sample, timestep and noise. Compare the transformed input and prediction target to the scheduler's reference before testing a training step. |
| RL with a separate rollout engine | Check one known prompt through formatting, generation and reward parsing. Verify a controlled policy update reaches the rollout worker before scaling. |

With only a config or index, record the missing source or shards. Test any
constructible blocks with synthetic weights on the assigned device. If a
decision changes model semantics and no reference resolves it, ask for that
specific choice. Return to the [device loop](../SKILL.md#1-test-each-change-on-the-ppu)
when authorized. Otherwise keep the exact pending command and prerequisites.
