# Find a compatible PPU software stack

Use this guide when a customer needs an environment, an image, a package
or the matching source. Search by **component, release and board**. Keep
different boards and releases in separate rows. A lookup ends with evidence
and a recommendation. It does not authorize installation, pulling images,
running build scripts or accessing devices.

## 1. Identify the target

Start from the requested workload and any existing recipe or runtime.
Preserve working pins. Ask only for missing constraints that change the
choice. If the board or a required version is unknown, give conditional
candidates and identify the missing fact.

| Check | Evidence to use |
| --- | --- |
| Hardware | PPU model, supported SDK and driver range, host CPU architecture |
| User space | Target OS and libc, Python implementation, version and ABI, CUDA compatibility level where applicable |
| Framework | Exact PyTorch build including its local suffix, PPU SDK, communication library, required extensions |
| Workload | Training framework and revision, attention backend, dtype, optional RL rollout engine, relevant recipe pins |

Use the **target** environment. A laptop's compatible wheel tags do not
describe a Linux training container. In an existing target environment,
`python3 -m pip list --format=json` and `python3 -m pip debug --verbose`
can establish installed distributions and supported tags without importing
the training stack. Keep raw output local and report only relevant fields.

## 2. Choose a starting point

| Customer need | First lookup | If the first result is insufficient |
| --- | --- | --- |
| New training environment | [Docker catalog](https://www.flytiger-eco.com/download?businessType=DOCKER) and [documentation](https://www.flytiger-eco.com/docs_center/doc_list/index.html) | Compare standalone framework images with `llm` bundles and workload-specific variants |
| Add one dependency to an existing stack | [Package download center](https://www.flytiger-eco.com/download?businessType=PIP), then the [Python package index](https://pkg.flytiger-eco.com/artifactory/api/pypi/pypi_index/simple/) | Inspect the matching image's package list and release documentation |
| Missing feature, source patch or exact implementation | The recipe pin and [component source](#resolve-source) | Check tags, release notes and commit history for the first compatible implementation |

### Resolve an image

1. Look up the standalone component **and** the `llm` collection. A workload
   name can occur in a variant tag. For RL check the trainer and rollout
   engine together. Compare all runtime constraints in the first table.
2. Record the full `registry/repository:tag` from the listing, its digest if
   available, and the source page. Inspect the image's component manifest
   or documented package list. Check the recipe's later installs, removals,
   patches and mounted source overrides before describing the final stack.
3. Prefer a documented combination with the fewest changes to the target.
   If two compatible options differ, explain the trade-off. If the inventory
   is unavailable, mark those dependencies unverified. A base tag alone
   cannot establish the final training environment.

### Resolve a package

1. Confirm the distribution name and board support in the download center.
   Project names in the index are lowercase with runs of `-`, `_` and `.`
   normalized to `-`. For example, look up `transformer_engine` as
   `transformer-engine`. Retain full versions, including suffixes after `+`.
2. For a public package, run the bundled [index reader](../scripts/find_ppu_package.py)
   with `SKILL_DIR` pointing to the directory containing `SKILL.md`.
   It requests only the project's HTML listing
   and never follows artifact links. For an offline check, append
   `--index-file project.html` using a saved project page.

   ```sh
   python3 "$SKILL_DIR/scripts/find_ppu_package.py" torch --version 2.10.0
   ```

   Omit `--version` to list all indexed builds. A base version selects its
   local builds. A version containing `+` selects one exact build. Results
   include the filename, kind, Python requirement if listed and withdrawal
   flag. Ignore withdrawn builds for new deployments. Listing order carries
   no compatibility ranking.
3. For a wheel, compare the Python, ABI and platform tags with the target's
   supported tags. For example, `cp312-cp312-linux_x86_64` targets CPython
   3.12 with the CPython 3.12 ABI on x86-64 Linux. Then check the SDK,
   PyTorch and extension build matrix. Matching Python tags alone cannot
   establish accelerator compatibility.
4. An archive such as `.tar.gz` may be a source distribution or a downloader.
   Check the release page or documented artifact inventory for the actual
   wheel and matching platform. Do not execute package setup for discovery.
   If no wheel is confirmed, check compatible images for a bundled build.
   Report **wheel unverified** if still unresolved.
5. Distinguish a missing version on a readable page from a blocked request,
   a missing project page or an unreadable response. The helper returns 0
   for matches, 2 for no matching version or invalid arguments, and 1 on
   lookup failure. A saved index cannot establish current availability.

### Resolve source

Follow the recipe's component list. Start with the public project that
owns the layer in question.

| Layer | Public source |
| --- | --- |
| Tensor runtime and training extensions | [PyTorch](https://github.com/flytiger-eco/pytorch-for-sail), [Transformer Engine](https://github.com/flytiger-eco/TransformerEngine-for-sail) |
| Megatron | [Megatron-LM-for-sail](https://github.com/flytiger-eco/Megatron-LM-for-sail) first. Use [NVIDIA Megatron-LM](https://github.com/NVIDIA/Megatron-LM) only for a confirmed gap. |
| Swift | [Official ms-swift](https://github.com/modelscope/ms-swift) directly. Check the Megatron backend separately if used. |
| RL training | [veRL](https://github.com/flytiger-eco/verl-for-sail), [slime](https://github.com/flytiger-eco/slime-for-sail) |
| Rollout or inference used by the recipe | [vLLM](https://github.com/flytiger-eco/vllm-for-sail), [SGLang](https://github.com/flytiger-eco/sglang-for-sail) |

For Megatron record the SAIL revision, missing capability or incompatibility,
and the check that established it before falling back. A blocked lookup
leaves support unknown. Compare the smallest upstream change with the PPU
integration and verify it on the target stack before changing a pin.
Copy verified repository links exactly. Record the exact tag or commit.
Distinguish released code from development branches and snapshots. Verify that
the revision matches the package or image using release metadata. If there
is no public match, state the gap and retain the last supported combination.
Do not substitute an unrelated upstream binary or expose private sources.

## 3. Give a decision the customer can reproduce

Return one preferred route when supported. Include the target, exact artifacts,
public links, evidence date, compatibility checks, unresolved dependencies
and the cheapest next check. Keep these facts separate.

| Evidence | Supported statement |
| --- | --- |
| Dockerfile or recipe pin | Referenced by that recipe revision. Catalog presence and availability remain open. |
| Build result or repository commit | Built or present in source at that revision |
| Catalog entry or index filename | Listed for the specified release |
| Verified artifact access | Accessible under the conditions checked |
| Version matrix and image inventory | Documented match for the stated constraints |
| Recorded [PPU probes](runtime-triage.md#probe-the-ppu-stack) and workload checks | Tested on the named board for the exact operations exercised |

A failed lookup cannot prove that a package does not exist. A generic
matrix multiplication cannot validate a specialized kernel or a full
training path. When no combination is documented, identify the first
conflict and what evidence would resolve it.

### Worked example from a public recipe

The [Qwen3.5 benchmark Dockerfile](https://github.com/flytiger-eco/sail-train-recipes/blob/26aaf98cec9f143a5e4891073311d1c85b70c1a8/benchmark/mcore/qwen3.5/Dockerfile)
at that revision pins the following inputs. Treat them as a lookup example.
Recheck availability and board support for each deployment.

- Base image `pkg.flytiger-eco.com/docker_release/llm:sdk2.2.0-pytorch2.10.0-ubuntu24.04-cuda13.0-py312-20261008`
- Megatron-LM revision `2ef1b84ecefe0ab16ff0b7c4d7da9a03c8781aea`

The tag points to SDK 2.2.0, PyTorch 2.10.0, Ubuntu 24.04, CUDA 13.0 and
Python 3.12. Compare [torch builds](https://pkg.flytiger-eco.com/artifactory/api/pypi/pypi_index/simple/torch/)
for that release. A build marked for another SDK is not an interchangeable
candidate. If only archives are listed, preserve the recipe image as a
candidate and check its package inventory and board support before proposing
a replacement. No wheel, device test or training result follows from these
pins alone.
