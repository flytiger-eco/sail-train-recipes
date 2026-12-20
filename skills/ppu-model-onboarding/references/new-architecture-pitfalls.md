# New-Architecture Integration Pitfalls

Field notes from onboarding Qwen4-35B-A3B (hybrid GDN + full attention MoE VLM
with hyper-connections, a query-selected-attention indexer and hashed n-gram
per-layer embeddings) onto the Megatron-LM-for-sail stack on M890P. The
patterns generalize to any model whose components are not all covered by the
pinned framework commit.

## 1. Component gap analysis before code

- **Search upstream first.** Before writing any new component, search
  Megatron-LM main, Megatron-Bridge (`bridge.models.*`) and open/merged PRs for
  the model family or the closest algorithm, then start from that baseline with
  a minimal delta. Qwen4's gated-residual hyper-connection already exists
  upstream as Megatron-Bridge `GatedResidualHyperConnection` /
  `GatedResidualOutputMixer` (Qwen4-Exp / Qwen3.8-Flash-Next; Qwen4-35B-A3B is
  PR #10790) with the identical `sigmoid(W_up silu(W_down xn/n))` read gate and
  `2*sigmoid(W_inject xn/n)` write gate — port it instead of rewriting. The QSA
  indexer likewise has upstream work (chunked QSA block selection). Record the
  baseline commit/PR; a from-scratch rewrite of an existing component drifts
  from the reference and wastes effort.
- Classify every architectural component as reuse / configure / port-upstream /
  new-code against the pinned framework commit. Fetch the commit from the
  Dockerfile `ARG *_REF` — the default branch may lack the recipe interfaces
  entirely (e.g. `examples/multimodal_dev` exists only at the pinned dev commit).
- **Same name ≠ same algorithm.** The fork's `enable_mhc_connections`
  implements manifold-constrained hyper-connections (Sinkhorn doubly
  stochastic mixing); Qwen4's gated residual uses low-rank sigmoid stream
  mixing with per-stream injection. No configuration bridges the two — but the
  matching algorithm exists upstream (Megatron-Bridge gated-residual), so port
  that baseline rather than writing a new module from scratch. Verify by reading
  implementations, not by flag names.
- The safetensors index is the ground truth for which components exist:
  optional config fields may be unused, and large tables appear as
  `shard_0..N` entries that must be concatenated (Qwen4's n-gram table:
  128 shards × [1250028, 128] → [160003584, 128], ~41 GiB bf16).
- When the image's `transformers` lacks the model module, parse `config.json`
  with `json` and use the HF modeling file from transformers main as the
  semantic reference (download to local `refs/`, gitignored). Do not upgrade
  the image's transformers just to get `AutoConfig` — it can break the
  validated stack.

## 2. Custom hybrid-layer contract (fork)

- First-class `hybrid_layer_config_list` entries with `layer_type = <class>`
  route to custom layers; it is **mutually exclusive** with
  `hybrid_layer_pattern` at the HybridModel constructor (passing the pattern
  via CLI args is fine as long as the model constructor does not receive it).
- The stack validates custom layers: must keep the supplied `config` object
  and `layer_number`, retain `tp_group is pg_collection.tp`, and return a
  tensor with the **same shape as the input** (wide residual in → wide
  residual out).
- `invoke_custom_layer` forwards `attention_mask`, `rotary_pos_emb`,
  `packed_seq_params`, `padding_mask`, `input_ids` — token-dependent modules
  (n-gram hashing) need `input_ids`; it can be None in MTP stacks.
- **MoE spec helpers return builders, not ModuleSpecs**:
  `get_moe_module_spec(...)` returns an `MlpBuilder` protocol object — call it
  directly `builder(config=..., pg_collection=..., is_mtp_layer=..., name=...)`
  to get the MoELayer instance. Passing it to `build_module` fails with
  "'functools.partial' object has no attribute 'module'".
- `TransformerConfig` has **no `vocab_size`** — vocabulary lives on
  args/run-config tokenizer; model-semantic vocab (hash bounds etc.) should
  come from the parsed HF text config you attach to the config.

## 3. Rotary embeddings in custom attention

- `SelfAttention.forward` duplicates `rotary_pos_emb` into a
  `(q_freqs, k_freqs)` tuple before calling
  `_get_core_attention_extra_kwargs` — unpack `[0]` in the hook.
- mRoPE freqs arrive in two forms: raw 3-axis `[3, b, s, rot/2]` (fused path)
  or materialized angles `[s, b, 1, rot]`. Detect with `_is_raw_mrope_freqs`,
  convert with `_raw_mrope_freqs_to_emb`, then apply with
  `_apply_rotary_pos_emb_bshd` (all in
  `megatron/core/models/common/embeddings/rope_utils.py`). The unfused bshd
  path requires batch dims of 1 — fine for MBS=1 bring-up, document it.
- An indexer that reuses the main attention's positions applies rope to its
  own head dims (first `rot` channels) and uses **group-start positions** for
  pooled/compressed keys (`freqs[0::compress_ratio]`).

## 4. Norm conventions when mapping weights

- Zero-centered RMSNorm (`x*rsqrt(mean(x²)+eps)*(1+w)`, offset stored, init 0)
  vs plain gamma (init 1): HF plain-gamma norms map to fork zero-centered
  offsets as `w-1` (see the qwen35 bridge's
  `RMSNorm2ZeroCenteredRMSNormMapping`); norms that are zero-centered on both
  sides copy directly. Check each norm family separately against the HF
  source AND numerically after conversion — Qwen4's GDN gated norm is
  plain-gamma in HF (needs `w-1`), while its q/k, hyper-connection, PLE and
  indexer norms are zero-centered on both sides (direct copy).

## 5. Memory ledger and large tables

- DDP allocates an fp32 grad buffer per trainable parameter bucket: a 20.5B
  trainable embedding needs ~82 GiB of grad buffer alone and OOMs a 144 GiB
  card at wrap time even though bf16 weights fit. Bring-up options: freeze the
  table (disclose in README), bf16 grad accumulation
  (`--no-accumulate-allreduce-grads-in-fp32`), vocab-parallel sharding, CPU
  offload. Freeze is the fastest path to a green smoke; lift it before any
  quality claim about the trained table.
- Worked ledger (Qwen4 smoke, TP1/EP8, 8×144 GiB): ~58 GiB weights/rank
  (41 GiB frozen n-gram table + expert shard + replicated dense) + ~33 GiB
  fp32 grads + ~12 GiB sharded optimizer states + activations ≈ 141 GiB peak.
  Full recompute kept activations bounded; dense-mask reference attention is
  O(S²) but acceptable at 4K.

## 6. Bring-up iteration discipline

- Expect a fix chain, not one shot: the Qwen4 smoke needed five iterations
  (MoE builder protocol → config attribute → grad-buffer OOM → mRoPE
  materialization → rotary tuple unpack). Each failure was a distinct
  integration contract; static review of hook signatures against the pinned
  source before launching removes several of them cheaply.
- Random-init mock-data loss ≈ ln(vocab) is the expected healthy baseline
  (Qwen4: 12.52 vs ln(248320) ≈ 12.42); grad norm ~1, zero skipped/NaN steps.
  Real weights on random tokens still give high loss — verify loading by
  tensor-level spot checks across every component class, not by loss alone.
- Keep all model code recipe-local (subclass/override, no fork edits) so the
  case ships as patches + scripts without forking the framework.

## 7. Real-weight checkpoint bridge

- When the framework bridge targets a different model class than the recipe
  (prefix-parity risk), a recipe-local converter is cleaner: each rank builds
  its own model shard with the exact training layout, fills local
  params/buffers from HF safetensors (mmap, shard-by-shard), then collectively
  saves through the native `save_checkpoint` → `torch_dist`. Resharding on
  load is handled by dist-checkpointing; no manual per-rank file layout.
- Verify by **full tensor round-trip**, not by loss: strict native
  `load_checkpoint` (0 missing/unexpected keys) plus per-tensor comparison of
  every loaded param/buffer against the HF source after mapping (Qwen4:
  3432 tensors/rank exact, max abs diff 0.0, across all 8 ranks). Real weights
  on random mock tokens still give loss ≈ ln(vocab) — loss alone cannot prove
  the mapping.
- Shared-card contention can OOM a run that fits on idle cards: a competing
  process taking a few GiB pushed a ~141.7 GiB peak over the 144 GiB limit.
  `--grad-reduce-in-bf16` (halves the DDP grad buffer) is the quick headroom
  lever; re-check peak memory and disclose the grad precision in any numbers.
- Persist the Triton cache on local disk across runs (mount a host directory)
  — the first iteration otherwise pays minutes of cold JIT compilation.

## 8. Re-basing a recipe onto an upstream baseline

When the closest upstream baseline exists (§1), port it rather than rewrite.
Field notes from re-basing Qwen4 onto Megatron-Bridge `modeling_qwen4_exp`
(complete-block Core layout replacing 80 custom hybrid entries with 40 blocks):

- **Port the algorithm, not the fused kernel.** Upstream modules bundle a
  Triton/CUDA kernel with an eager reference (e.g. `grouped_rmsnorm`). On PPU
  port the eager FP32 reference — it is the parity oracle and matches the
  upstream eager forward exactly — and leave the fused kernel behind a guard/env
  the PPU stack skips. Split algorithm-vs-kernel within a single upstream module.
- **Diff the fork's caller kwargs against the reused Core subclass.** Reusing
  `HyperConnectionTransformerLayer` outside its usual mHC wrapper surfaced a
  `strict_runtime_validation` kwarg the subclass forward does not accept (the
  fork's `HybridStack.forward` passes it; the mHC wrapper normally absorbs it).
  Read the stack's layer-call site against the subclass forward signature, not
  just the module protocol; pop/absorb the mismatch recipe-side.
- **Config-field gaps are normal.** The pinned fork lacked several upstream
  dataclass fields (`mhc_gated_residual_rank`, `qsa_indexer_*`, `ple_*`). Attach
  them recipe-side as dynamic attributes and confirm Core's per-position
  `TransformerConfig.from_config` deep-copies `__dict__` so the clones carry them.
- **A structural re-base renames checkpoints → the bridge is part of the port.**
  The layout change renamed every parameter. Update the HF bridge mapping and
  re-run the FULL tensor round-trip (§7) as a mandatory gate of any structural
  refactor, not only new models; identical per-component exact counts before and
  after prove the rename preserved every weight.
- **A re-base breaks fork logging/metrics paths too.** The fork's native
  `training_log` counted MoE layers by the `E` pattern symbol; the complete-block
  layout (MoE inside every block, `moe_layer_freq=1`) has no `E` positions →
  `num_moe_layers=0` → the metrics tracker raised AFTER a successful step.
  Converter+verifier alone miss this. Run the full smoke through `training_log`;
  shim fork-layout assumptions recipe-side (idempotent, guarded), never by
  editing the fork.
- **Keep a CI-runnable CPU parity test.** Inline the upstream reference math and
  compare the ported pure-torch modules (fwd+bwd, selection bitsets, hash ids).
  Inlining keeps it runnable without gitignored `refs/` or the training stack;
  skip gracefully when torch is absent. This is the fast drift guard between
  full PPU round-trips.
- Keep the PPU delta minimal and explicit: GDN sigmoid-gate override, native
  mRoPE + BSHD MBS=1, the PPU-validated dense-mask sparse executor
  (`unfused_grouped_dsa_fn`) behind a selectable backend, and bring-up freezes
  (PLE table, QSA indexer) that match upstream practice.

## 9. Configure-existing / fork-native adaptations

Field notes from onboarding DeepSeek-V4.1-Flash, Kimi K3 and GLM-5.2 (8K varlen
THD) onto the same pinned fork. Unlike Qwen4 (a port), these were mostly
**configure-existing**: the fork already carried the model's components, so the
recipe delta was a config translator + a small spec factory + a bridge, not new
model code. The pitfalls are about discovering and safely reusing that native path.

- **The fork may already implement the model.** Grep the fork for the model name
  (comments reference it) and read its unit tests — they are the authoritative
  config reference and show the intended spec substitutions. Kimi K3's whole
  model-side delta collapsed to a ~20-line spec factory (the fork had KDA, NoPE
  gated MLA, AttnRes, latent MoE, SiTU, THD varlen); GLM-5.2 needed zero ported
  modules and zero fork edits. Default specs can carry IdentityOp traps (e.g. MLA
  latent norms) that are wrong for the new model — the fork's own parity test
  shows the fix.
- **"Fork has the model" ≠ "that path runs on PPU".** Verify the kernel backend's
  hardware arch map BEFORE building the recipe around a fork path. GLM-5.2's lite
  path matched the released config exactly but its DSA CuTe kernels are
  sm90/sm100-only and raised `Unsupported GPU compute capability (8, 9)` on
  M890P; the Core experimental-variant path with an eager backend
  (`--dsa-kernel-backend none`) was the PPU route. Check arch maps, not just
  config compatibility.
- **Auto-generated CLI hides flags from grep.** The fork generates a CLI flag for
  every `TransformerConfig` field (ArgumentGroupFactory); `grep -- '--kda-*'
  arguments.py` finds nothing. Check the config fields/factory before adding
  duplicate recipe args. A local parse-only argparse dry pass (no GPU) catches
  CLI-format traps cheaply: int-only `--rotary-base`, space-forbidding
  `--moe-layer-freq` pattern evaluator, `--no-rope-fusion` naming, MTP requiring
  `--position-embedding-type rope`.
- **Config-container proxying is a silent attach trap.** A wrapper config
  (`HybridModelConfig`) mirrors only DECLARED fields to the embedded
  `TransformerConfig`; new recipe fields attached to the wrapper never reach the
  model. Read `__setattr__`, then attach to `model_cfg.transformer` directly.
- **Spec factories run before recipe attach.** Config-aware spec factories resolve
  at config-construction time, before the recipe attaches version fields; guards
  must tolerate "attach pending" and re-check at module construction.
- **Subclass signatures mirror the FORK, not upstream.** The fork passes its own
  ctor/forward kwargs (`layer_config_list`, `vp_stage`, `padding_mask_by_layout`,
  `packed_seq_params_by_layout`, ...); upstream-ported signatures fail at
  `build_module` with TypeErrors far from the recipe. Diff the fork call site
  against the subclass signature (cf. §8 `strict_runtime_validation`).
- **Image fork divergence.** An image whose fork HEAD descends from the pin can
  still have divergent/inconsistent core files (a callee missing a kwarg its
  caller passes). md5-compare the imported files against the pinned clone; carry
  an exact checkout via `MEGATRON_LM_PATH` when they differ.
- **Bridge ground truth is a param-shape dump, not config-field guesses.** Audit
  both sides (fork name dump AND HF index) per component. `head_dim` may include
  the rope tail (full per-head width); dense layers may fuse the pre-MLP norm into
  `linear_fc1.layer_norm_weight`; MTP inner layers have their own prefix;
  non-persistent runtime buffers (`router.local_tokens_per_expert`) are not
  weights — keep the unmapped guard strict. `dump_model_names.py` settles all of
  this in seconds before writing the mapping.
- **Memory-blocked models: a partial-verification ladder, disclosed.** When full
  bf16 weights exceed one node (~1.4–1.5 TB ≫ 8×144 GiB), do NOT claim real-weight
  verification. Ladder: (a) proxy smoke on mock varlen; (b) synthetic-snapshot
  full-tensor round-trip in released names/dtypes (converter plumbing); optionally
  (c) truncated-N-block real-shard import — convert+verify first N blocks at real
  widths (per-tensor exact), then a loaded short train on a smaller N that fits
  with optimizer states. Fetch real shards via HTTP range reads from a verified
  mirror with a disk cache (failed converts re-download nothing). The full-size
  preset fails closed with the blocker message.
- **Eager sparse-attention score tensors belong in the ledger.** The dense-mask
  reference needs heads×S²×4 B scores ×~2 probs + a bool mask (~36 GiB/layer at
  8K/64 heads). Shrinking proxy head count (64→16, keeping head dims and indexer
  geometry released) is a bring-up lever to disclose, like freezes.
- **Shared-node etiquette.** Preflight `ppu-smi` for OTHER tenants' memory, not
  just disk. Contention caused both an OOM and a 600 s NCCL collective hang.
  Never kill other tenants' processes; shrink the proxy or wait for idle cards,
  disclose contention, and re-run perf when free. A tiny proxy rank can coexist
  with a large static allocation if free memory suffices.
- **Source-order launcher defaults bite.** Set variant defaults (`TRAIN_ITERS`,
  vocab) BEFORE sourcing shared `common.sh`, or the shared default silently wins;
  derive vocab from the config JSON, not a proxy default. Use bash-3.2-safe
  constructs (`while read`, not `mapfile`).
- **Sync before run.** The blocking failure can be a stale machine recipe copy
  reproducing a fix you already made locally. Sync edits to the machine and verify
  the shipped blob matches before launching.
- **The CPU parity test earns its keep immediately.** It caught an offset-0 clamp
  semantic gap (GLM indexer schedule), a bf16→fp32 upcast (DSV4 mHC projection),
  and MXFP4 dequant layout (Kimi) before any node run depended on them.
- **Varlen re-specialization stalls.** Packed microbatch-count changes re-specialize
  kernels → periodic multi-second stalls in early bring-up; report a steady
  window, not the wall-clock average, and disclose the stalls.