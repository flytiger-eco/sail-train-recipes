"""Rebuild the expert conditioning and score the recorded SDE trace with gradients."""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

BP = Path("/opt/alpagym/sources/runtime")
A15_SRC = "/opt/alpagym/sources/alpamayo15_source/src"
ALPAGYM = Path("/opt/alpagym/sources/alpagym_source/packages")
for _sub in ("runtime/src", "host/src", "plugins/src", "alpasim_configs/src"):
    sys.path.insert(0, str(ALPAGYM / _sub))
if A15_SRC not in sys.path:
    sys.path.insert(0, A15_SRC)
sys.path.insert(0, str(BP))

import torch  # noqa: E402

try:
    from transformers import DynamicCache
except ImportError:  # transformers moved it across versions
    from transformers.cache_utils import DynamicCache

from alpamayo1_5.config import Alpamayo1_5Config
from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5
from alpamayo1_5.models.token_utils import (  # noqa: E402
    replace_padding_after_eos, to_special_token,
)
import _clrl_sde as SDE  # noqa: E402

__all__ = ["Alpamayo1_5Config", "Alpamayo1_5", "HEAD_PREFIXES", "PROC8",
           "freeze_head_trainable", "rebuild_conditioning", "trace_velocities", "rescore"]
PROC8 = Path("/assets/processor")
HEAD_PREFIXES = ("expert.", "action_in_proj.", "action_out_proj.")


def build_cache(legacy_kv):
    """Fresh DynamicCache over the (constant, detached) prompt KV tensors.

    Rebuilt per step_fn call (DRaFT draft build_cache): reusing one cache across
    calls -- the eval crop() pattern -- threads each call's autograd graph into
    the next via the cropped views and blows up on backward.
    """
    try:
        return DynamicCache.from_legacy_cache(legacy_kv)
    except Exception:
        cache = DynamicCache()
        for i, (k, v) in enumerate(legacy_kv):
            cache.update(k, v, i)
        return cache


def make_step_fn(model, ctx):
    """Released alpamayo1_5 step_fn, cache-rebuilding variant (DRaFT draft)."""
    n_tok = ctx["n_diffusion_tokens"]

    def step_fn(x, t):
        b_star = x.shape[0]
        emb = model.action_in_proj(x, t)
        if emb.dim() == 2:
            emb = emb.view(b_star, n_tok, -1)
        cache = build_cache(ctx["legacy_kv"])
        out = model.expert(
            inputs_embeds=emb,
            position_ids=ctx["position_ids"],
            past_key_values=cache,
            attention_mask=ctx["attention_mask"],
            use_cache=True,
            **ctx["forward_kwargs"],
        )
        h = out.last_hidden_state[:, -n_tok:]
        return model.action_out_proj(h).view(
            -1, *model.action_space.get_action_space_dims())

    return step_fn


def freeze_head_trainable(model):
    """VLM frozen; action head trainable — requires_grad flags ONLY.

    No dtype cast here: cosmos FSDP2 casts params to param_dtype (bf16) at
    fully_shard time, so a post-hoc ``p.data = p.data.float()`` on head params
    makes the fused AdamW param group dtype-heterogeneous and crashes
    optimizer.step (Tensors of the same index must be ... same dtype). The
    official reasoning_vla freeze also only touches requires_grad.
    """
    head_params, n_frozen = [], 0
    for name, p in model.named_parameters():
        if name.startswith(HEAD_PREFIXES):
            p.requires_grad_(True)
            head_params.append(p)
        else:
            p.requires_grad_(False)
            n_frozen += 1
    return head_params, n_frozen


# ------------------------------------------------------- conditioning rebuild
def rebuild_conditioning(model, payload, device):
    """Rebuild the EXACT rollout expert conditioning from the captured payload.

    The VLM is frozen, so a single no_grad forward over the captured CoT ids
    reproduces the rollout's prompt KV (constant w.r.t. the head). position_ids /
    attention_mask use the model's OWN helpers with the captured rope_deltas, so
    the layout is byte-identical to sample_trajectories_from_data_with_vlm_rollout.
    """
    mi = payload["model_input"]
    td = {k: v for k, v in mi["tokenized_data"].items()}
    prompt_ids = td["input_ids"].to(device)
    prompt_mask = td.get("attention_mask")
    gen_ids = payload["vlm_generated_ids"].to(device)          # [1, L_full] raw
    rope_deltas = payload["rope_deltas"].to(device)            # [1, 1]
    L_full = gen_ids.shape[1]
    L_prompt = prompt_ids.shape[1]

    # Full-sequence attention mask: prompt mask + ones over the generated CoT.
    if prompt_mask is not None:
        prompt_mask = prompt_mask.to(device)
        cot_mask = torch.ones(1, L_full - L_prompt, dtype=prompt_mask.dtype, device=device)
        full_mask = torch.cat([prompt_mask, cot_mask], dim=1)
    else:
        full_mask = torch.ones(1, L_full, dtype=torch.long, device=device)

    vlm_kwargs = {k: v.to(device) for k, v in td.items()
                  if k not in ("input_ids", "attention_mask")}
    eos_token_id = model.tokenizer.convert_tokens_to_ids(to_special_token("traj_future_start"))
    pad_token_id = model.tokenizer.pad_token_id

    # Frozen-VLM prefill over the RAW captured ids (actual generated tokens, as
    # generate's cache holds); padding replacement only affects the offset below.
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        out = model.vlm(
            input_ids=gen_ids, attention_mask=full_mask,
            use_cache=True, **vlm_kwargs,
        )
    cache = out.past_key_values
    prefill_seq_len = cache.get_seq_length()
    legacy = []
    for layer in range(len(cache)):
        k, v = cache[layer]
        legacy.append((k.detach(), v.detach()))

    replaced = replace_padding_after_eos(gen_ids.clone(), eos_token_id, pad_token_id)
    offset = model._find_eos_offset(replaced, eos_token_id, device, warn=False)
    n_diff = model.action_space.get_action_space_dims()[0]
    position_ids, attention_mask = model._build_expert_pos_ids_and_attn_mask(
        offset=offset, rope_deltas=rope_deltas, kv_cache_seq_len=prefill_seq_len,
        n_diffusion_tokens=n_diff, b_star=gen_ids.shape[0], device=device,
        prefix_mask=prompt_mask,
    )
    forward_kwargs = {}
    if model.config.expert_non_causal_attention:
        forward_kwargs["is_causal"] = False
    return {
        "legacy_kv": tuple(legacy),
        "position_ids": position_ids.detach(),
        "attention_mask": attention_mask.detach(),
        "forward_kwargs": forward_kwargs,
        "n_diffusion_tokens": n_diff,
        "prefill_seq_len": prefill_seq_len,
        "L_prompt": L_prompt, "L_full": L_full,
        "offset": int(offset[0].item()),
    }


def trace_velocities(model, ctx, samples, ts, grad: bool):
    """Recompute the expert velocity at each recorded SDE state.

    samples [1,T+1,64,2], ts [1,T+1] -> velocities [1,T,64,2] (fp32). The expert
    forward runs under bf16 autocast; the SDE math downstream is fp32.
    """
    step_fn = make_step_fn(model, ctx)
    T = samples.shape[1] - 1
    ctx_grad = torch.enable_grad() if grad else torch.no_grad()
    vels = []
    with ctx_grad, torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(T):
            x_i = samples[0, i].unsqueeze(0)                      # [1,64,2]
            t_i = ts[0, i] * torch.ones(1, 1, 1, device=samples.device)
            vels.append(step_fn(x_i, t_i))
    return torch.stack(vels, dim=1).float()                       # [1,T,64,2]


def rescore(model, sde, ctx, payload, device, ref_vel=None, grad=True):
    """new_logprob (+ KL vs ref) for one recorded replay row."""
    samples = torch.as_tensor(payload["samples_list"], dtype=torch.float32,
                              device=device).unsqueeze(0)         # [1,T+1,64,2]
    ts = torch.as_tensor(payload["timesteps"], dtype=torch.float32,
                         device=device).unsqueeze(0)              # [1,T+1]
    nl = float(payload["noise_level"])
    vel = trace_velocities(model, ctx, samples, ts, grad=grad)
    with torch.amp.autocast("cuda", enabled=False):
        lp, kl = SDE.rescore_sde_logprob(
            sde, vel, ts, samples, ref_velocities=ref_vel, noise_level=nl)
    return lp, kl, vel
