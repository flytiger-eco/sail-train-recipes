"""Flow-GRPO SDE bridge for the released Alpamayo1_5 diffusion action expert.

The released ``alpamayo1_5.diffusion.FlowMatching`` only implements the
deterministic Euler ODE sampler (``@torch.no_grad``, no logprob). Closed-loop
GRPO needs the stochastic SDE sampler with a per-step Gaussian transition
logprob, plus a batched re-scoring formula (the trainer's ``cfm_logprob_sde``).
Both already exist VERBATIM in the distillation recipe
(``alpamayo_1_distill/diffusion/flow_matching.py``, Flow-GRPO adopted from
github.com/yifan123/flow_grpo). This module ports them onto the released
FlowMatching as a *parameter-free* subclass.

Design (zero divergence from the validated inference path):
  * FlowMatching carries NO learned weights -- the trainable parts are
    ``expert`` / ``action_in_proj`` / ``action_out_proj``. So swapping
    ``model.diffusion`` for ``SDEFlowMatching`` is state_dict-neutral.
  * ``SDEFlowMatching.sample`` adds an ``int_method="sde"`` branch that runs
    ``_sde`` and stashes the trace on ``self.last_sde_info``; by default it
    returns the final action tensor ``x`` so the released
    ``sample_trajectories_from_data_with_vlm_rollout`` (VLM CoT + expert
    step_fn + action_to_traj) is reused UNCHANGED.
  * ``sample_with_sde`` is a thin wrapper: install the SDE diffusion, call the
    released sampler with ``diffusion_kwargs={int_method:"sde", ...}``, then
    read back the stashed trace (log_prob / all_steps / timesteps / velocities).
  * ``rescore_sde_logprob`` exposes ``_batched_sde_logprob`` for the trainer:
    given velocities recomputed by the CURRENT model over a recorded trace, it
    returns the new per-sample logprob (and optional KL vs a reference).

No git-checkout source is modified. SDE math is forced to fp32 (bf16 overflows
in the transition mean), exactly as the reference does.
"""

from __future__ import annotations

import math
import os
import sys
import time
from typing import Any, Optional

import torch

A15_SRC = "/opt/alpagym/sources/alpamayo15_source/src"
if A15_SRC not in sys.path:
    sys.path.insert(0, A15_SRC)

from alpamayo1_5.diffusion.flow_matching import FlowMatching  # noqa: E402


# 诊断轮专用：同步阶段边界以分离 VLM / diffusion / D2H；默认完全关闭。
_PHASE_TIMING = os.environ.get("A15_DF_PHASE_TIMING", "0") == "1"


class SDEFlowMatching(FlowMatching):
    """Released FlowMatching + Flow-GRPO SDE sampling / re-scoring.

    Inherits the released Euler path untouched; only adds the ``sde`` branch.
    Parameter-free, so it can replace ``model.diffusion`` without touching any
    checkpoint tensor.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Populated by every sde sample: dict(x, log_prob, all_steps, timesteps,
        # velocities). Read back by sample_with_sde / the replay capture.
        self.last_sde_info: dict[str, torch.Tensor] | None = None

    @torch.no_grad()
    def sample(
        self,
        batch_size: int,
        step_fn,
        unguided_step_fn=None,
        device: torch.device = torch.device("cpu"),
        return_all_steps: bool = False,
        inference_step: int | None = None,
        int_method: str | None = None,
        use_classifier_free_guidance: bool | None = None,
        inference_guidance_weight: float | None = None,
        temperature: float = 1.0,
        *args,
        **kwargs,
    ):
        int_method = int_method or self.int_method
        if int_method != "sde":
            # Delegate the released euler/midpoint path verbatim.
            return super().sample(
                batch_size=batch_size,
                step_fn=step_fn,
                unguided_step_fn=unguided_step_fn,
                device=device,
                return_all_steps=return_all_steps,
                inference_step=inference_step,
                int_method=int_method,
                use_classifier_free_guidance=use_classifier_free_guidance,
                inference_guidance_weight=inference_guidance_weight,
                temperature=temperature,
                *args,
                **kwargs,
            )

        inference_step = (
            inference_step if inference_step is not None else self.num_inference_steps
        )
        if inference_guidance_weight is None:
            inference_guidance_weight = self.inference_guidance_weight
        # The validated closed-loop policy uses the plain (CFG=False) variant.
        x, log_prob, all_steps, timesteps, velocities = self._sde(
            batch_size,
            step_fn,
            None,
            device,
            inference_step,
            kwargs.get("timesteps", None),
            inference_guidance_weight,
            noise_level=kwargs.get("noise_level", 0.7),
            samples_list=kwargs.get("samples_list", None),
            generator=kwargs.get("generator", None),
            sde_type=kwargs.get("sde_type", "sde"),
            use_classifier_free_guidance=False,
        )
        self.last_sde_info = dict(
            x=x,
            log_prob=log_prob,
            all_steps=all_steps,
            timesteps=timesteps,
            velocities=velocities,
        )
        if kwargs.get("return_info", False):
            return dict(x=x, log_prob=log_prob, all_steps=all_steps, timesteps=timesteps)
        elif return_all_steps:
            return all_steps, timesteps
        else:
            # Return the final action tensor so action_to_traj works unchanged.
            return x

    # ------------------------------------------------------------------ SDE
    # Ported from alpamayo_1_distill/diffusion/flow_matching.py (Flow-GRPO).
    # Only changes: randn_tensor -> torch.randn(generator=) (drop the diffusers
    # dependency), and per-step velocities are recorded for the parity check.
    def _sde(
        self,
        batch_size: int,
        step_fn,
        guidance: Any | None = None,
        device: torch.device = torch.device("cpu"),
        inference_step: int | None = None,
        timesteps: list[float] | None = None,
        inference_guidance_weight: float | None = None,
        noise_level: float = 0.7,
        samples_list: list[torch.Tensor] | None = None,
        generator: Optional[torch.Generator] = None,
        sde_type: Optional[str] = "sde",
        use_classifier_free_guidance: bool = False,
    ):
        if samples_list is not None:
            assert len(samples_list) == inference_step + 1, (
                "samples_list must have length inference_step + 1"
            )
            x = samples_list[0]
        else:
            x = torch.randn(batch_size, *self.x_dims, device=device, generator=generator)
        all_steps = [x]
        if timesteps is not None:
            assert len(timesteps) == inference_step + 1, (
                "timesteps must have length inference_step + 1"
            )
        else:
            timesteps = torch.linspace(0.0, 1.0, inference_step + 1).tolist()
        log_prob_list = []
        vel_list = []
        for i in range(inference_step):
            t = timesteps[i] * torch.ones(
                [batch_size, *[1] * len(self.x_dims)], device=device
            )
            next_sample = samples_list[i + 1] if samples_list is not None else None
            # Plain variant: step_fn(x, t) (released expert closure signature).
            v = step_fn(x=x, t=t)
            xn, log_prob, _mean, _std = self._sde_step_with_logprob(
                v, timesteps[i], timesteps, x, noise_level, next_sample, generator, sde_type
            )
            x = samples_list[i + 1] if samples_list is not None else xn
            all_steps.append(x)
            log_prob_list.append(log_prob)
            vel_list.append(v)
        log_prob = torch.stack(log_prob_list, dim=1).mean(dim=1)
        return (
            x,
            log_prob,
            torch.stack(all_steps, dim=1),
            torch.tensor(timesteps, device=device, dtype=torch.float32),
            torch.stack(vel_list, dim=1),
        )

    def _batched_sde_logprob(
        self,
        model_output: torch.Tensor,
        timesteps: torch.Tensor,
        sample: torch.Tensor,
        ref_model_output: torch.Tensor | None = None,
        noise_level: float = 0.7,
    ):
        """Vectorized re-scoring (= trainer cfm_logprob_sde).

        Args:
            model_output: (B, T, ...) velocities from the CURRENT model.
            timesteps:    (B, T+1)
            sample:       (B, T+1, ...) recorded trace.
            ref_model_output: (B, T, ...) reference velocities for KL (optional).
        Returns:
            (log_prob[B], kl_div[B] | None)
        """
        t = timesteps[:, :-1]
        t_next = timesteps[:, 1:]
        sigma = 1 - t
        sigma_max = 1 - timesteps[0, 1].item()
        dt = t_next - t
        sqdt = torch.sqrt(dt)
        x = sample[:, :-1]
        x_next = sample[:, 1:]
        expand_shape = [x.shape[0], -1, *[1] * len(x.shape[2:])]
        std_dev_t = torch.sqrt(sigma / (1 - sigma.clip(max=sigma_max))) * noise_level
        # Correct drift (forward time 0->1): v + (g^2/2)(t*v - x)/(1-t),
        # so the state term SHRINKS x (minus sign), matching the flow marginals.
        x_next_mean = x * (1 - std_dev_t**2 / (2 * sigma) * dt).reshape(
            expand_shape
        ) + model_output * ((1 + std_dev_t**2 * (1 - sigma) / (2 * sigma)) * dt).reshape(
            expand_shape
        )
        log_prob = (
            -((x_next.detach() - x_next_mean) ** 2)
            / (2 * ((std_dev_t * sqdt) ** 2)).reshape(expand_shape)
            - torch.log(std_dev_t * sqdt).reshape(expand_shape)
            - torch.log(torch.sqrt(2 * torch.as_tensor(math.pi)))
        )
        log_prob = log_prob.mean(dim=tuple(range(1, log_prob.ndim)))
        if ref_model_output is not None:
            kl_div = (dt / 2 * (std_dev_t * t / 2 / (1 - t) + 1 / std_dev_t) ** 2).reshape(
                expand_shape
            ) * (ref_model_output - model_output) ** 2
            kl_div = kl_div.mean(dim=tuple(range(1, kl_div.ndim)))
        else:
            kl_div = None
        return log_prob, kl_div

    @torch.amp.autocast(device_type="cuda", enabled=False)
    def _sde_step_with_logprob(
        self,
        model_output: torch.Tensor,
        t: float,
        timesteps: list[float],
        sample: torch.Tensor,
        noise_level: float = 0.7,
        next_sample: Optional[torch.Tensor] = None,
        generator: Optional[torch.Generator] = None,
        sde_type: Optional[str] = "sde",
    ):
        """One reverse-SDE transition with its Gaussian logprob (fp32 forced).

        Adopted from github.com/yifan123/flow_grpo. bf16 overflows in the
        transition mean, so every variable is cast to fp32 here.
        """
        model_output = model_output.float()
        sample = sample.float()
        if next_sample is not None:
            next_sample = next_sample.float()
        assert t in timesteps, f"timestep {t} not in {timesteps}"
        assert t != 1.0, "timestep 1.0 is not supported"

        step_index = timesteps.index(t)
        next_t = timesteps[step_index + 1]
        sigma = torch.tensor(1 - t, device=model_output.device, dtype=model_output.dtype)
        sigma_max = 1 - timesteps[1]
        dt = next_t - t
        sqdt = math.sqrt(dt)

        if sde_type != "sde":
            raise NotImplementedError(f"sde_type {sde_type} is not supported")

        std_dev_t = torch.sqrt(sigma / (1 - sigma.clip(max=sigma_max))) * noise_level
        # Correct drift (forward time 0->1): v + (g^2/2)(t*v - x)/(1-t),
        # so the state term SHRINKS x (minus sign), matching the flow marginals.
        next_sample_mean = (
            sample * (1 - std_dev_t**2 / (2 * sigma) * dt)
            + model_output * (1 + std_dev_t**2 * (1 - sigma) / (2 * sigma)) * dt
        )
        if next_sample is None:
            variance_noise = torch.randn(
                model_output.shape,
                generator=generator,
                device=model_output.device,
                dtype=model_output.dtype,
            )
            next_sample = next_sample_mean + std_dev_t * sqdt * variance_noise
        log_prob = (
            -((next_sample.detach() - next_sample_mean) ** 2) / (2 * ((std_dev_t * sqdt) ** 2))
            - torch.log(std_dev_t * sqdt)
            - torch.log(torch.sqrt(2 * torch.as_tensor(math.pi)))
        )
        # mean along all but the batch dimension
        log_prob = log_prob.mean(dim=tuple(range(1, log_prob.ndim)))
        return next_sample, log_prob, next_sample_mean, std_dev_t


def install_sde_diffusion(model) -> tuple[SDEFlowMatching, Any]:
    """Swap ``model.diffusion`` for a parameter-free SDEFlowMatching.

    Copies the released integrator's config (x_dims / num_inference_steps /
    guidance). Returns (new_module, old_module) so the caller can restore.
    Idempotent: if already SDE, returns it unchanged.
    """
    old = model.diffusion
    if isinstance(old, SDEFlowMatching):
        return old, old
    new = SDEFlowMatching(
        int_method="sde",
        num_inference_steps=old.num_inference_steps,
        inference_guidance_weight=old.inference_guidance_weight,
        x_dims=old.x_dims,
        use_classifier_free_guidance=old.use_classifier_free_guidance,
    )
    model.diffusion = new
    return new, old


def sample_with_sde(
    model,
    data: dict,
    *,
    noise_level: float = 0.7,
    inference_step: int | None = None,
    generator: Optional[torch.Generator] = None,
    top_p: float = 0.98,
    temperature: float = 0.6,
    num_traj_samples: int = 1,
    num_traj_sets: int = 1,
    max_generation_length: int = 128,
    return_extra: bool = True,
    capture_conditioning: bool = False,
    **kw,
):
    """Released VLM-rollout sampling, but with the SDE diffusion + trace.

    Returns (pred_xyz, pred_rot, extra, sde_info) where sde_info holds
    log_prob[total_batch], all_steps[total_batch,T+1,*dims], timesteps[T+1],
    velocities[total_batch,T,*dims]. The released sampling path is reused
    verbatim; only model.diffusion is swapped.

    capture_conditioning: additionally stash the VLM-generated CoT token ids
    (vlm_generated_ids) and rope_deltas via a temporary, restored runtime hook
    on model.vlm.generate. These let the trainer rebuild the EXACT rollout
    conditioning (frozen VLM, same CoT) for faithful re-scoring. No git source
    is modified; the hook is removed in a finally block.
    """
    sde, _old = install_sde_diffusion(model)
    diffusion_kwargs: dict[str, Any] = dict(
        int_method="sde", noise_level=noise_level, generator=generator
    )
    if inference_step is not None:
        diffusion_kwargs["inference_step"] = inference_step

    captured: dict[str, Any] = {}
    phase = {"vlm_generate": 0.0, "diffusion": 0.0, "capture_d2h": 0.0}
    orig_generate = model.vlm.generate
    if capture_conditioning or _PHASE_TIMING:
        def _hooked_generate(*a, **k):
            if _PHASE_TIMING:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
            try:
                out = orig_generate(*a, **k)
            finally:
                if _PHASE_TIMING:
                    torch.cuda.synchronize()
                    phase["vlm_generate"] += time.perf_counter() - t0
            if capture_conditioning:
                t0 = time.perf_counter()
                captured["vlm_generated_ids"] = out.sequences.detach().cpu().clone()
                rd = getattr(model.vlm.model, "rope_deltas", None)
                if rd is not None:
                    captured["rope_deltas"] = rd.detach().cpu().clone()
                if _PHASE_TIMING:
                    phase["capture_d2h"] += time.perf_counter() - t0
            return out
        model.vlm.generate = _hooked_generate

    orig_diffusion_sample = sde.sample
    if _PHASE_TIMING:
        def _timed_diffusion_sample(*a, **k):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            try:
                return orig_diffusion_sample(*a, **k)
            finally:
                torch.cuda.synchronize()
                phase["diffusion"] += time.perf_counter() - t0
        sde.sample = _timed_diffusion_sample
    try:
        out = model.sample_trajectories_from_data_with_vlm_rollout(
            data=data,
            top_p=top_p,
            temperature=temperature,
            num_traj_samples=num_traj_samples,
            num_traj_sets=num_traj_sets,
            diffusion_kwargs=diffusion_kwargs,
            max_generation_length=max_generation_length,
            return_extra=return_extra,
            **kw,
        )
    finally:
        if capture_conditioning or _PHASE_TIMING:
            model.vlm.generate = orig_generate
        if _PHASE_TIMING:
            sde.sample = orig_diffusion_sample
    if return_extra:
        pred_xyz, pred_rot, extra = out
    else:
        pred_xyz, pred_rot = out
        extra = {}
    sde_info = dict(sde.last_sde_info)
    sde_info.update(captured)
    if _PHASE_TIMING:
        sde_info["phase_times"] = phase
    assert sde_info.get("log_prob") is not None, "SDE diffusion did not stash a trace"
    return pred_xyz, pred_rot, extra, sde_info


def rescore_sde_logprob(
    sde_diffusion: SDEFlowMatching,
    velocities: torch.Tensor,
    timesteps: torch.Tensor,
    samples: torch.Tensor,
    ref_velocities: torch.Tensor | None = None,
    noise_level: float = 0.7,
):
    """Trainer-side re-scoring of a recorded trace under the CURRENT model.

    velocities: [B,T,*dims] (recomputed), timesteps: [T+1] or [B,T+1],
    samples: [B,T+1,*dims] (recorded). Returns (log_prob[B], kl_div[B]|None).
    Differentiable w.r.t. velocities (the GRPO importance-weight path).
    """
    if timesteps.dim() == 1:
        timesteps = timesteps.unsqueeze(0).expand(velocities.shape[0], -1)
    return sde_diffusion._batched_sde_logprob(
        velocities,
        timesteps,
        samples,
        ref_model_output=ref_velocities,
        noise_level=noise_level,
    )
