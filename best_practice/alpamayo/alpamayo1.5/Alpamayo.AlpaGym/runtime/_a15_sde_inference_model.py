"""AlpaGym inference adapter for batched Alpamayo 1.5 rollouts and SDE replay."""
from __future__ import annotations

import logging
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

# --- sys.path: alpagym packages + released a15 source + this probe dir ---------
BP = Path("/opt/alpagym/sources/runtime")
A15_SRC = "/opt/alpagym/sources/alpamayo15_source/src"
ALPAGYM = Path("/opt/alpagym/sources/alpagym_source/packages")
for _sub in ("runtime/src", "host/src", "plugins/src", "alpasim_configs/src"):
    if str(ALPAGYM / _sub) not in sys.path:
        sys.path.insert(0, str(ALPAGYM / _sub))
if A15_SRC not in sys.path:
    sys.path.insert(0, A15_SRC)
if str(BP) not in sys.path:
    sys.path.insert(0, str(BP))

import torch  # noqa: E402

from alpagym_host.config import SamplingParamsConfig  # noqa: E402
from alpagym_runtime.inference.types import (  # noqa: E402
    BatchedModelInput,
    BatchedModelOutput,
    ModelInput,
    ModelOutput,
)
from alpagym_runtime.replay import (  # noqa: E402
    ActionSelection,
    PolicyReplayData,
    require_payload_keys,
)

import _clrl_sde as SDE  # noqa: E402
N_FRAMES = 4
PROC2 = Path('/assets/processor')

logger = logging.getLogger("a15_sde_inference_model")

PAYLOAD_SCHEMA = "alpamayo1_5.trajectory.v1"
MODEL_FAMILY = "alpamayo1_5"

# tokenized_data leaf dtypes (Qwen3-VL processor output; verified from the t4c
# capture: input_ids/attention_mask [1,L] int64, pixel_values [P,1536] float32,
# image_grid_thw [N,3] int64). The disk transport JSON-round-trips the replay
# payload's tensor leaves to nested lists (transport/disk.py _artifact_default is
# "lossy for dtype"; parse_policy_replay_data does NOT rebuild them), while the
# NCCL transport preserves tensors. rebuild_conditioning calls .to(device) on
# EVERY tokenized_data leaf, so the trainer must re-apply the capture-time dtype
# on read -- exactly what the official disk.py docstring prescribes. Idempotent:
# tensor leaves (NCCL / in-memory t4c path) pass through unchanged.
_TD_INT_KEYS = frozenset({
    "input_ids", "attention_mask", "image_grid_thw", "video_grid_thw",
})
_TD_FLOAT_KEYS = frozenset({
    "pixel_values", "pixel_values_videos", "second_per_grid_ts",
})

# t4d-6 cross-session batched inference: off by default (per-row B=1 loop below
# is the verified path). With A15_SDE_BATCH_INFERENCE=1 AND
# policy.inference.max_batch_size>1 the engine hands B>1 rows and we run ONE
# sample_with_sde over the concatenated batch (see _sample_batched).
BATCH_INFERENCE = os.environ.get("A15_SDE_BATCH_INFERENCE", "0") == "1"


def _batch_seed(seeds: torch.Tensor) -> int:
    """One RNG stream for the whole batch (HF sampling uses the global generator).

    Deterministic in the multiset of row seeds; rows are reproducible for a given
    batch composition/order but NOT equal to the per-row B=1 runs (different stream).
    """
    return int(torch.as_tensor(seeds, dtype=torch.int64).sum().item() % (2**31 - 1))


def _rebuild_tokenized_data(td: dict[str, Any]) -> dict[str, Any]:
    """Re-apply capture-time dtypes to tokenized_data leaves after a disk read.

    Lists (disk JSON round-trip) become tensors with the exact capture dtype;
    tensors (NCCL / in-memory) and None pass through unchanged, so the rebuilt
    payload is bit-identical to the t4c-verified in-memory tensors (parity gate).
    """
    out: dict[str, Any] = {}
    for k, v in td.items():
        if v is None or isinstance(v, torch.Tensor):
            out[k] = v
        elif k in _TD_INT_KEYS:
            out[k] = torch.as_tensor(v, dtype=torch.int64)
        elif k in _TD_FLOAT_KEYS:
            out[k] = torch.as_tensor(v, dtype=torch.float32)
        else:
            out[k] = torch.as_tensor(v)
    return out


def _wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def nav_text_from_route_xy(route_xy: torch.Tensor) -> str | None:
    """Official-format nav instruction from a rig-t0 ``route_xy`` [20, 2].

    Mirrors ``Alpamayo15Policy._route_nav_text`` arc-length + heading logic, but
    the official ``policy._convert_route`` already re-projected the route into
    the current ego (rig-t0) frame, so NO re-projection is needed here. NaN rows
    (short live route) are dropped. Returns "Turn left/right in Xm" for the first
    sustained heading change (>~20 deg) within 4..80 m, else None (no nav section).
    """
    pts = [(float(x), float(y)) for x, y in route_xy.tolist()
           if math.isfinite(float(x)) and math.isfinite(float(y))]
    if len(pts) < 3:
        return None
    cum = [0.0]
    for a, b in zip(pts, pts[1:]):
        cum.append(cum[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
    total = cum[-1]
    if total < 10.0:
        return None

    # Arc-length origin at the ego projection onto the polyline (route may start
    # behind the ego); measure nav distance from the ego, not the first waypoint.
    s0, best = 0.0, float("inf")
    for i in range(len(pts) - 1):
        ax, ay = pts[i]
        vx, vy = pts[i + 1][0] - ax, pts[i + 1][1] - ay
        seg2 = vx * vx + vy * vy
        t = 0.0 if seg2 < 1e-9 else max(0.0, min(1.0, -(ax * vx + ay * vy) / seg2))
        px, py = ax + t * vx, ay + t * vy
        d2 = px * px + py * py
        if d2 < best:
            best = d2
            s0 = cum[i] + t * math.sqrt(seg2)

    def heading_at(d: float) -> float:
        for i in range(len(pts) - 1):
            if d <= cum[i + 1] or i == len(pts) - 2:
                return math.atan2(pts[i + 1][1] - pts[i][1], pts[i + 1][0] - pts[i][0])
        return math.atan2(pts[-1][1] - pts[-2][1], pts[-1][0] - pts[-2][0])

    h0 = heading_at(s0 + 2.0)
    for d in range(4, 81):
        if s0 + d > total:
            break
        dh = _wrap(heading_at(s0 + d) - h0)
        if abs(dh) > 0.35:  # ~20 deg: a turn, not gentle lane curvature
            return f"Turn {'left' if dh > 0 else 'right'} in {d}m"
    return None


def _to_cpu_tree(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().clone()
    if isinstance(obj, dict):
        return {k: _to_cpu_tree(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_to_cpu_tree(v) for v in obj)
    return obj


class A15SDEInferenceModel:
    """Adapter between alpagym typed I/O and the released Alpamayo1_5 + SDE bridge.

    Implements the ``alpagym_runtime.inference.types.InferenceModel`` protocol
    (sample_trajectories_from_data / build_policy_replay_data / get_model /
    set_model) plus the trainer-side ``build_trainer_model_inputs`` classmethod
    the policy bundle wires into the data packer.
    """

    def __init__(
        self,
        model: Any,
        *,
        num_context_frames: int = N_FRAMES,
        nav_enabled: bool = True,
        max_gen: int = 128,
        noise_level: float = 0.7,
        infer_step: int = 10,
        device: str = "cuda",
    ) -> None:
        from alpamayo1_5 import helper

        self._model = model
        self._helper = helper
        self._num_context_frames = int(num_context_frames)
        self._nav_enabled = bool(nav_enabled)
        self._max_gen = int(max_gen)
        self._noise_level = float(noise_level)
        self._infer_step = int(infer_step)
        self._device = device
        # Released processor convention (verified t4b): BASE_PROCESSOR_NAME=PROC2.
        helper.BASE_PROCESSOR_NAME = str(PROC2)
        self._processor = helper.get_processor(model.tokenizer)
        # Parameter-free SDE diffusion swap (state_dict-neutral, t4a-verified).
        self._sde, self._orig_diffusion = SDE.install_sde_diffusion(model)

    # ------------------------------------------------------------- protocol
    def get_model(self) -> torch.nn.Module:
        return self._model

    def set_model(self, model: torch.nn.Module) -> None:
        """Replace the rollout model, unwrapping FSDP/cosmos shells (R2R sync).

        Cosmos hands the rollout the FSDP-wrapped trainer model. The released
        sampler calls inner helpers directly (bypassing the wrapper forward /
        FSDP pre_forward hook), so lazy-init the root and unshard every FSDPModule
        descendant to expose plain Tensors (no-op memory when dp_shard_size=1).
        Mirrors AlpamayoR1InferenceModel.set_model.
        """
        if hasattr(model, "_get_fsdp_state"):
            from torch.distributed.fsdp import FSDPModule

            model._get_fsdp_state()._lazy_init()
            for submodule in model.modules():
                if isinstance(submodule, FSDPModule):
                    submodule.unshard()
        # Unwrap a cosmos wrapper that nests the released model, if present.
        inner = getattr(model, "alpamayo1_5", None) or getattr(model, "model", None)
        self._model = inner if inner is not None else model
        self._sde, self._orig_diffusion = SDE.install_sde_diffusion(self._model)

    # ------------------------------------------- official ModelInput -> tokens
    def _build_tokenized_inputs(
        self,
        ego_history_xyz: torch.Tensor,
        ego_history_rot: torch.Tensor,
        camera_frames: torch.Tensor,
        camera_indices: torch.Tensor,
        route_xy: torch.Tensor,
    ) -> tuple[dict[str, Any], str | None]:
        """Reproduce the t4b conditioning from one official ModelInput row.

        Returns (model_inputs, nav_text) where model_inputs is the released
        sampler's ``data`` dict {tokenized_data, ego_history_xyz, ego_history_rot}.
        """
        T = self._num_context_frames
        if camera_frames.dtype != torch.uint8:
            raise ValueError(f"camera_frames must be uint8; got {camera_frames.dtype}")
        if camera_frames.shape[0] % T != 0:
            raise ValueError(
                f"camera_frames leading dim {camera_frames.shape[0]} not divisible "
                f"by num_context_frames={T} (cam-major T=N_cam*num_context_frames)."
            )
        # official per-frame indices [N_cam*T] -> per-camera [N_cam] (cam-major).
        per_cam_indices = camera_indices[::T].to(torch.int64)
        nav_text = nav_text_from_route_xy(route_xy) if self._nav_enabled else None

        messages = self._helper.create_message(
            camera_frames,                       # [N_cam*T, C, H, W] (already flat)
            camera_indices=per_cam_indices,      # [N_cam]
            num_frames_per_camera=T,
            nav_text=nav_text,
        )
        inputs = self._processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=False,
            continue_final_message=True, return_dict=True, return_tensors="pt",
        )
        # n_traj_group=1 axis: official [1,H,3] -> released [1,1,H,3].
        hist_xyz = ego_history_xyz
        if hist_xyz.ndim == 3:
            hist_xyz = hist_xyz.unsqueeze(1)
        hist_rot = ego_history_rot
        if hist_rot.ndim == 4:
            hist_rot = hist_rot.unsqueeze(1)
        model_inputs = self._helper.to_device(
            {"tokenized_data": inputs, "ego_history_xyz": hist_xyz, "ego_history_rot": hist_rot},
            self._device,
        )
        return model_inputs, nav_text

    def sample_trajectories_from_data(
        self,
        model_input: BatchedModelInput,
        sampling: SamplingParamsConfig,
        return_trace_for_rl: bool = False,
    ) -> BatchedModelOutput:
        """Per-row SDE sampling; pack a normalized BatchedModelOutput.

        The released Alpamayo1_5 CoT sampler is verified at B=1 (t4b/t4c), so rows
        are processed independently then stacked. CoT replay carries a singular
        ``vlm_generated_ids`` -> require num_traj_sets*num_traj_samples==1 (the
        GRPO group comes from n_generation episodes, not multi-candidate sampling).
        """
        num_candidates = sampling.num_traj_sets * sampling.num_traj_samples
        if num_candidates != 1:
            raise ValueError(
                "A15SDEInferenceModel CoT replay requires num_traj_sets=1 and "
                f"num_traj_samples=1; got {sampling.num_traj_sets}x{sampling.num_traj_samples}."
            )
        B = model_input.camera_frames.shape[0]
        noise_level = (sampling.diffusion_kwargs.noise_level
                       if sampling.diffusion_kwargs.noise_level is not None else self._noise_level)
        infer_step = (sampling.diffusion_kwargs.inference_step
                      if sampling.diffusion_kwargs.inference_step is not None else self._infer_step)
        max_gen = sampling.max_generation_length or self._max_gen
        if B > 1 and BATCH_INFERENCE:
            return self._sample_batched(
                model_input, sampling, return_trace_for_rl, noise_level, infer_step, max_gen,
            )

        pred_xyz_list, pred_rot_list, logprob_list = [], [], []
        extra_lists: dict[str, list] = {
            "tokenized_data": [], "ego_history_xyz": [], "ego_history_rot": [],
            "samples_list": [], "timesteps": [], "vlm_generated_ids": [],
            "rope_deltas": [], "cot": [], "nav_text": [], "noise_level": [],
        }
        for i in range(B):
            model_inputs, nav_text = self._build_tokenized_inputs(
                model_input.ego_history_xyz[i], model_input.ego_history_rot[i],
                model_input.camera_frames[i], model_input.camera_indices[i],
                model_input.route_xy[i],
            )
            gen = None
            deterministic = sampling.force_determinism
            if deterministic and model_input.seed is None:
                raise ValueError("force_determinism 需要显式的逐样本 seed")
            device_index = torch.device(self._device).index
            if device_index is None:
                device_index = torch.cuda.current_device()
            # CoT generate 使用全局 RNG；仅固定 diffusion generator 不足以复现。
            with torch.random.fork_rng(devices=[device_index], enabled=deterministic), \
                    torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                if deterministic:
                    seed = int(model_input.seed[i])
                    torch.random.default_generator.manual_seed(seed)
                    with torch.cuda.device(device_index):
                        torch.cuda.manual_seed(seed)
                    gen = torch.Generator(device=self._device).manual_seed(seed)
                pred_xyz, pred_rot, extra, sde_info = SDE.sample_with_sde(
                    self._model, model_inputs,
                    noise_level=noise_level, inference_step=infer_step,
                    generator=gen, num_traj_samples=1, num_traj_sets=1,
                    top_p=sampling.top_p, temperature=sampling.temperature,
                    max_generation_length=max_gen, capture_conditioning=True,
                )
            pred_xyz_list.append(pred_xyz)        # [1,1,1,T,3]
            pred_rot_list.append(pred_rot)        # [1,1,1,T,3,3]
            logprob_list.append(sde_info["log_prob"].reshape(1, 1, 1))
            cot = str(extra["cot"][0, 0, 0]) if "cot" in extra else ""
            mi_cpu = _to_cpu_tree(model_inputs)
            extra_lists["tokenized_data"].append(mi_cpu["tokenized_data"])
            extra_lists["ego_history_xyz"].append(mi_cpu["ego_history_xyz"])
            extra_lists["ego_history_rot"].append(mi_cpu["ego_history_rot"])
            # all_steps [num_candidates=1, T+1, *dims]; keep candidate axis for flat_idx.
            extra_lists["samples_list"].append(sde_info["all_steps"].detach().float().cpu().clone())
            extra_lists["timesteps"].append(sde_info["timesteps"].detach().float().cpu().clone())
            extra_lists["vlm_generated_ids"].append(sde_info.get("vlm_generated_ids"))
            extra_lists["rope_deltas"].append(sde_info.get("rope_deltas"))
            extra_lists["cot"].append(cot)
            extra_lists["nav_text"].append(nav_text)
            extra_lists["noise_level"].append(float(noise_level))

        pred_xyz_b = torch.cat(pred_xyz_list, dim=0)   # [B,1,1,T,3]
        pred_rot_b = torch.cat(pred_rot_list, dim=0)   # [B,1,1,T,3,3]
        logprob_b = torch.cat(logprob_list, dim=0)     # [B,1,1]
        # Gate logprob/extra on the trace flag (R1 convention): a trace-disabled
        # run must not silently emit chosen_logprob / replay_data downstream.
        return BatchedModelOutput(
            pred_xyz=pred_xyz_b,
            pred_rot=pred_rot_b,
            logprob=logprob_b if return_trace_for_rl else None,
            extra=extra_lists if return_trace_for_rl else {},
        )

    def _sample_batched(
        self,
        model_input: BatchedModelInput,
        sampling: SamplingParamsConfig,
        return_trace_for_rl: bool,
        noise_level: float,
        infer_step: int | None,
        max_gen: int,
    ) -> BatchedModelOutput:
        """Cross-session batched path (t4d-6): ONE sample_with_sde over B rows.

        Rows are tokenized by the same ``_build_tokenized_inputs`` and concatenated
        on the batch axis (input_ids/attention_mask [B,L]; pixel_values [B*P,D] +
        image_grid_thw [B*N_img,3] = HF's expanded-input layout). This is the
        released sampler's native b_star>1 path (its default num_traj_samples>1):
        StopAfterEOS stops at the longest CoT and
        ``_build_expert_pos_ids_and_attn_mask`` masks each row's post-EOS gap, so a
        row's expert conditioning equals its B=1 run up to batched-kernel numerics.
        RNG: one stream seeded from all row seeds, so rows are NOT bit-equal to the
        per-row B=1 runs. Output leaves keep the per-row B=1 format (unbind and the
        trainer-side replay payload are unchanged).
        """
        B = model_input.camera_frames.shape[0]
        mis, nav_texts = [], []
        for i in range(B):
            mi, nav_text = self._build_tokenized_inputs(
                model_input.ego_history_xyz[i], model_input.ego_history_rot[i],
                model_input.camera_frames[i], model_input.camera_indices[i],
                model_input.route_xy[i],
            )
            mis.append(mi)
            nav_texts.append(nav_text)
        data = {
            "tokenized_data": {k: torch.cat([m["tokenized_data"][k] for m in mis], dim=0)
                               for k in mis[0]["tokenized_data"]},
            "ego_history_xyz": torch.cat([m["ego_history_xyz"] for m in mis], dim=0),
            "ego_history_rot": torch.cat([m["ego_history_rot"] for m in mis], dim=0),
        }
        deterministic = sampling.force_determinism
        if deterministic and model_input.seed is None:
            raise ValueError("force_determinism 需要显式的逐样本 seed")
        device_index = torch.device(self._device).index
        if device_index is None:
            device_index = torch.cuda.current_device()

        t0 = time.perf_counter()
        with torch.random.fork_rng(devices=[device_index], enabled=deterministic), \
                torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            gen = None
            if deterministic:
                seed = _batch_seed(model_input.seed)
                torch.random.default_generator.manual_seed(seed)
                with torch.cuda.device(device_index):
                    torch.cuda.manual_seed(seed)
                gen = torch.Generator(device=self._device).manual_seed(seed)
            pred_xyz, pred_rot, extra, sde_info = SDE.sample_with_sde(
                self._model, data,
                noise_level=noise_level, inference_step=infer_step,
                generator=gen, num_traj_samples=1, num_traj_sets=1,
                top_p=sampling.top_p, temperature=sampling.temperature,
                max_generation_length=max_gen, capture_conditioning=True,
            )
        torch.cuda.synchronize()
        gen_ids = sde_info["vlm_generated_ids"]          # [B, L_full] (cpu)
        rope = sde_info.get("rope_deltas")               # [B, 1] (cpu)
        phase = sde_info.get("phase_times")
        trace_t0 = time.perf_counter()
        all_steps = sde_info["all_steps"].detach().float().cpu()
        timesteps = sde_info["timesteps"].detach().float().cpu()
        if phase is not None:
            phase["trace_d2h"] = time.perf_counter() - trace_t0
        cot = extra["cot"]                               # np [B, ns, nj]
        gen_len = int(gen_ids.shape[1] - mis[0]["tokenized_data"]["input_ids"].shape[1])
        sample_s = time.perf_counter() - t0
        logger.info(
            "[A15SDE][batch] B=%d gen_len(max)=%d sample=%.3fs",
            B, gen_len, sample_s,
        )
        if phase is not None:
            other = sample_s - sum(phase.values())
            logger.info(
                "[A15SDE][phase] B=%d gen_len(max)=%d sample=%.3fs "
                "vlm=%.3fs diffusion=%.3fs capture_d2h=%.3fs trace_d2h=%.3fs other=%.3fs",
                B, gen_len, sample_s, phase["vlm_generate"], phase["diffusion"],
                phase["capture_d2h"], phase["trace_d2h"], other,
            )
        extra_lists: dict[str, list] = {
            "tokenized_data": [], "ego_history_xyz": [], "ego_history_rot": [],
            "samples_list": [], "timesteps": [], "vlm_generated_ids": [],
            "rope_deltas": [], "cot": [], "nav_text": [], "noise_level": [],
        }
        for i in range(B):
            mi_cpu = _to_cpu_tree(mis[i])
            extra_lists["tokenized_data"].append(mi_cpu["tokenized_data"])
            extra_lists["ego_history_xyz"].append(mi_cpu["ego_history_xyz"])
            extra_lists["ego_history_rot"].append(mi_cpu["ego_history_rot"])
            extra_lists["samples_list"].append(all_steps[i:i + 1].clone())
            extra_lists["timesteps"].append(timesteps.clone())
            extra_lists["vlm_generated_ids"].append(gen_ids[i:i + 1].clone())
            extra_lists["rope_deltas"].append(rope[i:i + 1].clone() if rope is not None else None)
            extra_lists["cot"].append(str(cot[i, 0, 0]))
            extra_lists["nav_text"].append(nav_texts[i])
            extra_lists["noise_level"].append(float(noise_level))
        return BatchedModelOutput(
            pred_xyz=pred_xyz,                           # [B,1,1,T,3]
            pred_rot=pred_rot,                           # [B,1,1,T,3,3]
            logprob=sde_info["log_prob"].reshape(B, 1, 1) if return_trace_for_rl else None,
            extra=extra_lists if return_trace_for_rl else {},
        )

    def build_policy_replay_data(
        self,
        model_input: ModelInput,
        model_output: ModelOutput,
        action_selection: ActionSelection,
    ) -> PolicyReplayData:
        """Persist the t4b/t4c-verified tokenized payload for the selected action.

        ``model_output.extra`` already carries this row's tokenized inputs + SDE
        trace (sliced by ``BatchedModelOutput.unbind``). The raw ``model_input``
        argument is intentionally NOT persisted: the tokenized view is what t4c
        re-scores bit-faithfully (parity 4.08e-4), avoiding re-tokenization drift.
        """
        if model_output.logprob is None:
            raise ValueError("A15SDE replay requires rollout logprob (return_trace_for_rl=True)")
        extra = model_output.extra
        old_logprob = model_output.logprob[action_selection.set_ix, action_selection.sample_ix]
        num_traj_samples = model_output.logprob.shape[1]
        flat_idx = action_selection.set_ix * num_traj_samples + action_selection.sample_ix
        samples_list = extra["samples_list"][flat_idx]   # [T+1, *dims]

        payload: dict[str, Any] = {
            "model_input": {
                "tokenized_data": extra["tokenized_data"],
                "ego_history_xyz": extra["ego_history_xyz"],
                "ego_history_rot": extra["ego_history_rot"],
            },
            "samples_list": samples_list,
            "timesteps": extra["timesteps"],
            "noise_level": extra["noise_level"],
            "vlm_generated_ids": extra["vlm_generated_ids"],
            "rope_deltas": extra["rope_deltas"],
            "cot": extra["cot"],
            "nav_text": extra["nav_text"],
        }
        return PolicyReplayData(
            replay_schema_version=1,
            payload_schema=PAYLOAD_SCHEMA,
            payload_schema_version=1,
            model_family=MODEL_FAMILY,
            action_selection=action_selection,
            old_logprob=torch.as_tensor(old_logprob, dtype=torch.float32).reshape(()),
            payload=payload,
        )

    # ------------------------------------------------------- trainer-side pack
    @classmethod
    def build_trainer_model_inputs(
        cls,
        replay_data: PolicyReplayData,
        num_context_frames: int | None = None,
    ) -> tuple[dict[str, Any], torch.Tensor]:
        """Pack one replay payload into the trainer forward kwargs (t4d-2).

        Returns the tensors ``rebuild_conditioning`` / ``rescore`` consume. The
        forward drops the collated B=1 axis and reassembles the t4c payload.
        ``cot`` / ``nav_text`` (variable strings, logging-only) are NOT returned
        so the collate tree stays tensor/scalar. Requires mini_batch=1 (variable
        input_ids / vlm_generated_ids lengths; see module COLLATE NOTE).
        """
        del num_context_frames  # tokenized payload is self-describing
        if replay_data.payload_schema != PAYLOAD_SCHEMA:
            raise ValueError(
                f"{replay_data.model_family} replay payload_schema "
                f"{replay_data.payload_schema!r} != {PAYLOAD_SCHEMA!r}"
            )
        if replay_data.payload_schema_version != 1:
            raise ValueError(
                f"{replay_data.model_family} replay payload_schema_version "
                f"{replay_data.payload_schema_version} != 1"
            )
        payload = replay_data.payload
        require_payload_keys(
            replay_data.model_family, payload,
            ("model_input", "samples_list", "timesteps", "noise_level",
             "vlm_generated_ids", "rope_deltas"),
        )
        mi = payload["model_input"]
        model_inputs: dict[str, Any] = {
            # disk transport reads tokenized_data leaves back as JSON lists;
            # re-apply capture dtypes so rebuild_conditioning's .to(device) works
            # (idempotent for the NCCL / in-memory tensor path).
            "tokenized_data": _rebuild_tokenized_data(mi["tokenized_data"]),
            "ego_history_xyz": torch.as_tensor(mi["ego_history_xyz"], dtype=torch.float32),
            "ego_history_rot": torch.as_tensor(mi["ego_history_rot"], dtype=torch.float32),
            "samples_list": torch.as_tensor(payload["samples_list"], dtype=torch.float32),
            "timesteps": torch.as_tensor(payload["timesteps"], dtype=torch.float32),
            # Keep noise_level a python float (constant across steps -> collates via
            # _stack_values' identical-non-tensor branch; exact 0.7 matches t4b/t4c,
            # avoids fp32 round-off drift in the SDE transition std).
            "noise_level": float(payload["noise_level"]),
            "vlm_generated_ids": torch.as_tensor(payload["vlm_generated_ids"], dtype=torch.int64),
            # rope_deltas is an INTEGER RoPE position offset (Qwen2.5-VL get_rope_index);
            # _build_expert_pos_ids_and_attn_mask does position_ids(Long) += rope_deltas+offset,
            # so it must stay int64 (float32 here raises "Float can't be cast to Long").
            "rope_deltas": torch.as_tensor(payload["rope_deltas"], dtype=torch.int64),
        }
        if replay_data.old_logprob is None:
            raise ValueError("alpamayo1_5 replay requires old_logprob")
        old_logprob = torch.as_tensor(replay_data.old_logprob, dtype=torch.float32).reshape(())
        return model_inputs, old_logprob
