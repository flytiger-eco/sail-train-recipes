"""Normalize camera rigs, traffic actors, physics and scene registration for AlpaSim."""

import json
import sys

GEN = "/opt/alpagym/sources/runtime/alpasim_gen"


def _patch_rig():
    from alpasim_utils.scenario import Rig

    orig_func = Rig.load_from_json.__func__  # underlying (cls, json_str) function

    @classmethod
    def patched(cls, json_str):
        try:
            d = json.loads(json_str)
            if (
                isinstance(d, dict)
                and "world_to_nre" not in d
                and "world_to_nurec" in d
            ):
                d["world_to_nre"] = d["world_to_nurec"]
                json_str = json.dumps(d)
                sys.stderr.write(
                    "[runtime-shim] rig: aliased world_to_nurec -> world_to_nre\n"
                )
        except Exception as e:  # pragma: no cover - defensive
            sys.stderr.write(f"[runtime-shim] rig preprocess skipped: {e!r}\n")
        return orig_func(cls, json_str)

    Rig.load_from_json = patched
    sys.stderr.write("[runtime-shim] Rig.load_from_json patched\n")


def _patch_traffic():
    """Drop pre-t0 (negative) traffic timestamps.

    This 26.10 scene stores traffic-object observations on a signed time base
    relative to the ego clip start (t=0); 6 tracks carry a single leading
    sample with ts<0.  AlpaSim builds ``np.array(ts, dtype=np.uint64)`` in
    ``TrafficObjects.load_from_json`` (scenario.py:349), so a negative value
    raises ``OverflowError``.  The rollout window starts at the ego trajectory
    start (0 us) and ``clip_trajectories(0, end)`` would discard those samples
    anyway, so removing ts<0 points at load time is semantically equivalent and
    keeps every in-window real observation.
    """
    from alpasim_utils.scenario import TrafficObjects

    orig_func = TrafficObjects.load_from_json.__func__

    @classmethod
    def patched(cls, json_str, *args, **kwargs):
        try:
            d = json.loads(json_str)
            removed = 0
            for seq in d:
                td = d[seq].get("tracks_data")
                if not td:
                    continue
                tst = td.get("tracks_timestamps_us")
                tp = td.get("tracks_poses")
                if not tst or not tp:
                    continue
                for i in range(len(tst)):
                    keep = [(t, p) for t, p in zip(tst[i], tp[i]) if t >= 0]
                    removed += len(tst[i]) - len(keep)
                    tst[i] = [t for t, _ in keep]
                    tp[i] = [p for _, p in keep]
            json_str = json.dumps(d)
            sys.stderr.write(
                f"[runtime-shim] traffic: dropped {removed} pre-t0 (negative) timestamps\n"
            )
        except Exception as e:  # pragma: no cover - defensive
            sys.stderr.write(f"[runtime-shim] traffic preprocess skipped: {e!r}\n")
        return orig_func(cls, json_str, *args, **kwargs)

    TrafficObjects.load_from_json = patched
    sys.stderr.write("[runtime-shim] TrafficObjects.load_from_json patched\n")


def _patch_physics():
    """Clamp a negative physics ``now_us`` to 0.

    ``event_loop._apply_physics_to_trajectory`` computes
    ``delta_start_us = first_traj_ts - control_timestep_us`` and passes it as
    ``now_us`` in ``PhysicsGroundIntersectionRequest``.  This scene's ego
    trajectory is anchored at t=0 (relative time base shared with the renderer,
    so it must NOT be globally shifted), making ``now_us = -control_timestep_us``
    which overflows the protobuf uint64 field.  There is no recording data before
    t=0, so the intended one-step lead-in is empty; clamping ``now_us`` to 0 keeps
    the query window [0, future_us] covering every trajectory pose.
    """
    from alpasim_runtime.services.physics_service import PhysicsService

    orig = PhysicsService._prepare_request

    def patched(self, scene_id, delta_start_us, delta_end_us, *args, **kwargs):
        if delta_start_us is not None and delta_start_us < 0:
            sys.stderr.write(
                f"[runtime-shim] physics: clamping now_us {delta_start_us} -> 0 "
                "(scene anchored at t=0)\n"
            )
            delta_start_us = 0
        return orig(self, scene_id, delta_start_us, delta_end_us, *args, **kwargs)

    PhysicsService._prepare_request = patched
    sys.stderr.write("[runtime-shim] PhysicsService._prepare_request patched\n")


def _patch_sensorsim_scene_url():
    """Attach a local USDZ URL to each Sensorsim RPC for idempotent scene registration."""
    from alpasim_runtime.services import sensorsim_service as ss
    from alpasim_runtime.telemetry.rpc_wrapper import profiled_rpc_call

    orig_init = ss.SensorsimService._initialize_session

    async def patched_init(self, session_info):
        cfg = getattr(session_info, "session_config", None)
        ds = getattr(cfg, "data_source", None)
        src = getattr(ds, "source", None)
        sid = getattr(ds, "scene_id", None)
        if isinstance(src, str) and src.endswith(".usdz") and sid:
            urls = getattr(self, "_a15_scene_urls", None)
            if urls is None:
                urls = self._a15_scene_urls = {}
            urls[sid] = "file://" + src
            sys.stderr.write(
                f"[runtime-shim] sensorsim: on-demand scene-url {sid} -> {src}\n"
            )
        return await orig_init(self, session_info)

    def _request_scene_id(request):
        scene_id = getattr(request, "scene_id", "")
        if scene_id:
            return scene_id
        for attr in ("items", "rgb_requests"):
            for entry in getattr(request, attr, None) or ():
                inner = getattr(entry, "request", entry)
                sid = getattr(inner, "scene_id", "")
                if sid:
                    return sid
        return ""

    async def patched_rpc(self, method_name, stub_method, request):
        scene_id = _request_scene_id(request)
        url = (getattr(self, "_a15_scene_urls", {}) or {}).get(scene_id)
        kwargs = dict(
            retry_delays_s=ss.SENSORSIM_RETRY_DELAYS_S,
            transient_error_details=ss.SENSORSIM_TRANSIENT_ERROR_DETAILS,
            timeout=ss.SENSORSIM_RPC_TIMEOUT_S,
            wait_for_ready=True,
        )
        if scene_id and url:
            kwargs["metadata"] = (
                ("x-nre-scene-url", url),
                ("x-nre-scene-id", scene_id),
            )
        return await profiled_rpc_call(
            method_name, "sensorsim", stub_method, request, **kwargs
        )

    ss.SensorsimService._initialize_session = patched_init
    ss.SensorsimService._sensorsim_rpc = patched_rpc
    sys.stderr.write("[runtime-shim] SensorsimService scene-url metadata patched\n")
