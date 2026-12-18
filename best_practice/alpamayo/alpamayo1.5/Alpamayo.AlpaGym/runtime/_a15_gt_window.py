"""Score the four-second window after the first action and include its terminal state."""
from __future__ import annotations

from dataclasses import replace
import functools
import json
import logging
import numpy as np

WINDOW_KEY = "a15_control_window_v2"


def compute_action_window_reward(episode, ground_truth, distance_scale):
    """按真实 drive 时间划定 (首次接管, 最后动作执行结束]，不猜预热长度。"""
    from alpagym_runtime.rewards.distance_to_gt import compute_distance_to_gt_reward
    from alpagym_runtime.types import EgoPose, Pose, Trajectory, Vec3, RewardResult

    if ground_truth is None or not episode.policy_outputs:
        raise ValueError("GT v2需要ground truth与至少一次策略动作")
    windows = [(output.model_extra or {}).get(WINDOW_KEY) for output in episode.policy_outputs]
    if any(w is None or len(w) != 2 for w in windows):
        raise ValueError("GT v2缺少drive时间元数据，禁止静默回退到旧评分")
    if any(b <= a for a, b in windows) or any(
        windows[i][1] != windows[i + 1][0] for i in range(len(windows) - 1)
    ):
        raise ValueError("GT v2动作时间必须正向且连续")
    start, end = int(windows[0][0]), int(windows[-1][1])
    poses = episode.executed_ego_trajectory.poses
    if not poses or poses[-1].timestamp_us != end:
        raise ValueError(f"GT v2缺少真实末态: expected={end}, actual={poses[-1].timestamp_us if poses else None}")
    gt = sorted(ground_truth.ego_trajectory.poses, key=lambda p: p.timestamp_us)
    times = np.array([p.timestamp_us for p in gt], dtype=np.int64)
    if len(times) < 2 or not np.all(np.diff(times) > 0):
        raise ValueError("GT v2要求严格递增且至少两个GT点")
    if times[0] > start or times[-1] < end:
        raise ValueError("GT时间范围不足以覆盖全部策略控制窗口")
    # 时间戳为整数微秒；start+1精确表示排除接管瞬间，不排除任何动作后点。
    lower = start + 1
    if lower >= end:
        raise ValueError("GT v2控制时间跨度必须大于一微秒")

    def boundary(t):
        xy = [float(np.interp(t, times, [getattr(p.pose.vec, axis) for p in gt]))
              for axis in ("x", "y")]
        return EgoPose(timestamp_us=t, pose=Pose(vec=Vec3(x=xy[0], y=xy[1])))

    cropped = (boundary(lower), *(p for p in gt if lower < p.timestamp_us < end), boundary(end))
    result = compute_distance_to_gt_reward(
        episode, replace(ground_truth, ego_trajectory=Trajectory(poses=cropped)), distance_scale)
    reward = RewardResult(total=result.total, report_metrics={
        **result.report_metrics, "gt_window_version": 2.0,
        "gt_control_start_us": float(start), "gt_control_end_us": float(end),
        "gt_terminal_included": 1.0,
    })
    logging.getLogger(__name__).info("A15_GT_WINDOW %s", json.dumps({
        "scene_id": episode.scene_id, "session_uuid": episode.session_uuid,
        "action_count": len(windows), "control_duration_us": end - start,
        "gt_reward_component": reward.total, **reward.report_metrics,
    }))
    return reward


def install_driver_reward_patch():
    """在rollout侧记录drive时间，并在close之前纳入最后提交的egomotion。"""
    from alpagym_runtime.alpasim import driver_server as server
    from alpagym_runtime.alpasim.proto_conversion import _trajectory_from_proto
    from alpagym_runtime.rewards import compute

    if getattr(server._Session, "_a15_gt_v2_installed", False):
        return
    original_step = server._Session.record_step
    original_record = server._Session.get_record

    @functools.wraps(original_step)
    def record_step(self, policy_input, policy_output):
        extra = dict(policy_output.model_extra or {})
        if WINDOW_KEY in extra:
            raise ValueError("策略输出不应预先包含保留的GT窗口元数据")
        extra[WINDOW_KEY] = [int(policy_input.time_now_us), int(policy_input.time_query_us)]
        original_step(self, policy_input, replace(policy_output, model_extra=extra))

    @functools.wraps(original_record)
    def get_record(self):
        with self.tick_lock:
            trajectory = self.tick_buffer.ego_trajectory
            fresh = _trajectory_from_proto(trajectory).poses if trajectory is not None else ()
            by_time = {p.timestamp_us: p for p in self.executed_poses}
            for pose in fresh:
                previous = by_time.get(pose.timestamp_us)
                if previous is not None and previous != pose:
                    raise ValueError("相同时间戳的执行位姿冲突")
                by_time[pose.timestamp_us] = pose
            self.executed_poses[:] = [by_time[t] for t in sorted(by_time)]
        return original_record(self)

    server._Session.record_step = record_step
    server._Session.get_record = get_record
    compute.compute_distance_to_gt_reward = compute_action_window_reward
    server._Session._a15_gt_v2_installed = True


async def submit_terminal_observation(state, end_us):
    """递交已经执行的末态，不再调用策略，不插值/外推未执行的未来状态。"""
    from alpasim_utils import geometry

    services = getattr(state, "_a15_gt_v2_services", None)
    if services is None:
        raise RuntimeError("GT v2未捕获本session的driver服务")
    if state.step_context is not None:
        await state.step_context.drain_outstanding_tasks()
    trajectory = state.ego_trajectory_estimate
    all_ts = trajectory.timestamps_us
    if not len(all_ts) or int(all_ts[-1]) != end_us:
        raise RuntimeError(f"末态尚未执行到结束时间 {end_us}")
    last = state.last_egopose_update_us
    mask = all_ts <= end_us if last is None else (all_ts > last) & (all_ts <= end_us)
    times = all_ts[mask]
    if len(times):
        poses = trajectory.trajectory().interpolate(times)
        dynamics = geometry.array_to_dynamic_states(trajectory.interpolate_dynamics(times))
        await services.driver.submit_trajectory(poses, dynamics)
        state.last_egopose_update_us = end_us


def install_runtime_terminal_patch():
    """仅在自有单worker runtime进程安装，结束事件等待末态RPC完成。"""
    from alpasim_runtime.events.policy import PolicyEvent
    from alpasim_runtime.events.base import SimulationEndEvent

    if getattr(SimulationEndEvent, "_a15_gt_v2_installed", False):
        return
    original_policy = PolicyEvent.run
    original_end = SimulationEndEvent.handle

    @functools.wraps(original_policy)
    async def policy_run(self, state, queue):
        state._a15_gt_v2_services = self.services
        return await original_policy(self, state, queue)

    @functools.wraps(original_end)
    async def end_handle(self, state, queue):
        await submit_terminal_observation(state, int(self.timestamp_us))
        return await original_end(self, state, queue)

    PolicyEvent.run = policy_run
    SimulationEndEvent.handle = end_handle
    SimulationEndEvent._a15_gt_v2_installed = True
