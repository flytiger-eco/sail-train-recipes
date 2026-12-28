"""Offline SuperMimic checkpoint verification with a fresh runner."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from supermimic.scripts.train import SuperMimicRunner, TrainConfig, create_env, setup_device

if not __debug__:
    raise RuntimeError("Run the recorder with assertions enabled")
if torch.cuda.device_count() != 1:
    raise RuntimeError("Expose exactly one device in the prepared container")


def digest(x):
    return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


task = "SuperMimic-GenCoord-G1"
cfg = TrainConfig.from_task(task)
if sys.argv[4] == "play":
    from mjlab.tasks.registry import load_env_cfg

    cfg.env = load_env_cfg(task, play=True)
    cfg.env.observations["actor"].enable_corruption = True
    assert not cfg.env.commands["motion"].pose_range
    assert not cfg.env.commands["motion"].velocity_range
    assert set(cfg.env.events) == {"foot_friction", "base_com", "encoder_bias"}
    print("PLAY_CONFIG", sorted(cfg.env.events), cfg.env.episode_length_s, flush=True)
cfg.env.seed = 42
cfg.env.commands["motion"].motion_file = sys.argv[1]
cfg.runner.sampling_mode = "start"
cfg.env.commands["motion"].sampling_mode = "start"
device = setup_device("cuda:0")
env = create_env(cfg.env, 64, device)
try:
    runner = SuperMimicRunner(env, cfg.runner, task, device=device)
    folder = Path(sys.argv[2])

    def load(name):
        return torch.load(folder / (name + ".pt"), map_location=device, weights_only=True)

    runner._wm.load_bundle(load("world_model"))
    actor = runner.policy_learner.actor
    actor.load_state_dict(load("actor"), strict=True)
    runner.policy_learner.critic.load_state_dict(load("critic"), strict=True)
    actor.eval()
    runner._wm.dynamics.eval()
    print("STRICT_RELOAD_OK", flush=True)
    for seed in [42, 1337, 2026]:
        env.unwrapped.seed(seed)
        env.reset()
        runner._seed_sim_history()
        initial = env.get_observations()["full_state"].clone()
        context = {s.name: digest(s.read(env.unwrapped)) for s in runner._sim_context.specs}
        assert set(context) == {"foot_friction", "base_com", "encoder_bias"}, context.keys()
        cmd = runner.motion_cmd
        tracks = []
        xyz_trace = []
        mgr = env.unwrapped.termination_manager
        assert set(mgr.active_terms) == {"motion_end", "time_out", "anchor_pos", "anchor_ori"}
        for name in ("anchor_pos", "anchor_ori"):
            conf = mgr.get_term_cfg(name)
            goal = {"anchor_pos": ("bad_anchor_pos_z_only", 0.25), "anchor_ori": ("bad_anchor_ori", 0.8)}
            assert (conf.func.__name__, conf.params.get("threshold")) == goal[name]
            print("TERM", name, conf.func.__name__, conf.params.get("threshold"), flush=True)
        n = cmd.motion.time_step_total
        assert n == 499 and (cmd.time_steps == 1).all().item(), cmd.time_steps
        dt = float(env.unwrapped.step_dt)
        assert abs(dt - 0.02) < 1e-8
        done_step = torch.zeros(64, dtype=torch.long, device=device)
        reasons = {k: torch.zeros(64, dtype=torch.bool, device=device) for k in mgr.active_terms}
        with torch.no_grad():
            for i in range(1, n):
                # Ignore all samples after the first termination of a slot.
                active = done_step == 0
                assert (cmd.time_steps[active] == i).all().item()
                obs = env.get_observations()
                state = obs["full_state"].to(device)
                rep = runner._representation
                td = runner._build_sim_obs_td(
                    rep.represent(state),
                    rep.extract_aux_state(state),
                    obs["actor"].to(device),
                    runner.motion_cmd.time_steps.to(device).clone(),
                    runner._sim_context.read(env.unwrapped),
                )
                if i == 1:
                    context["actor_obs"] = digest(obs["actor"])
                    policy_inputs = {k: digest(v) for k, v in td.items()}
                act = actor(td)
                track = torch.stack(
                    [
                        torch.linalg.vector_norm(cmd.body_pos_relative_w - cmd.robot_body_pos_w, dim=-1).mean(
                            -1
                        ),
                        torch.linalg.vector_norm(cmd.joint_pos - cmd.robot_joint_pos, dim=-1),
                        torch.linalg.vector_norm(cmd.anchor_pos_w - cmd.robot_anchor_pos_w, dim=-1),
                    ],
                    dim=-1,
                )
                assert track.shape == (64, 3) and torch.isfinite(track[active]).all().item()
                xyz_trace.append(
                    torch.stack(
                        (
                            cmd.anchor_pos_w - cmd._env.scene.env_origins,
                            cmd.robot_anchor_pos_w - cmd._env.scene.env_origins,
                        ),
                        1,
                    ).clone()
                )
                tracks.append(torch.where(active[:, None], track, torch.full_like(track, torch.nan)))
                nxt, rew, done, _ = env.step(act)
                runner._advance_sim_history(nxt["actor"].to(device), done)
                assert (
                    torch.isfinite(nxt["full_state"]).all()
                    and torch.isfinite(act).all()
                    and torch.isfinite(rew).all()
                )
                ended = done.bool().view(-1) & active
                done_step[ended] = i
                for key in reasons:
                    reasons[key] |= ended & mgr.get_term(key).bool()
                if (done_step > 0).all():
                    break
        assert (done_step > 0).all().item()
        assert torch.stack(list(reasons.values())).any(dim=0).all()
        success = reasons["motion_end"] & ~reasons["anchor_pos"] & ~reasons["anchor_ori"]
        assert (done_step[success] == n - 1).all().item()
        sequence = torch.stack(tracks).cpu().numpy()
        full = np.full((498, 64, 3), np.nan, dtype=np.float32)
        full[: len(sequence)] = sequence
        assert np.isfinite(full[:, :, 0]).sum() == int(done_step.sum())
        np.savez_compressed(
            f"{sys.argv[3]}-{seed}.npz",
            errors=full,
            position=torch.stack(xyz_trace).cpu().numpy(),
            success=success.cpu().numpy(),
            steps=done_step.cpu().numpy(),
        )
        print(
            "COMPLETE",
            json.dumps(
                dict(
                    seed=seed,
                    dt=dt,
                    context=context,
                    policy_inputs=policy_inputs,
                    initial=digest(initial),
                    step=done_step.tolist(),
                    success=int(success.sum()),
                    **{k: int(v.sum()) for k, v in reasons.items()},
                )
            ),
            flush=True,
        )
finally:
    env.close()
