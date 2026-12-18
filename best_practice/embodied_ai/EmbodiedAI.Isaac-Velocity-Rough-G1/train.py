"""Train the official Isaac-Velocity-Rough-G1 PPO task on one M890."""

import argparse
import importlib.metadata
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

NAME = "EmbodiedAI.Isaac-Velocity-Rough-G1"
LAB_REF = "e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4"


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False, default=str) + "\n")


def check_card(gpu):
    if gpu < 0:
        raise RuntimeError("GPU must be a nonnegative physical device index")
    rows = subprocess.check_output([
        "nvidia-smi", f"--id={gpu}", "--query-gpu=index,memory.used,utilization.gpu",
        "--format=csv,noheader,nounits",
    ], text=True).strip().splitlines()
    if len(rows) != 1:
        raise RuntimeError("Expected exactly one physical GPU in the preflight query")
    index, used, util = [int(value.strip()) for value in rows[0].split(",")]
    apps = subprocess.check_output([
        "nvidia-smi", f"--id={gpu}", "--query-compute-apps=pid,process_name,used_memory",
        "--format=csv,noheader",
    ], text=True).strip()
    if index != gpu or util != 0 or apps:
        raise RuntimeError(f"GPU {gpu} is busy; no process will be stopped: {apps}")
    return {"physical_gpu": index, "used_mib": used, "utilization_percent": util,
            "compute_apps": apps, "gate": "no compute processes and zero utilization"}


def bootstrap(args, rep):
    source = args.root / "customer_scope" / "isaaclab"
    commit = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if commit != LAB_REF:
        raise RuntimeError(f"IsaacLab baseline mismatch: {commit}")
    if subprocess.check_output(["git", "-C", str(source), "status", "--porcelain"], text=True).strip():
        raise RuntimeError("IsaacLab source must remain unmodified")
    paths = [args.root / "warp117_src"]
    paths += sorted(path for path in (source / "source").glob("isaaclab*") if path.is_dir())
    sys.path[:0] = [str(path) for path in paths]
    import isaaclab
    import torch
    import warp as wp

    if torch.__version__.split("+")[0] != "2.10.0":
        raise RuntimeError(f"Expected inherited Torch 2.10.0, got {torch.__version__}")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Exactly one selected physical GPU must be visible to the training child")
    torch.cuda.set_device(0)
    torch.manual_seed(args.seed)
    wp.config.kernel_cache_dir = str(args.root / "warp_cache")
    wp.set_device("cuda:0")
    if not Path(wp.__file__).resolve().is_relative_to(args.root / "warp117_src"):
        raise RuntimeError("Warp must use the locally rebuilt source")
    device = wp.get_device("cuda:0")
    if "890" not in device.name and "PPU" not in device.name:
        raise RuntimeError(f"Expected M890, got {device.name}")
    rep["runtime"] = {"torch": torch.__version__, "torch_file": torch.__file__,
                      "warp": wp.__version__, "warp_file": wp.__file__,
                      "isaaclab_file": isaaclab.__file__, "isaaclab_commit": commit,
                      "device": device.name, "visible_devices": os.environ["CUDA_VISIBLE_DEVICES"]}


def start_kit(args):
    import isaacsim
    from kit_app import KitApp

    isaac_root = Path(isaacsim.__file__).parent
    os.environ["ISAAC_PATH"] = str(isaac_root)
    argv = ["--no-window", "--allow-root", "--/app/window/enabled=false",
            "--/app/extensions/registryEnabled=false", "--/app/settings/persistent=false",
            "--/app/fastShutdown=false", "--/app/uploadDumpsOnStartup=false",
            "--/crashreporter/enabled=false", "--/crashreporter/url=",
            f"--/app/userConfigPath={args.out}/user.config.json", f"--/log/file={args.out}/kit.log",
            "--ext-folder", str(isaac_root / "exts"),
            "--ext-folder", str(isaac_root / "extscache"),
            "--enable", "omni.kit.loop-isaac", "--enable", "omni.usd",
            "--enable", "isaacsim.core.version", "--/app/runLoops/main/rateLimitEnabled=false",
            "--/app/useFabricSceneDelegate=false"]
    app = KitApp()
    app.startup(argv)
    if not app.is_running():
        raise RuntimeError("Kit did not start")
    return app


def monitor_buffers(pm, rep):
    """Track the high-water marks inside the same graph as each solver substep."""
    import warp as wp
    from mujoco_warp._src.types import OverflowType

    @wp.kernel
    def sample(nefc: wp.array(dtype=int), contacts: wp.array(dtype=int),
               overflow: wp.array(dtype=int), peaks: wp.array(dtype=int)):
        i = wp.tid()
        if i == 0:
            peaks[0] += 1
            peaks[1] = wp.max(peaks[1], contacts[0])
        wp.atomic_max(peaks, 2, nefc[i])
        if overflow[i] != 0:
            wp.atomic_or(peaks, 3, overflow[i])

    solver = pm._solver
    data = solver.mjw_data
    contacts = pm.get_contacts()
    peaks = wp.zeros(4, dtype=int, device=data.nefc.device)
    original = solver.step
    mask = int(OverflowType.NEFC | OverflowType.NJMAX_NNZ | OverflowType.BROADPHASE | OverflowType.NARROWPHASE)
    limit = min(data.naconmax, contacts.rigid_contact_max)

    def monitored_step(*args, **kwargs):
        result = original(*args, **kwargs)
        wp.launch(sample, dim=data.nworld, device=data.nefc.device,
                  inputs=[data.nefc, contacts.rigid_contact_count, data.overflow, peaks])
        return result

    solver.step = monitored_step

    def check(expected):
        count, contact_peak, row_peak, flags = map(int, peaks.numpy())
        rep["buffer_usage"] = dict(substeps=count, max_contacts=contact_peak, contact_capacity=limit,
                                   max_rows=row_peak, row_capacity=data.njmax, overflow_flags=flags)
        if count != expected or contact_peak >= limit or row_peak >= data.njmax or flags & mask:
            raise RuntimeError(f"Buffer validation failed. Retry with standard buffers. {rep['buffer_usage']}")

    return check


def child(args):
    rep = {"training_pass": False, "phase": "bootstrap", "gpu": args.gpu,
           "num_envs": args.num_envs, "seed": args.seed, "pid": os.getpid()}
    app = env = None
    try:
        bootstrap(args, rep)
        app = start_kit(args)
        rep["phase"] = "environment"
        save_json(args.out / "child.json", rep)
        import newton
        import torch
        from isaaclab.envs import ManagerBasedRLEnv
        from isaaclab_tasks.core.velocity.config.g1.rough_env_cfg import G1RoughEnvCfg
        from isaaclab_tasks.core.velocity.config.g1.agents.rsl_rl_ppo_cfg import G1RoughPPORunnerCfg
        from isaaclab_tasks.utils.hydra import resolve_presets
        from isaaclab_rl.rsl_rl import (RslRlVecEnvWrapper, check_rsl_rl_version,
                                        create_rsl_rl_runner, handle_deprecated_rsl_rl_cfg)

        cfg = resolve_presets(G1RoughEnvCfg())
        cfg.sim.device = "cuda:0"
        cfg.sim.visualizer_cfgs = []
        cfg.sim.create_stage_in_memory = True
        cfg.scene.num_envs = args.num_envs
        cfg.seed = args.seed
        rep["compact_buffers"] = args.compact_buffers
        if args.compact_buffers:
            # Bound scratch space only. Keep the solver algorithm and tolerances unchanged.
            cfg.sim.physics.solver_cfg.njmax = 300
            cfg.sim.physics.solver_cfg.nconmax = 32
        if args.robot_usd:
            cfg.scene.robot.spawn.usd_path = str(args.robot_usd)
        rep["robot_asset"] = cfg.scene.robot.spawn.usd_path
        rep["physics_cfg"] = type(cfg.sim.physics).__name__
        rep["solver_cfg"] = type(cfg.sim.physics.solver_cfg).__name__
        rep["cuda_graph"] = bool(cfg.sim.physics.use_cuda_graph)
        save_json(args.out / "environment.json", cfg.to_dict())
        save_json(args.out / "child.json", rep)
        # MJWarp chooses the factor layout when allocating its model and data.
        # Keep the override local to construction in the isolated training child.
        rep["sparse_inertia"] = args.sparse_inertia
        if args.sparse_inertia:
            if importlib.metadata.version("mujoco-warp") != "3.12.0":
                raise RuntimeError("Sparse inertia requires the pinned MJWarp version")
            from mujoco_warp._src import types as mjw_types

            previous_limit = mjw_types.M_BLOCK_DENSE_MAX
            try:
                mjw_types.M_BLOCK_DENSE_MAX = 32
                env = ManagerBasedRLEnv(cfg=cfg)
            finally:
                mjw_types.M_BLOCK_DENSE_MAX = previous_limit
        else:
            env = ManagerBasedRLEnv(cfg=cfg)
        pm = env.sim.physics_manager
        if args.sparse_inertia:
            model, data = pm._solver.mjw_model, pm._solver.mjw_data
            rep["inertia_layout"] = dict(dofs=int(model.nv), entries=int(model.nC),
                                         dense_entries=int(model.qLD_block_total),
                                         levels=len(model.qLD_updates))
            if (model.nv != 43 or model.qLD_block_total or model.M_tiles
                    or not model.qLD_updates or data.qLD.shape[1] != model.nC):
                raise RuntimeError(f"Unexpected G1 sparse inertia layout: {rep['inertia_layout']}")
        rep.update(model_device=str(pm.backend.model.device),
                   world_count=int(pm.backend.model.world_count),
                   solver=type(pm._solver).__module__ + "." + type(pm._solver).__name__,
                   newton=importlib.metadata.version("newton"),
                   mujoco_warp=importlib.metadata.version("mujoco-warp"))
        if (rep["physics_cfg"] != "NewtonCfg" or rep["solver_cfg"] != "MJWarpSolverCfg"
                or rep["model_device"] != "cuda:0" or rep["world_count"] != args.num_envs
                or getattr(pm._solver, "use_mujoco_cpu", False)):
            raise RuntimeError("Expected Newton/MJWarp GPU physics and the requested world count")
        rep["mesh_query"] = args.mesh_query
        if args.mesh_query:
            if rep["newton"] != "1.6.1":
                raise RuntimeError("Mesh scheduling requires Newton 1.6.1")
            from newton._src.geometry.narrow_phase import ENABLE_TILE_BVH_QUERY

            narrow = pm._collision_pipeline.narrow_phase
            current = (narrow.tile_size_mesh_convex, narrow.num_tile_blocks, narrow.mesh_triangle_block_dim)
            if not ENABLE_TILE_BVH_QUERY or not narrow.reduce_contacts or current != (256, 256, 32):
                raise RuntimeError(f"Unexpected G1 mesh query configuration: {current}")
            # Retain the tiled BVH traversal, triangle tests and contact reducer.
            # Change only the launch dimensions on this environment's pipeline.
            narrow.tile_size_mesh_convex = 32
            narrow.num_tile_blocks = 4096
            narrow.mesh_triangle_block_dim = 128
            pm._invalidate_graph()
            rep["mesh_schedule"] = dict(tile_size=narrow.tile_size_mesh_convex,
                                        tile_blocks=narrow.num_tile_blocks,
                                        contact_block=narrow.mesh_triangle_block_dim)
        check_buffers = monitor_buffers(pm, rep) if args.compact_buffers else None
        version = check_rsl_rl_version()
        agent_cfg = resolve_presets(G1RoughPPORunnerCfg())
        agent_cfg.device = "cuda:0"
        agent_cfg.seed = args.seed
        agent_cfg.logger = "tensorboard"
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, version)
        target = agent_cfg.max_iterations if args.iters == -1 else args.iters
        rep.update(rsl_rl=version, official_iterations=agent_cfg.max_iterations,
                   target_iterations=target, num_steps_per_env=agent_cfg.num_steps_per_env)
        save_json(args.out / "agent.json", agent_cfg.to_dict())
        wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        runner = create_rsl_rl_runner(wrapped, agent_cfg, log_dir=str(args.out / "tb"))
        if args.resume:
            runner.load(str(args.resume))
            rep["resume_from"] = str(args.resume)
        start = int(runner.current_learning_iteration)
        if target <= start:
            raise RuntimeError("Target iterations must exceed the restored iteration")
        rep["start_iteration"] = start
        snapshots = {name: [p.detach().clone() for p in model.parameters()]
                     for name, model in (("actor", runner.alg.actor), ("critic", runner.alg.critic))}
        original_save = runner.save
        def save_checkpoint(path, infos=None):
            return original_save(str(args.checkpoints / Path(path).name), infos)
        runner.save = save_checkpoint
        original_log = runner.logger.log
        updates = []
        with (args.out / "progress.jsonl").open("w") as stream:
            def log_iteration(**kw):
                if check_buffers:
                    expected = (len(updates) + 1) * agent_cfg.num_steps_per_env
                    check_buffers(expected * cfg.decimation * cfg.sim.physics.num_substeps)
                rewards = list(runner.logger.rewbuffer)
                row = {"iteration": int(kw["it"]), "collection_s": float(kw["collect_time"]),
                       "learning_s": float(kw["learn_time"]), "learning_rate": float(kw["learning_rate"]),
                       "loss": {key: float(value) for key, value in kw["loss_dict"].items()},
                       "mean_episode_reward": sum(rewards) / len(rewards) if rewards else None}
                if not row["loss"] or not all(math.isfinite(value) for value in row["loss"].values()):
                    raise RuntimeError("Empty or nonfinite PPO losses")
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                stream.flush()
                updates.append(row["iteration"])
                return original_log(**kw)
            runner.logger.log = log_iteration
            rep["phase"] = "learning"
            save_json(args.out / "child.json", rep)
            started = time.monotonic()
            runner.learn(num_learning_iterations=target - start, init_at_random_ep_len=False)
            torch.cuda.synchronize()
            rep["learning_wall_s"] = time.monotonic() - started
        deltas = {}
        for name, model in (("actor", runner.alg.actor), ("critic", runner.alg.critic)):
            parameters = list(model.parameters())
            if not all(bool(torch.isfinite(p).all()) for p in parameters):
                raise RuntimeError(f"Nonfinite {name} parameters")
            deltas[name] = max(float((p.detach() - before).abs().max())
                               for p, before in zip(parameters, snapshots[name]))
        final = int(runner.current_learning_iteration)
        checkpoint = args.checkpoints / f"model_{final}.pt"
        checkpoint_data = torch.load(checkpoint, map_location="cpu", weights_only=False)
        rep.update(completed_updates=len(updates), final_iteration=final,
                   parameter_max_abs_delta=deltas, checkpoint=str(checkpoint),
                   checkpoint_iteration=int(checkpoint_data["iter"]),
                   checkpoint_keys=sorted(checkpoint_data),
                   peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30)
        if (updates != list(range(start, target)) or final != target - 1
                or checkpoint_data["iter"] != final or not all(value > 0 for value in deltas.values())):
            raise RuntimeError("Training/update/checkpoint verification failed")
        rep.update(training_pass=True, phase="complete")
    except BaseException as error:
        rep.update(error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
        traceback.print_exc()
    finally:
        if env is not None:
            try:
                env.close()
            except BaseException:
                rep["environment_shutdown_error"] = traceback.format_exc()
                rep["training_pass"] = False
        if app is not None:
            try:
                rep["shutdown_code"] = app.shutdown()
            except BaseException:
                rep["kit_shutdown_error"] = traceback.format_exc()
                rep["training_pass"] = False
        save_json(args.out / "child.json", rep)
    return 0 if rep["training_pass"] else 1


def parent(args):
    if os.environ.get("OMNI_KIT_ACCEPT_EULA", "").lower() not in ("yes", "y", "1"):
        raise RuntimeError("Set OMNI_KIT_ACCEPT_EULA=yes only after accepting NVIDIA's EULA")
    if args.out.exists() or args.checkpoints.exists():
        raise RuntimeError("Use new output and checkpoint directories; existing runs are never overwritten")
    preflight = check_card(args.gpu)
    args.out.mkdir(parents=True)
    args.checkpoints.mkdir(parents=True)
    environment = os.environ.copy()
    for variable, folder in {"HOME": "home", "XDG_CACHE_HOME": "cache", "XDG_CONFIG_HOME": "config",
                             "XDG_DATA_HOME": "data", "TMPDIR": "tmp"}.items():
        directory = args.out / folder
        directory.mkdir()
        environment[variable] = str(directory)
    environment.update(CUDA_VISIBLE_DEVICES=str(args.gpu), OMNI_KIT_ALLOW_ROOT="1",
                       OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4", MKL_NUM_THREADS="4",
                       PYTHONUNBUFFERED="1")
    for key in ("WORLD_SIZE", "RANK", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT", "PYTHONPATH"):
        environment.pop(key, None)
    cache = args.root / "asset_cache"
    cache.mkdir(exist_ok=True)
    environment["TMPDIR"] = str(cache)
    cmd = [sys.executable, str(Path(__file__).resolve()), "--child", "--root", str(args.root),
           "--out", str(args.out), "--checkpoints", str(args.checkpoints), "--gpu", str(args.gpu),
           "--num-envs", str(args.num_envs), "--iters", str(args.iters), "--seed", str(args.seed)]
    if args.mesh_query:
        cmd.append("--mesh-query")
    if args.sparse_inertia:
        cmd.append("--sparse-inertia")
    if args.compact_buffers:
        cmd.append("--compact-buffers")
    for flag, value in (("--resume", args.resume), ("--robot-usd", args.robot_usd)):
        if value:
            cmd += [flag, str(value)]
    rep = {"recipe": NAME, "preflight": preflight, "training_pass": False,
           "command": cmd, "timed_out": False}
    started = time.monotonic()
    with (args.out / "stdout.log").open("w") as output:
        proc = subprocess.Popen(cmd, env=environment, stdout=output, stderr=subprocess.STDOUT,
                                cwd=args.out, start_new_session=True)
        try:
            proc.wait(timeout=args.timeout)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            rep["timed_out"] = True
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
    rep.update(returncode=proc.returncode, elapsed_s=time.monotonic() - started)
    report = args.out / "child.json"
    rep["child"] = json.loads(report.read_text()) if report.exists() else {}
    kit_log = args.out / "kit.log"
    errors = [line for line in kit_log.read_text(errors="replace").splitlines() if "[Error]" in line] if kit_log.exists() else []
    rep["kit_errors"] = errors
    rep["log_clean"] = kit_log.exists() and kit_log.stat().st_size > 0 and not errors
    rep["training_pass"] = proc.returncode == 0 and not rep["timed_out"] and rep["child"].get("training_pass") is True
    save_json(args.out / "result.json", rep)
    print(json.dumps(rep, indent=2))
    return 0 if rep["training_pass"] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=6)
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--iters", type=int, default=16, help="Use -1 for the full baseline budget")
    parser.add_argument("--mesh-query", action="store_true",
                        help="Tune Newton mesh query and contact launch sizes for G1 on M890")
    parser.add_argument("--sparse-inertia", action="store_true",
                        help="Use the built-in sparse LDL inertia solve for the pinned G1 model")
    parser.add_argument("--compact-buffers", action="store_true",
                        help="Use smaller monitored solver buffers for the single-card benchmark")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=float, default=3600)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--robot-usd", type=Path, help="Optional local self-contained G1 USD; otherwise use upstream assets")
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    for key in ("root", "out", "checkpoints", "resume", "robot_usd"):
        value = getattr(args, key)
        if value is not None:
            setattr(args, key, value.resolve())
    if args.gpu < 0 or args.num_envs < 1 or args.iters == 0 or args.iters < -1 or args.timeout <= 0:
        parser.error("Use a nonnegative GPU index, positive environments/timeout, and iterations > 0 or -1")
    for path in (args.resume, args.robot_usd):
        if path is not None and not path.is_file():
            parser.error(f"Missing input file: {path}")
    return child(args) if args.child else parent(args)


if __name__ == "__main__":
    raise SystemExit(main())
