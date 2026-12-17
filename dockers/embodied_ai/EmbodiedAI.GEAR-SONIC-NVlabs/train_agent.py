#!/usr/bin/env python3
# Copyright 2025 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Fix sys.path: when running as `python gear_sonic/train_agent_trl.py`, Python adds
# gear_sonic/ to sys.path[0], causing `from trl import ...` to resolve to our local
# gear_sonic/trl/ instead of the HuggingFace trl package. Replace with repo root.
import sys
import os
_script_dir = os.path.dirname(os.path.abspath(__file__))
_repo_root = os.environ["WBC_REPO"]  # Source checkout assembled by setup
if _script_dir in sys.path:
    sys.path.remove(_script_dir)
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

try:
    import isaaclab  # noqa: F401
except ImportError:
    print(
        "\n"
        "ERROR: Isaac Lab is required for training but not installed.\n"
        "\n"
        "Isaac Lab is not a pip dependency — it must be installed separately.\n"
        "Follow the official guide:\n"
        "  https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html\n"
        "\n"
        "After installing, activate the Isaac Lab conda/venv environment\n"
        "before running this script.\n"
    )
    sys.exit(1)

import glob
import logging
import os
from pathlib import Path
import re
import sys

from filelock import FileLock
import hydra
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from loguru import logger
from omegaconf import DictConfig, OmegaConf
import yaml

# staging copy: torch/wandb-touching imports deferred until after Kit startup
from gear_sonic.utils.config_utils import register_rl_resolvers
from gear_sonic.utils.obs_utils import get_group_term_obs_shape

register_rl_resolvers()


def resume_training(config):
    if config.get("checkpoint", None) is not None:
        last_existing_checkpoint = config.checkpoint
    elif config.get("experiment_dir", None) is not None:
        last_existing_checkpoint = os.path.join(config.experiment_dir, "last.pt")
    else:
        # Use experiment_dir to find the checkpoint, rather than reconstructing
        # from config.project_name which can differ from the actual filesystem path.
        experiment_dir_base = re.sub(r"-\d{8}_\d{6}$", "", config.experiment_dir)
        checkpoints = sorted(glob.glob(os.path.join(f"{experiment_dir_base}-*", "last.pt")))
        if not checkpoints:
            print(f"No checkpoint found matching {experiment_dir_base}-*/last.pt, starting fresh")
            return
        last_existing_checkpoint = checkpoints[-1]
    experiment_dir = os.path.dirname(last_existing_checkpoint)
    config.experiment_dir = experiment_dir
    config.checkpoint = last_existing_checkpoint
    print(f"Resuming training from {last_existing_checkpoint}")


def resume_checkpoint(config):
    config.checkpoint = config.checkpoint


def create_manager_env(config, device, args_cli):

    # import wandb

    from isaaclab.envs import (
        ManagerBasedRLEnv,
    )

    from gear_sonic.envs.wrapper.manager_env_wrapper import ManagerEnvWrapper

    env_instance_cfg = custom_instantiate(config.manager_env)
    # staging copy: PPU staging fabric plugin iface mismatch (IStageReaderWriter
    # v0.14 vs v0.12); e-line probe recipe runs with fabric off.
    env_instance_cfg.sim.use_fabric = False

    # staging compat: urdf importer 2.3.10 (isaacsim 4.5) lacks
    # set_merge_fixed_ignore_inertia (added in 2.4.x). The old importer already
    # merges fixed joints per set_merge_fixed_joints, so guard-skip that call.
    # Body mirrors IsaacLab urdf_converter._get_urdf_import_config verbatim
    # except for the guarded setter.
    from isaaclab.sim.converters.urdf_converter import UrdfConverter
    from isaacsim.asset.importer.urdf import _urdf
    urdf_path = Path(_urdf.__file__).resolve()
    if not urdf_path.is_relative_to(Path(os.environ["URDF_EXTS"]).resolve()):
        raise RuntimeError(f"Unexpected URDF binding {urdf_path}")
    print("URDF_BINDING", urdf_path, flush=True)

    def _urdf_import_config_compat(self):
        import omni.kit.commands

        _, import_config = omni.kit.commands.execute("URDFCreateImportConfig")
        import_config.set_distance_scale(1.0)
        import_config.set_make_default_prim(True)
        import_config.set_create_physics_scene(False)
        import_config.set_density(self.cfg.link_density)
        import_config.set_convex_decomp(self.cfg.collider_type == "convex_decomposition")
        import_config.set_collision_from_visuals(self.cfg.collision_from_visuals)
        import_config.set_merge_fixed_joints(self.cfg.merge_fixed_joints)
        if hasattr(import_config, "set_merge_fixed_ignore_inertia"):
            import_config.set_merge_fixed_ignore_inertia(self.cfg.merge_fixed_joints)
        import_config.set_fix_base(self.cfg.fix_base)
        import_config.set_self_collision(self.cfg.self_collision)
        import_config.set_parse_mimic(self.cfg.convert_mimic_joints_to_normal_joints)
        import_config.set_replace_cylinders_with_capsules(self.cfg.replace_cylinders_with_capsules)
        return import_config

    UrdfConverter._get_urdf_import_config = _urdf_import_config_compat
    print("[STAGING] UrdfConverter guarded setter active (official importer 2.3.10)", flush=True)

    # Iteratively check the difference in attribute of env_instance_cfg1 and env_instance_cfg, print out the difference
    def compare_attrs(obj1, obj2, prefix=""):
        # Only compare attributes that do not start with '__' and are not methods
        attrs1 = set(dir(obj1))
        attrs2 = set(dir(obj2))
        common_attrs = attrs1 & attrs2
        for attr in sorted(common_attrs):
            if (
                attr.startswith("__")
                or callable(getattr(obj1, attr))
                or callable(getattr(obj2, attr))
            ):
                continue
            try:
                val1 = getattr(obj1, attr)
                val2 = getattr(obj2, attr)
            except Exception:
                continue
            # Recursively compare if both are objects with __dict__ or are dicts
            if isinstance(val1, dict | DictConfig) and isinstance(val2, dict | DictConfig):
                compare_attrs(val1, val2, prefix + attr + ".")
            elif hasattr(val1, "__dict__") and hasattr(val2, "__dict__"):
                compare_attrs(val1, val2, prefix + attr + ".")
            else:
                if isinstance(val1, list):
                    val1 = tuple(val1)
                if isinstance(val2, list):
                    val2 = tuple(val2)
                if val1 != val2:
                    print(
                        f"\nDifference found at '{prefix}{attr}':\n"
                        f"  - env_instance_cfg1: {val1!r}\n"
                        f"  - env_instance_cfg : {val2!r}\n"
                    )

    env_instance_cfg.seed = config.seed
    env_instance_cfg.sim.device = device
    env_instance_cfg.config["headless"] = args_cli.headless
    env = ManagerBasedRLEnv(
        cfg=env_instance_cfg, render_mode="rgb_array" if not args_cli.headless else None
    )

    # The pinned ManagerEnvWrapper does not implement close().
    globals()["_recipe_env"] = env
    env = ManagerEnvWrapper(env, env_instance_cfg.config)
    return env


@hydra.main(config_path=os.path.join(_repo_root, "gear_sonic", "config"), config_name="base", version_base="1.1")
def main(config: OmegaConf):
    simulator_type = "IsaacSim"
    env_config = config.manager_env
    # staging copy: start Kit BEFORE torch/accelerate/wandb init (e-line probe ordering)
    device = "cuda:0"
    config.multi_gpu = False
    # Setup simulator similar to train_agent.py

    if simulator_type == "IsaacSim":
        try:
            with open("./rl/simulator/isaacsim/.isaacsim_version", encoding="utf-8") as f:
                DEFAULT_ISAACSIM_VERSION = f.read().strip()
        except FileNotFoundError:
            DEFAULT_ISAACSIM_VERSION = "4.5"

        if DEFAULT_ISAACSIM_VERSION == "4.5":
            from isaaclab.app import AppLauncher
        elif DEFAULT_ISAACSIM_VERSION == "4.2":
            logger.warning("Using IsaacSim 4.2, replacing isaaclab with omni.isaac.lab")
            from omni.isaac.lab.app import AppLauncher  # 4.2

            # from isaaclab.app import AppLauncher # not working
            # from omni.isaac.lab.app import AppLauncher

        import argparse

        parser = argparse.ArgumentParser(description="Train an RL agent with TRL.")
        AppLauncher.add_app_launcher_args(parser)

        ######################################################### ZL: fix isaacsim 4.5 rendering #########################################################
        args_cli, hydra_args = parser.parse_known_args()
        sys.argv = [sys.argv[0]] + hydra_args
        args_cli.num_envs = config.num_envs
        args_cli.seed = config.seed
        args_cli.env_spacing = env_config.config.env_spacing  # config.env_spacing
        args_cli.output_dir = config.output_dir
        # Enable cameras if enable_cameras, render_results, render_ego, or overview_camera is True
        args_cli.enable_cameras = (
            env_config.config.get("enable_cameras", False)
            or env_config.config.get("render_results", False)
            or env_config.config.get("render_ego", False)
            or env_config.config.get("overview_camera", False)
        )
        args_cli.headless = config.headless
        # Let Kit return to Python so cleanup and completion evidence can run.
        args_cli.fast_shutdown = False
        args_cli.multi_gpu = config.multi_gpu
        args_cli.distributed = config.multi_gpu
        args_cli.device = device

        # An optional offline mirror must be visible inside the training container.
        asset_root = os.environ.get("GEAR_ASSET_ROOT")
        if asset_root:
            grid = Path(asset_root) / "Isaac/Environments/Grid/default_environment.usd"
            if not grid.is_absolute() or not grid.is_file() or any(c.isspace() for c in asset_root):
                raise ValueError("GEAR_ASSET_ROOT requires an absolute, whitespace-free path with the Grid USD")
        args_cli.kit_args = (
            "--/log/level=error --/log/fileLogLevel=error --/log/outputStreamLevel=error "
            "--/app/python/disableGCDuringStartup=false "
            f"--/physics/ppuHeadlessCuda=true --/physics/ppuHeadlessDevice=0 --ext-folder {os.environ['PHYSX_STAGING']} --enable omni.physx-107.3.0-oss.0 --enable omni.physx.tensors-107.3.0-oss.0 --enable omni.physics.tensors-107.3.0-oss.0 --enable omni.physx.fabric-107.3.0-oss.0 --enable omni.convexdecomposition-107.3.0-oss.0 --enable omni.localcache-107.3.0-oss.0 --enable omni.kvdb-107.3.0-oss.0 --enable omni.physx.foundation-107.3.0-oss.1 --enable omni.physx.cooking-107.3.0-oss.1 --enable omni.usd.schema.physx-107.3.0-oss.0 --enable omni.usdphysics-107.3.0-oss.0 --enable omni.physx.stageupdate-107.3.0-oss.0 --ext-folder {os.environ['URDF_EXTS']} --enable isaacsim.asset.importer.urdf-2.3.10+106.4.0.lx64.r.cp310"
        )

        if asset_root:
            args_cli.kit_args += f" --/persistent/isaac/asset_root/cloud={asset_root}"

        # AppLauncher can't handle multiple processes creating it at the same time so we need a lock
        _lock_path = "/tmp/isaaclab_app_launcher.lock"
        _local_rank = int(os.environ.get("LOCAL_RANK", 0))
        with FileLock(_lock_path):
            app_launcher = AppLauncher(args_cli)

        simulation_app = app_launcher.app
        globals()["_recipe_app"] = simulation_app

        # Restore normal garbage collection after Kit startup.
        import gc

        gc.enable()
        gc.set_threshold(700, 10, 10)
        print(
            f"[GCFIX] gc_enabled={gc.isenabled()} threshold={gc.get_threshold()}",
            flush=True,
        )

    # staging copy: Kit's pip_prebundle shadows venv packages (e.g. old botocore
    # breaks trl import). Demote prebundle paths to the end (kept as fallback),
    # purge stale prebundle-loaded modules, then force-load venv botocore by
    # file location so its __path__ pins all submodules to the venv copy.
    _pre = [p for p in sys.path if "pip_prebundle" in p]
    if _pre:
        sys.path[:] = [p for p in sys.path if "pip_prebundle" not in p] + _pre
    for _m in [m for m in list(sys.modules) if m.split(".")[0] in ("botocore", "s3transfer")]:
        _f = getattr(sys.modules[_m], "__file__", "") or ""
        if "pip_prebundle" in _f:
            del sys.modules[_m]
    print(f"[STAGING] prebundle_paths={len(_pre)} botocore_cached={getattr(sys.modules.get('botocore'), '__file__', None)}", flush=True)
    import importlib.util as _ilu
    _venv_sp = os.path.join(os.environ["VIRTUAL_ENV"], "lib", "python3.10", "site-packages")
    _spec = _ilu.spec_from_file_location("botocore", _venv_sp + "/botocore/__init__.py", submodule_search_locations=[_venv_sp + "/botocore"])
    _mod = _ilu.module_from_spec(_spec)
    sys.modules["botocore"] = _mod
    _spec.loader.exec_module(_mod)
    print(f"[STAGING] botocore_pinned={_mod.__file__}", flush=True)
    # staging copy: OmniFinder (omni.kit.scripting, sys.meta_path[0]) can resolve
    # packages from extension pip_prebundle regardless of sys.path/parent __path__.
    # Guard it to skip prebundle origins so venv site-packages wins consistently.
    _ff_entry = None
    _ff_patched = False
    try:
        _ff_entry = next(f for f in sys.meta_path if getattr(f, "__name__", type(f).__name__) == "FastFinder")
        _cls = _ff_entry if isinstance(_ff_entry, type) else type(_ff_entry)
        _raw = _cls.__dict__.get("find_spec")
        def _is_prebundle(_spec):
            return _spec is not None and "pip_prebundle" in str(getattr(_spec, "origin", "") or "")
        if isinstance(_raw, classmethod):
            _origf = _raw.__func__
            def _guarded_cm(cls, fullname, path, target=None):
                _spec = _origf(cls, fullname, path, target)
                return None if _is_prebundle(_spec) else _spec
            _cls.find_spec = classmethod(_guarded_cm)
            _ff_patched = True
        elif callable(_raw):
            def _guarded_fn(self, fullname, path, target=None):
                _spec = _raw(self, fullname, path, target)
                return None if _is_prebundle(_spec) else _spec
            _cls.find_spec = _guarded_fn
            _ff_patched = True
        print(f"[STAGING] fastfinder_prebundle_guard={'ON' if _ff_patched else 'UNSUPPORTED'}", flush=True)
    except Exception as _e:
        print(f"[STAGING] fastfinder_guard_failed={_e!r}", flush=True)
    if not _ff_patched and _ff_entry is not None:
        # fallback: lift FastFinder out while heavy (venv) imports run; reinsert later
        sys.meta_path.remove(_ff_entry)
        print("[STAGING] fastfinder_lifted=ON", flush=True)

    # staging copy: heavy imports after Kit is up (PPU CUDA init ordering)
    import wandb
    from gear_sonic.trl.utils.common import (
        custom_instantiate,
        get_filtered_state_dict,
        materialize_lazy_params,
        wandb_run_exists,
    )
    from gear_sonic.utils.common import seeding
    # staging copy: promote to module globals (module-level helpers use them)
    globals().update(
        wandb=wandb,
        custom_instantiate=custom_instantiate,
        get_filtered_state_dict=get_filtered_state_dict,
        materialize_lazy_params=materialize_lazy_params,
        wandb_run_exists=wandb_run_exists,
        seeding=seeding,
    )
    _bc = sys.modules.get("botocore")
    print(f"[STAGING] pre_trl botocore_file={getattr(_bc, '__file__', None)} botocore_path={list(getattr(_bc, '__path__', []))}", flush=True)
    print(f"[STAGING] pre_trl syspath={sys.path}", flush=True)
    for _i, _f in enumerate(sys.meta_path):
        print(f"[STAGING] meta_path[{_i}]={_f!r} module={getattr(type(_f), '__module__', '?')}", flush=True)
    import botocore.httpchecksum as _bch
    print(f"[STAGING] pre_trl httpchecksum_file={_bch.__file__}", flush=True)

    from transformers import HfArgumentParser
    from trl import ModelConfig, PPOConfig, ScriptArguments

    # Setup model components
    parser = HfArgumentParser((ScriptArguments, PPOConfig, ModelConfig))

    if config.get("resume", False):
        resume_training(config)
    elif config.get("checkpoint", None) is not None:
        resume_checkpoint(config)

    config.algo.trl.output_dir = str(Path(config.experiment_dir))

    script_args, training_args, model_args = parser.parse_dict(config.algo.trl)

    # Add exp_name from main config to training_args
    training_args.exp_name = config.experiment_name

    from datetime import timedelta

    from accelerate import Accelerator, DistributedDataParallelKwargs, InitProcessGroupKwargs
    import torch  # noqa: E402

    # staging copy: PPU cp310 torch 2.7 cat kernel defect -> copy-based override
    import ppu_cat_patch  # noqa: F401
    import ppu_multinomial_patch  # noqa: F401
    import ppu_tensordict_shim  # noqa: F401
    import ppu_bincount_patch  # noqa: F401

    # staging copy: restore FastFinder (lifted fallback) before any omni.* imports
    if not _ff_patched and _ff_entry is not None and _ff_entry not in sys.meta_path:
        sys.meta_path.insert(0, _ff_entry)
        print("[STAGING] fastfinder_restored=ON", flush=True)

    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=False)
    kwargs = InitProcessGroupKwargs(timeout=timedelta(seconds=6000))
    accelerator = Accelerator(
        gradient_accumulation_steps=training_args.gradient_accumulation_steps,
        kwargs_handlers=[ddp_kwargs, kwargs],
    )

    device = str(accelerator.device)
    if device == "cuda":
        device = "cuda:0"
    config.multi_gpu = accelerator.num_processes > 1
    if config.multi_gpu:
        config.global_rank = accelerator.process_index
        config.seed += accelerator.process_index
        config.algo.config.global_rank = accelerator.process_index
        config.algo.config.world_size = accelerator.num_processes
    seeding(config.seed)

    meta_path = Path(config.experiment_dir) / "meta.yaml"
    if meta_path.exists():
        meta = yaml.safe_load(open(meta_path))
        config.wandb.wandb_id = meta["wandb_run"]
        print(f"resume wandb from run: {config.wandb.wandb_id}")

    unresolved_conf = OmegaConf.to_container(config, resolve=False)
    if config.use_wandb and accelerator.is_main_process:
        project_name = f"{config.project_name}"
        run_name = config.experiment_dir.replace(f"{config.base_dir}/{project_name}/", "")
        wandb_dir = Path(config.wandb.wandb_dir)
        wandb_dir.mkdir(exist_ok=True, parents=True)
        wandb_group = None if config.wandb.wandb_id is not None else config.wandb.wandb_group
        logger.info(f"Saving wandb logs to {wandb_dir}")
        wandb.init(
            project=project_name,
            entity=config.wandb.wandb_entity,
            name=run_name,
            sync_tensorboard=True,
            config=unresolved_conf,
            dir=wandb_dir,
            id=config.wandb.wandb_id,
            group=wandb_group,
            resume="allow",
        )


    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = False

    from gear_sonic.utils.logging import HydraLoggerBridge

    # resolve=False is important otherwise overrides
    # at inference time won't work properly
    # also, I believe this must be done before instantiation

    # logging to hydra log file
    hydra_log_path = os.path.join(HydraConfig.get().runtime.output_dir, "train.log")
    logger.remove()
    logger.add(hydra_log_path, level="DEBUG")
    console_log_level = os.environ.get("LOGURU_LEVEL", "INFO").upper()
    logger.add(sys.stdout, level=console_log_level, colorize=True)
    logging.basicConfig(level=logging.DEBUG)
    logging.getLogger().addHandler(HydraLoggerBridge())

    # Setup wandb if enabled
    os.chdir(hydra.utils.get_original_cwd())

    # Save config and meta BEFORE env creation so eval jobs can postprocess
    # checkpoint configs even if training crashes during env init.
    experiment_save_dir = Path(config.experiment_dir)
    if accelerator.is_main_process:
        experiment_save_dir.mkdir(exist_ok=True, parents=True)
        logger.info(f"Saving config file to {experiment_save_dir}")
        with open(experiment_save_dir / "config.yaml", "w") as file:
            OmegaConf.save(unresolved_conf, file)
        meta = {"wandb_run": wandb.run.id if wandb_run_exists() else None}
        meta["max_train_steps"] = config.algo.config.num_learning_iterations
        yaml.safe_dump(meta, open(meta_path, "w"))
        print("saved meta:", meta)

    # Initialize environment
    env_config.config.save_rendering_dir = str(Path(config.experiment_dir) / "renderings_training")
    env_config.config.experiment_dir = str(Path(config.experiment_dir))

    env = create_manager_env(config, device, args_cli)
    if config.get("replay", False):
        _save_video_path = config.get("replay_save_video", None)
        env.run_replay(
            start_time_step=-1,
            loop=config.get("replay_loop_num", True),
            save_video_path=_save_video_path,
            grid_spacing=config.get("replay_grid_spacing", 2.0),
        )
        return
    if config.get("vplanner_replay", False):
        vplanner_checkpoint = config.get("vplanner_checkpoint", None)
        if vplanner_checkpoint is None:
            raise ValueError("vplanner_checkpoint must be specified for vplanner_replay")
        env.run_vplanner_replay(
            checkpoint_path=vplanner_checkpoint,
            max_frames=config.get("vplanner_max_frames", 500),
            replan_interval=config.get("vplanner_replan_interval", 0),
            speed=config.get("vplanner_speed", 1.0),
            loop=config.get("vplanner_loop", True),
            save_images=config.get("vplanner_save_images", False),
            output_dir=config.get("vplanner_output_dir", None),
            dof_noise=config.get("vplanner_dof_noise", 0.0),
            dof_vel_noise=config.get("vplanner_dof_vel_noise", 0.0),
            quat_noise=config.get("vplanner_quat_noise", 0.0),
        )
        return

    ref_model = None
    value_model = None
    disc_model = None
    # import ipdb; ipdb.set_trace()

    if config.algo.config.get("use_new_actor_critic", False):
        module_dim_dict = getattr(config.algo.config, "module_dim", {})
        policy_backbone_kwargs = {}
        critic_backbone_kwargs = {}
        env.config["obs"]["obs_dims"]["actor_obs"] = env.env.observation_space["policy"].shape[-1]
        env.config["obs"]["obs_dims"]["critic_obs"] = env.env.observation_space["critic"].shape[-1]
        env.config["robot"]["algo_obs_dim_dict"]["actor_obs"] = env.env.observation_space[
            "policy"
        ].shape[-1]
        env.config["robot"]["algo_obs_dim_dict"]["critic_obs"] = env.env.observation_space[
            "critic"
        ].shape[-1]
        example_obs = env.reset(flatten_dict_obs=False)
        for key in env.env.observation_space:
            if key not in ["policy", "critic"]:
                group_obs_dims, group_obs_names, group_obs_total_dim = get_group_term_obs_shape(
                    example_obs, key
                )
                env.config["obs"]["group_obs_dims"][key] = group_obs_dims
                env.config["obs"]["group_obs_names"][key] = group_obs_names
                env.config["obs"]["obs_dims"][key] = group_obs_total_dim
                env.config["robot"]["algo_obs_dim_dict"][key] = group_obs_total_dim
        if config.manager_env.config.get("meta_action_dim", None) is not None:
            env.config["robot"]["actions_dim"] = config.manager_env.config.meta_action_dim
        else:
            env.config["robot"]["actions_dim"] = env.env.action_space.shape[-1]

        policy = custom_instantiate(
            config.algo.config.actor,
            env_config=env.config,
            algo_config=config.algo.config,
            module_dim_dict=module_dim_dict,
            backbone_kwargs=policy_backbone_kwargs,
            _resolve=False,
        ).to(device)

        if getattr(config.algo.config, "use_dagger", False):
            # Get teacher input key from config or default to "teacher"
            teacher_input_key = config.algo.config.get("teacher_input_key", "teacher")
            ref_model = custom_instantiate(
                config.algo.config.teacher_actor,
                env_config=env.config,
                algo_config=config.algo.config,
                module_dim_dict=module_dim_dict,
                _resolve=False,
                input_key=teacher_input_key,
            ).to(device)
        if not getattr(config.algo.config, "distill_only", False):
            value_model = custom_instantiate(
                config.algo.config.critic,
                env_config=env.config,
                algo_config=config.algo.config,
                module_dim_dict=module_dim_dict,
                backbone_kwargs=critic_backbone_kwargs,
                _resolve=False,
            ).to(device)
        if config.algo.config.get("use_amp", False):
            disc_model = custom_instantiate(
                config.algo.config.disc,
                env_config=env.config,
                algo_config=config.algo.config,
                module_dim_dict=module_dim_dict,
                _resolve=False,
            ).to(device)
    else:
        raise ValueError("No longer supported")

    materialize_lazy_params(policy, env)

    if config.algo.config.get("pretrained_model", None) is not None:
        pretrained_cfg = config.algo.config.pretrained_model
        sd_key = pretrained_cfg.get("state_dict_key", "state_dict")
        strict = pretrained_cfg.get("strict", True)
        state_dict = torch.load(pretrained_cfg.path, map_location=device, weights_only=False)[
            sd_key
        ]
        for (
            module_name,
            state_dict_key,
        ) in pretrained_cfg.module_mapping.items():
            module = eval(module_name)
            filtered_state_dict = get_filtered_state_dict(state_dict, state_dict_key)
            missing, unexpected = module.load_state_dict(filtered_state_dict, strict=strict)
            if missing:
                logger.info(f"Pretrained loading '{module_name}': missing keys: {missing}")
            if unexpected:
                logger.info(f"Pretrained loading '{module_name}': unexpected keys: {unexpected}")

    accelerator.wait_for_everyone()

    callbacks = []
    for callback in config.callbacks.values():
        callbacks.append(instantiate(callback))

    ################
    # Training
    ################
    trainer = custom_instantiate(
        config.trainer,
        args=training_args,
        config=config.algo.config,
        env=env,
        model=policy,
        disc_model=disc_model,
        value_model=value_model,
        ref_model=ref_model,
        use_ref_model=getattr(config.algo.config, "use_dagger", False),
        train_dataset=None,
        eval_dataset=None,
        callbacks=callbacks,
        checkpoint=config.checkpoint,
        resume=config.get("resume", False),
        local_seed=config.seed,
        log_dir=experiment_save_dir,
        accelerator=accelerator,
        _resolve=False,
    )

    # Training loop; preserve actual completion rather than relying on exit code.
    trainer.train()
    if int(trainer.state.global_step) != 43550:
        raise RuntimeError("PPO stopped before the absolute continuation target")
    import json
    from setup_runtime import digest
    staging = Path(os.environ['PHYSX_STAGING'])
    required = [staging / 'omni.physx.foundation/bin/libPhysXGpu_64.so',
                staging / 'omni.physx/bin/libomni.physx.plugin.so',
                staging / 'omni.physx.tensors/bin/libomni.physx.tensors.plugin.so',
                staging / 'omni.physics.tensors/bin/libomni.physics.tensors.plugin.so']
    loaded = {Path(line.split()[-1]) for line in Path('/proc/self/maps').read_text().splitlines()
              if len(line.split()) >= 6 and line.split()[-1].startswith('/')}
    if not all(path in loaded for path in required):
        raise RuntimeError("Training did not load the freshly assembled GPU/tensor libraries")
    gpu_libraries = [path for path in loaded if path.name == 'libPhysXGpu_64.so']
    if gpu_libraries != [required[0]]:
        raise RuntimeError("Multiple or wrong PhysX GPU libraries loaded")
    if str(env.env.device) not in ('cuda', 'cuda:0'):
        raise RuntimeError("Training environment is not on the selected CUDA device")
    globals()['_recipe_training_end'] = {'global_step': int(trainer.state.global_step),
        'device': str(env.env.device), 'native_sha256': {str(p): digest(p) for p in required},
        'normal_shutdown_complete': False}

    if simulator_type == "IsaacSim":
        return


def _close_training_env(env, app):
    """Release Kit subscriptions and PhysX views while their plugins are live."""
    import gc
    from omni.physx import get_physx_replicator_interface
    from pxr import UsdUtils

    try:
        env.command_manager.set_debug_vis(False)
        if env.scene.cfg.replicate_physics and env.scene.cfg.num_envs > 1:
            # Mirror GridCloner's stage key. Its callbacks hold Python objects.
            stage_id = UsdUtils.StageCache.Get().Insert(env.scene.stage)
            get_physx_replicator_interface().unregister_replicator(stage_id.ToLongInt())
        # The trainer can retain these references after scene deletion.
        for asset in env.scene.articulations.values():
            asset.data._physics_sim_view = None
            asset._physics_sim_view = None
    finally:
        env.close()
    env.sim.stop()
    app.update()
    gc.collect()


if __name__ == "__main__":

    try:
        main()
    except BaseException:
        # Kit teardown can terminate the process before Python reports the original exception.
        import traceback
        traceback.print_exc()
        sys.stderr.flush()
        raise
    finally:
        try:
            if globals().get("_recipe_env") is not None:
                _close_training_env(_recipe_env, _recipe_app)
        finally:
            if globals().get("_recipe_app") is not None:
                _recipe_app.close()
        if globals().get('_recipe_training_end') is not None:
            from setup_runtime import exclusive_json
            _recipe_training_end['normal_shutdown_complete'] = True
            exclusive_json(Path(os.environ['RECIPE_RUN_DIR']) / 'training-end.json', _recipe_training_end)
            print("[RECIPE] NORMAL_SHUTDOWN_COMPLETE", flush=True)
