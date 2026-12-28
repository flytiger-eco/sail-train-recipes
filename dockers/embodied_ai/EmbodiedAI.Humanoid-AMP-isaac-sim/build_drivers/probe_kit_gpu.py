#!/usr/bin/env python3
"""Isolated PhysX GPU gate without cameras or Lab assets; never count CPU fallback as success."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import re
import signal
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
BASE = Path(__file__).resolve().parent


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def loaded_libraries(out):
    paths = set()
    for line in Path('/proc/self/maps').read_text().splitlines():
        parts = line.split()
        if parts and parts[-1].startswith('/'):
            p = parts[-1]
            if any(s in p.lower() for s in ('physx', 'cuda', 'hggc', 'warp.so', 'libcarb', 'libusd', 'libpython', 'kit_host_libs')):
                paths.add(p)
    rows = []
    for name in sorted(paths):
        p = Path(name)
        rows.append({'path': name, 'bytes': p.stat().st_size,
                     'sha256': hashlib.file_digest(p.open('rb'), 'sha256').hexdigest()})
    save(out / 'loaded_libraries.json', rows)


def classify_vendor_diagnostics(out, errors):
    """Classify only the single diagnostic reproduced by an official host control without Torch or PhysX; preserve raw logs."""
    baseline = BASE / 'runs/hostdeps_20261121T033054796675Z'
    report = json.loads((baseline / 'result.json').read_text())
    valid = (report['returncode'] == 0 and report['child']['shutdown_code'] == 0
             and report['child']['torch_imported'] is False and report['child']['physx_enabled'] is False)
    pattern = r'^E0000\s+\S+\s+\d+ descriptor_database\.cc:633\] File already exists in database: grpc/health/v1/health\.proto$'
    candidates = [line for line in errors if re.fullmatch(pattern, line)]
    baseline_rows = json.loads((baseline / 'loaded_libraries.json').read_text())
    current_rows = json.loads((out / 'loaded_libraries.json').read_text())
    names = {'libprotobuf.so.26.0.0', 'libprotoc.so.26.0.0', 'libgrpc++.so.1.64.3',
             'libomni.datastore.ext.plugin.so', 'libcarb.datastore.plugin.so'}
    expected = {r['path']: r['sha256'] for r in baseline_rows if Path(r['path']).name in names}
    actual = {r['path']: r['sha256'] for r in current_rows if Path(r['path']).name in names}
    valid = valid and len(expected) == len(names) and actual == expected
    known = candidates if valid and len(candidates) == 1 else []
    return {'baseline': str(baseline), 'library_identity_matches': valid,
            'known_vendor_errors': known, 'unclassified_errors': [line for line in errors if line not in known],
            'scope': 'Official omni.protobuf.lib 1.0.1 declares tolerance for duplicate registration; this does not prove RPC service correctness'}


def start_isolated_kit(args, rep):
    """Use only the specified Kit kernel; require explicit caller EULA acceptance without writing a global acceptance marker."""
    if os.environ.get('OMNI_KIT_ACCEPT_EULA', '').lower() not in ('y', 'yes', '1'):
        raise RuntimeError('Missing user EULA acceptance for this isolated Kit run; do not answer interactive prompts on their behalf')
    root = args.kit_root.resolve()
    sys.path.insert(0, str(root))
    import kit_app
    assert Path(kit_app.__file__).resolve() == root / 'kit_app.py'
    os.environ['CARB_APP_PATH'] = str(root)
    argv = [str(args.out / 'probe.kit'), '--no-window', '--allow-root',
            '--/app/window/enabled=false', '--/app/settings/persistent=false',
            '--/app/fastShutdown=false', '--/app/uploadDumpsOnStartup=false',
            '--/crashreporter/enabled=false', '--/crashreporter/url=',
            '--/app/runLoops/main/rateLimitEnabled=false',
            f'--/app/userConfigPath={args.out}/user.config.json',
            f'--/log/file={args.out}/kit.log',
            '--/app/extensions/registryEnabled=' + str(args.mode in ('core', 'deps')).lower(),
            '--ext-folder', str(root / 'exts'), '--ext-folder', str(root / 'extscore'),
            '--ext-folder', str(BASE / 'kit_ext_cache')]
    if args.mode == 'amp':
        argv += ['--/app/useFabricSceneDelegate=false']
        rep['kit_use_fabric_scene_delegate'] = False
    if args.dependency_root:
        argv += ['--ext-folder', str(args.dependency_root)]
        # Registry storage may use hashed directory names; load dependencies only through official package-id link collections.
        for loop in (BASE / 'kit_registry_cache/v2').glob('omni.kit.loop-*'):
            if (loop / 'config/extension.toml').is_file():
                argv += ['--ext-path', str(loop)]
    else:
        argv += ['--ext-folder', str(BASE / 'kit_registry_cache/v2')]
    if args.extension_root:
        argv += ['--ext-folder', str(args.extension_root)]
    app = kit_app.KitApp()
    app.startup(argv)
    if not app.is_running():
        rep['startup_shutdown_code'] = app.shutdown()
        raise RuntimeError('Isolated Kit startup failed')
    import omni.ext
    cache = BASE / 'kit_ext_cache'
    cache.mkdir(exist_ok=True)
    app.extension_manager.add_path(str(cache), omni.ext.ExtensionPathType.COLLECTION_CACHE)
    rep.update(kit_root=str(root), kit_app_file=kit_app.__file__,
               eula_authorization='User explicitly accepted for this session', existing_venv_modified=False)
    return app


def audit_joint_schemas(env, rep, out):
    """Record the composed USD before physics modeling; do not infer drives from filenames or historical backends."""
    from pxr import UsdPhysics

    stage = env.sim.stage
    audit = {'native_views_created': len(rep.get('amp_native_views', [])),
             'root_layer': stage.GetRootLayer().identifier, 'joints': []}
    rep['usd_drive_audit'] = audit
    assert audit['native_views_created'] == 0, 'USD auditing must precede native view creation'
    for prim in stage.Traverse():
        if not prim.IsA(UsdPhysics.Joint):
            continue
        attrs = {}
        for attr in prim.GetAttributes():
            if attr.GetName().startswith('drive:') or attr.GetName() == 'physics:axis':
                value = attr.Get()
                attrs[attr.GetName()] = {'value': value, 'authored': attr.HasAuthoredValueOpinion(),
                    'sources': [{'layer': spec.layer.identifier, 'path': str(spec.path)}
                                for spec in attr.GetPropertyStack()]}
        audit['joints'].append({'path': str(prim.GetPath()), 'type': prim.GetTypeName(),
                                'schemas': list(prim.GetAppliedSchemas()), 'attributes': attrs})
    save(out / 'child.json', rep)


def normalize_legacy_drives(env, rep, out):
    """Normalize only the four audited revolute instance names; copy parameters unchanged into an isolated session override layer."""
    from pxr import Sdf, Usd, UsdPhysics

    stage = env.sim.stage
    assert not rep.get('amp_native_views'), 'Do not patch USD after native physics modeling'
    names = {'right_elbow', 'left_elbow', 'right_knee', 'left_knee'}
    fields = ('stiffness', 'damping', 'maxForce', 'type', 'targetPosition', 'targetVelocity')
    sources = []
    for row in rep['usd_drive_audit']['joints']:
        path = row['path']
        if path.rsplit('/', 1)[-1] not in names:
            continue
        prim = stage.GetPrimAtPath(path)
        assert prim.IsA(UsdPhysics.RevoluteJoint)
        assert prim.GetAttribute('physics:axis').Get() == 'X'
        assert prim.HasAPI(UsdPhysics.DriveAPI, 'X')
        assert not prim.HasAPI(UsdPhysics.DriveAPI, 'angular'), 'A standard drive already exists; refusing to overwrite it'
        values = {key: prim.GetAttribute('drive:X:physics:' + key).Get() for key in fields}
        assert values['stiffness'] > 0 and values['damping'] >= 0 and values['maxForce'] > 0
        sources.append({'path': path, 'source_instance': 'X', 'values': values})
    assert len(sources) == env.num_envs * 4, 'Unexpected coverage count for the four joints'
    path = out / 'humanoid_drive_compat.usda'
    layer = Sdf.Layer.CreateNew(str(path))
    stage.GetSessionLayer().subLayerPaths.insert(0, layer.identifier)
    with Usd.EditContext(stage, layer):
        for row in sources:
            prim = stage.GetPrimAtPath(row['path'])
            UsdPhysics.DriveAPI.Apply(prim, 'angular')
            for key, value in row['values'].items():
                attr = prim.GetAttribute('drive:angular:physics:' + key)
                assert attr.Set(value) and attr.Get() == value
            row['schemas_after'] = list(prim.GetAppliedSchemas())
    layer.Save()
    rep['drive_compat'] = {'kind': 'legacy_X_to_angular', 'native_views_created': 0,
                           'source_asset_modified': False, 'gain_values_changed': False,
                           'layer': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                           'joints': sources}
    save(out / 'child.json', rep)


def verify_joint_drives(env, rep, out):
    """Verify every joint through the original action path: two equal-state environments, six steps per positive/negative excitation."""
    import torch
    import warp as wp

    robot = env.robot
    names = list(robot.joint_names)
    backend_names = list(robot.backend_joint_names)
    assert len(set(names)) == len(set(backend_names)) == 28
    assert set(names) == set(backend_names), 'Public and native joint sets differ'
    mapping = [backend_names.index(name) for name in names]
    view = robot.root_view

    def tensor(value):
        return wp.to_torch(value).detach().clone()

    stiffness = tensor(view.get_dof_stiffnesses())[0]
    damping = tensor(view.get_dof_dampings())[0]
    force_limit = tensor(view.get_dof_max_forces())[0]
    q0 = env.action_offset.reshape(1, 28).repeat(2, 1).clone()
    scale = env.action_scale.reshape(28)
    assert torch.isfinite(q0).all() and torch.isfinite(scale).all() and (scale > 0.1).all()
    root = robot.data.default_root_pose.torch[0:1].repeat(2, 1).clone()
    root[:, :3] = env.scene.env_origins
    root[:, 2] += 5.0
    zero_velocity = torch.zeros((2, 6), device=env.device)
    zero_joint_velocity = torch.zeros_like(q0)
    delta = 0.05
    steps = 6
    audit = {'scope': 'Joint-drive gate without ground contact; this does not prove walking or contact stability',
             'backend_joint_names': backend_names, 'public_to_backend': mapping,
             'target_delta_rad': delta, 'steps_per_trial': steps, 'initial_root_height': 5.0,
             'response_threshold_rad': 0.001, 'target_tolerance_rad': 2e-5,
             'original_action_path': True, 'gain_overrides': False, 'trials': []}
    rep['joint_drive_audit'] = audit
    audit['native_parameters'] = [
        {'joint': name, 'public_index': j, 'native_index': mapping[j],
         'stiffness': stiffness[mapping[j]].item(), 'damping': damping[mapping[j]].item(),
         'force_limit': force_limit[mapping[j]].item()}
        for j, name in enumerate(names)]
    if 'drive_compat' in rep:
        import math
        audit['compat_native_parameters_verified'] = []
        for row in rep['drive_compat']['joints']:
            if '/env_0/' not in row['path']:
                continue
            name = row['path'].rsplit('/', 1)[-1]
            k = backend_names.index(name)
            values = row['values']
            assert math.isclose(stiffness[k].item(), values['stiffness'] * 180 / math.pi, rel_tol=2e-6)
            assert math.isclose(damping[k].item(), values['damping'] * 180 / math.pi, rel_tol=2e-6)
            assert math.isclose(force_limit[k].item(), values['maxForce'], rel_tol=2e-6)
            audit['compat_native_parameters_verified'].append(name)
    save(out / 'child.json', rep)
    for j, name in enumerate(names):
        k = mapping[j]
        gain_valid = bool(stiffness[k] > 0 and damping[k] >= 0 and force_limit[k] > 0)
        for sign in (1, -1):
            env.reset()
            robot.write_root_link_pose_to_sim_index(root_pose=root)
            robot.write_root_link_velocity_to_sim_index(root_velocity=zero_velocity)
            robot.write_joint_state_to_sim_index(position=q0, velocity=zero_joint_velocity)
            env.sim.forward()
            initial = tensor(view.get_dof_positions())[:, mapping]
            assert torch.max(torch.abs(initial - q0)).item() < 2e-5, 'Initial joint states differ'
            action = torch.zeros_like(q0)
            action[1, j] = sign * delta / scale[j]
            expected = q0.clone()
            expected[1, j] += sign * delta
            trial = {'joint': name, 'public_index': j, 'native_index': k, 'sign': sign,
                     'stiffness': stiffness[k].item(), 'damping': damping[k].item(),
                     'force_limit': force_limit[k].item(), 'position_differences_rad': [],
                     'target_max_error_rad': 0.0, 'gain_valid': gain_valid, 'passed': False}
            audit['trials'].append(trial)
            for _ in range(steps):
                obs, reward, terminated, truncated, info = env.step(action)
                targets = tensor(view.get_dof_position_targets())[:, mapping]
                q = tensor(view.get_dof_positions())[:, mapping]
                qd = tensor(view.get_dof_velocities())[:, mapping]
                assert all(torch.isfinite(t).all() for t in (q, qd, targets, obs['policy'], info['amp_obs']))
                assert not (terminated | truncated).any(), 'Reset occurred during the trial; refusing to mix in reset displacement'
                error = torch.max(torch.abs(targets - expected)).item()
                trial['target_max_error_rad'] = max(trial['target_max_error_rad'], error)
                assert error < 2e-5, f'{name}: Original action did not map to the expected native target'
                assert torch.max(torch.abs(robot.data.joint_pos.torch - q)).item() < 2e-5
                trial['position_differences_rad'].append((q[1, j] - q[0, j]).item())
                rep['completed_steps'] += 1
            response = trial['position_differences_rad'][-1] * sign
            trial['signed_response_rad'] = response
            trial['response_passed'] = response > audit['response_threshold_rad']
            trial['passed'] = gain_valid and trial['response_passed']
            save(out / 'child.json', rep)
    torch.cuda.synchronize()
    audit['passed_trials'] = sum(t['passed'] for t in audit['trials'])
    rep['all_joint_drives_verified'] = len(audit['trials']) == 56 and audit['passed_trials'] == 56
    save(out / 'child.json', rep)
    assert rep['all_joint_drives_verified'], 'Some joints failed the positive/negative excitation causality gate'


def verify_amp_training(env, rep, out):
    """Reuse original skrl Runner/AMP updates; reduce only cache sizes and run length, without claiming convergence."""
    import math
    import logging
    import warnings
    import carb
    import torch
    import skrl
    import yaml
    from isaaclab_rl.skrl import SkrlVecEnvWrapper, check_skrl_version, import_skrl_runner

    assert rep['all_joint_drives_verified'], 'Training is allowed only after all joints pass'
    check_skrl_version()
    cfg_path = ROOT.parent / 'dst/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/contrib/humanoid_amp/agents/skrl_walk_amp_cfg.yaml'
    cfg = yaml.safe_load(cfg_path.read_text())
    assert cfg['agent']['class'] == 'AMP'
    cfg['motion_dataset']['memory_size'] = 1024
    cfg['reply_buffer']['memory_size'] = 2048
    cfg['trainer'].update(timesteps=32, headless=True, disable_progressbar=True,
                          close_environment_at_exit=False)
    cfg['agent']['experiment'].update(directory=str(out / 'training'), experiment_name='update_gate',
                                      write_interval=0, checkpoint_interval=0, wandb=False)
    save(out / 'training_config.json', cfg)
    audit = {'scope': 'Two-environment, 32-sampling-step update gate; this does not prove convergence, precision, or throughput',
             'skrl_version': skrl.__version__, 'skrl_file': skrl.__file__,
             'source_config': str(cfg_path), 'source_config_sha256': hashlib.sha256(cfg_path.read_bytes()).hexdigest(),
             'training_steps': 0, 'optimizer_steps': 0, 'reference_batches': [],
             'losses': {}, 'gradient_steps': [], 'updates': [], 'terminated_count': 0, 'truncated_count': 0}
    rep['training_audit'] = audit
    save(out / 'child.json', rep)
    original_step = env.step
    original_collect = env.collect_reference_motions
    runner = agent = wrapped = None
    handles = []
    # Kit labels all stderr text as Error; bridge original Python severity levels and retain every message.
    old_handlers, old_propagate = skrl.logger.handlers[:], skrl.logger.propagate
    old_showwarning = warnings.showwarning
    audit['python_diagnostics'] = []

    class KitLogHandler(logging.Handler):
        def emit(self, record):
            message = self.format(record)
            audit['python_diagnostics'].append({'level': record.levelname, 'message': message})
            emit = carb.log_error if record.levelno >= logging.ERROR else (
                carb.log_warn if record.levelno >= logging.WARNING else carb.log_info)
            emit(message)

    def show_warning(message, category, filename, lineno, file=None, line=None):
        text = warnings.formatwarning(message, category, filename, lineno, line).strip()
        audit['python_diagnostics'].append({'level': 'WARNING', 'message': text})
        carb.log_warn(text)

    skrl.logger.handlers = [KitLogHandler()]
    skrl.logger.propagate = False
    warnings.showwarning = show_warning

    def checked_collect(*args, **kwargs):
        samples = original_collect(*args, **kwargs)
        assert samples.is_cuda and samples.shape[1] == 162 and torch.isfinite(samples).all()
        audit['reference_batches'].append(list(samples.shape))
        return samples

    def checked_step(action):
        assert action.is_cuda and torch.isfinite(action).all()
        obs, reward, terminated, truncated, info = original_step(action)
        values = (obs['policy'], reward, info['amp_obs'], env.robot.data.joint_pos.torch,
                  env.robot.data.joint_vel.torch)
        assert all(torch.isfinite(t).all() for t in values), 'Non-finite training samples'
        audit['training_steps'] += 1
        audit['terminated_count'] += int(terminated.sum().item())
        audit['truncated_count'] += int(truncated.sum().item())
        rep['completed_steps'] += 1
        return obs, reward, terminated, truncated, info

    def snapshot(models):
        return {role: torch.cat([p.detach().reshape(-1).cpu() for p in model.parameters() if p.requires_grad])
                for role, model in models.items()}

    def digest(value):
        return hashlib.sha256(value.numpy().tobytes()).hexdigest()

    env.step = checked_step
    env.collect_reference_motions = checked_collect
    try:
        wrapped = SkrlVecEnvWrapper(env)
        assert wrapped.observation_space.shape == (81,) and wrapped.amp_observation_space.shape == (162,)
        runner = import_skrl_runner('torch')(wrapped, cfg)
        agent = runner.agent
        assert type(agent).__name__ == 'AMP' and set(agent.models) == {'policy', 'value', 'discriminator'}
        assert all(p.is_cuda for model in agent.models.values() for p in model.parameters())
        assert agent.cfg.mixed_precision is False, 'Use original FP32 updates for the first run'
        before = snapshot(agent.models)
        audit['models_before'] = {role: {'trainable_elements': x.numel(), 'sha256': digest(x)}
                                  for role, x in before.items()}
        assert all(torch.isfinite(x).all() for x in before.values())
        original_track = agent.track_data
        original_update = agent.update

        def checked_track(tag, value):
            if tag.startswith('Loss / '):
                assert math.isfinite(float(value)), tag
                audit['losses'].setdefault(tag, []).append(float(value))
            original_track(tag, value)

        def pre_optimizer(optimizer, args, kwargs):
            row = {}
            for role, model in agent.models.items():
                params = [p for p in model.parameters() if p.requires_grad]
                assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params), role
                grad = torch.cat([p.grad.detach().reshape(-1) for p in params])
                # FP64 reduction avoids underflow when squaring tiny FP32 gradients; assess zero gradients over the whole update window.
                norm = torch.linalg.vector_norm(grad.double()).item()
                assert math.isfinite(norm), role
                row[role] = {'l2_norm': norm, 'max_abs': grad.abs().max().item(),
                             'nonzero_elements': int(torch.count_nonzero(grad).item())}
            audit['gradient_steps'].append(row)

        def post_optimizer(optimizer, args, kwargs):
            audit['optimizer_steps'] += 1

        def checked_update(**kwargs):
            old = snapshot(agent.models)
            step_start = len(audit['gradient_steps'])
            original_update(**kwargs)
            new = snapshot(agent.models)
            row = {'timestep': kwargs['timestep'], 'models': {}, 'nonzero_gradient_steps': {}}
            for role in old:
                active = sum(s[role]['nonzero_elements'] > 0 for s in audit['gradient_steps'][step_start:])
                row['nonzero_gradient_steps'][role] = active
                assert active > 0, f'{role}: No gradients throughout the update window'
                delta = new[role] - old[role]
                assert torch.isfinite(new[role]).all() and torch.count_nonzero(delta) > 0, role
                row['models'][role] = {'changed_elements': int(torch.count_nonzero(delta)),
                                        'delta_l2': delta.norm().item(), 'delta_max_abs': delta.abs().max().item()}
            audit['updates'].append(row)
            save(out / 'child.json', rep)

        agent.track_data = checked_track
        agent.update = checked_update
        handles = [agent.optimizer.register_step_pre_hook(pre_optimizer),
                   agent.optimizer.register_step_post_hook(post_optimizer)]
        wrapped.reset()
        audit['training_initial_root_height'] = env.robot.data.root_pos_w.torch[:, 2].cpu().tolist()
        assert max(audit['training_initial_root_height']) < 2.0, 'Training must not reuse the airborne joint-trial state'
        runner.run()
        torch.cuda.synchronize()
        after = snapshot(agent.models)
        audit['models_after'] = {role: {'sha256': digest(x),
            'delta_l2': (x - before[role]).norm().item(),
            'changed_elements': int(torch.count_nonzero(x - before[role]))} for role, x in after.items()}
        audit['optimizer_state_steps'] = sorted({int(state['step'].item()) for state in agent.optimizer.state.values()})
        audit['motion_dataset_samples'] = len(agent.motion_dataset)
        audit['replay_samples'] = len(agent.reply_buffer)
        assert audit['training_steps'] == 32 and len(audit['updates']) == 2
        assert audit['optimizer_steps'] == len(audit['gradient_steps']) == 24
        assert audit['optimizer_state_steps'] == [24]
        assert audit['replay_samples'] == 64 and audit['motion_dataset_samples'] == 1024
        for tag in ('Loss / Policy loss', 'Loss / Value loss', 'Loss / Discriminator loss'):
            assert len(audit['losses'][tag]) == 2
        model_dir = Path('/cpfs/models/humanoid_amp_gate') / out.name
        model_dir.mkdir(parents=True, exist_ok=False)
        checkpoint = model_dir / 'amp_update_gate.pt'
        agent.save(str(checkpoint))
        audit['checkpoint'] = {'path': str(checkpoint), 'bytes': checkpoint.stat().st_size,
                                'sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest()}
        restored = torch.load(checkpoint, map_location='cpu', weights_only=True)
        for role, model in agent.models.items():
            assert all(torch.equal(value.detach().cpu(), restored[role][key])
                       for key, value in model.state_dict().items()), role
        audit['checkpoint']['model_roundtrip_exact'] = True
        rep['training_update_verified'] = True
        save(out / 'child.json', rep)
    finally:
        for handle in handles:
            handle.remove()
        if agent is not None and 'original_track' in locals():
            agent.track_data = original_track
            agent.update = original_update
        env.step = original_step
        env.collect_reference_motions = original_collect
        skrl.logger.handlers, skrl.logger.propagate = old_handlers, old_propagate
        warnings.showwarning = old_showwarning
        runner = agent = wrapped = None


def verify_precision(env, rep, out, args):
    """Precision gate: layer 0 checks same-device bitwise repeatability; layer 1 measures CPU/GPU deviations.
    Reset sampling uses the global numpy RNG (motion_loader.sample_times); fixing its seed
    gives CPU and GPU resets identical initial states without an explicit state writeback."""
    import numpy as np
    import torch
    device = torch.device(args.sim_device)
    steps = args.precision_steps
    # Device-independent actions: generate float32 values on CPU and transfer them before each step.
    idx = torch.arange(steps * 2 * 28, dtype=torch.float32).reshape(steps, 2, 28)
    actions = 0.2 * torch.sin(idx * 0.37)

    def capture_state():
        return {'root_pos': env.robot.data.root_pos_w.torch.detach().cpu().clone(),
                'root_quat': env.robot.data.root_quat_w.torch.detach().cpu().clone(),
                'joint_pos': env.robot.data.joint_pos.torch.detach().cpu().clone(),
                'joint_vel': env.robot.data.joint_vel.torch.detach().cpu().clone()}

    def run_trajectory():
        np.random.seed(4242)  # Fix the numpy reset RNG so both resets start from identical states.
        env.reset()
        init = capture_state()
        records = []
        for t in range(steps):
            obs, reward, terminated, truncated, info = env.step(actions[t].to(device))
            assert all(torch.isfinite(x).all() for x in (obs['policy'], info['amp_obs'], reward))
            records.append({'obs': obs['policy'].detach().cpu().clone(),
                            'amp_obs': info['amp_obs'].detach().cpu().clone(),
                            'reward': reward.detach().cpu().clone(),
                            'joint_pos': env.robot.data.joint_pos.torch.detach().cpu().clone(),
                            'root_pos': env.robot.data.root_pos_w.torch.detach().cpu().clone()})
            rep['completed_steps'] += 1
        return init, records

    phase_keys = ('obs', 'amp_obs', 'reward', 'joint_pos', 'root_pos')
    init_a, run_a = run_trajectory()
    init_b, run_b = run_trajectory()
    layer0 = {'init_equal': all(torch.equal(init_a[k], init_b[k]) for k in init_a), 'keys': {}}
    for key in phase_keys:
        layer0['keys'][key] = all(torch.equal(run_a[t][key], run_b[t][key]) for t in range(steps))
    layer0['bit_equal'] = layer0['init_equal'] and all(layer0['keys'].values())
    rep['precision_layer0'] = layer0
    save(out / 'child.json', rep)
    assert layer0['init_equal'], 'Same-device reset states differ: the numpy seed did not fix the reset RNG'
    assert layer0['bit_equal'], f'Same-device runs are not bitwise equal: {layer0["keys"]}'

    bundle = {'device': args.sim_device, 'seed': 42, 'np_seed': 4242, 'steps': steps,
              'actions': actions, 'init': init_a, 'records': run_a}
    bundle_path = out / 'precision_bundle.pt'
    torch.save(bundle, bundle_path)
    rep['precision_bundle'] = {'path': str(bundle_path),
                               'sha256': hashlib.sha256(bundle_path.read_bytes()).hexdigest()}

    if args.precision_ref is not None:
        ref = torch.load(args.precision_ref, map_location='cpu', weights_only=True)
        assert ref['steps'] == steps and torch.equal(ref['actions'], actions), 'Reference bundle does not match the current action sequence'
        layer1 = {'ref': str(args.precision_ref), 'ref_device': ref['device'],
                  'this_device': args.sim_device,
                  'init_equal': all(torch.equal(init_a[k], ref['init'][k]) for k in init_a),
                  'per_key': {}}
        assert layer1['init_equal'], 'Cross-device reset states differ: explicitly write back initial states before comparison'
        for key in phase_keys:
            diffs = torch.stack([(run_a[t][key] - ref['records'][t][key]).abs().reshape(-1)
                                 for t in range(steps)])
            layer1['per_key'][key] = {
                'max_abs_step0': float(diffs[0].max()),
                'max_abs': float(diffs.max()),
                'mean_abs': float(diffs.mean()),
                'max_abs_step': int(diffs.max(dim=1).values.argmax())}
        rep['precision_layer1'] = layer1
        save(out / 'child.json', rep)
    rep['precision_verified'] = True
    save(out / 'child.json', rep)


def child(args):
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    rep = {'functional_pass': False, 'completed_steps': 0, 'mode': args.mode,
           'cpu_fallback_accepted': False, 'camera_enabled': False, 'amp_check': args.amp_check}
    app = None
    view = None
    sim = None
    body = None
    stage = None
    env = None
    native = None
    native_view_refs = []

    def phase(name):
        rep['phase'] = name
        save(args.out / 'child.json', rep)
        print('PHASE', name, flush=True)

    try:
        phase('bootstrap')
        if args.kit_root:
            if args.mode == 'amp':
                lab = ROOT.parent / 'dst/IsaacLab'
                paths = [ROOT / 'warp117_src', ROOT / 'lab_overlay_v1']
                if args.amp_check == 'train':
                    paths.append(BASE / 'skrl_overlay_v1')
                paths += sorted((lab / 'source').glob('isaaclab*'))
                sys.path[:0] = [str(p) for p in paths if p.is_dir()]
                # Append existing Python dependencies only; preserve PPU Warp and Kit precedence.
                sys.path.append(str(ROOT.parent / 'venv_warp117_ppu/lib/python3.12/site-packages'))
                import isaaclab
                import warp as wp
                wp.config.kernel_cache_dir = str(args.out / 'warp_cache')
                wp.config.enable_backward = False
                rep['amp_runtime'] = {'lab': isaaclab.__file__, 'warp': wp.__file__,
                                      'warp_version': wp.__version__}
                assert Path(wp.__file__).is_relative_to(ROOT / 'warp117_src')
            app = start_isolated_kit(args, rep)
        else:
            from bench_lab_velocity import setup_runtime, start_kit
            setup_runtime(args, rep)
            app = start_kit(args, rep)
        import omni.kit.app
        import carb
        if args.mode == 'amp':
            from isaaclab.app.settings_manager import get_settings_manager
            # Match the official KitLauncher: write Lab settings into Kit, not a standalone dictionary.
            get_settings_manager().set_backend(carb.settings.get_settings())
            rep['lab_settings_backend'] = 'carb.settings'
        manager = omni.kit.app.get_app().get_extension_manager()
        if args.mode in ('core', 'deps'):
            for _ in range(5):
                app.update()
                rep['completed_steps'] += 1
            rep['host_only'] = True
            if args.mode == 'deps':
                phase('sync_registry')
                assert manager.set_extension_enabled_immediate('omni.kit.registry.nucleus', True)
                rep['registry_providers'] = repr(manager.get_registry_providers())
                rep['registry_sync'] = manager.sync_registry()
                assert rep['registry_sync'], 'Registry synchronization failed'
                phase('solve_extensions')
                success, extensions, error = manager.solve_extensions(
                    ['omni.usd', 'omni.physx.gpu', 'omni.physx.tensors'])
                rep.update(solve_success=success, resolved_extensions=extensions, solve_error=error)
                save(args.out / 'child.json', rep)
                assert success, error
                rep['pulls'] = []
                for extension in extensions:
                    ext_id = extension['id']
                    package_id = extension['package_id']
                    path = extension['path']
                    local = bool(path) and Path(path).is_dir()
                    expected = args.extension_root.resolve() / extension['name']
                    if expected.is_dir():
                        assert local and Path(path).resolve() == expected, 'Dependency resolution selected artifacts from another PhysX build'
                    phase('pull_' + ext_id)
                    ok = local or manager.pull_extension(ext_id)
                    installed_path = path if local else manager.get_extension_path(ext_id)
                    rep['pulls'].append({'id': ext_id, 'package_id': package_id,
                                         'path': installed_path, 'already_local': local, 'success': ok})
                    save(args.out / 'child.json', rep)
                    assert ok and installed_path and Path(installed_path).is_dir(), package_id
            rep['functional_pass'] = True
            phase('complete')
            return 0
        if args.mode == 'hostdeps':
            phase('enable_official_datastore')
            assert manager.set_extension_enabled_immediate('omni.datastore', True)
            for _ in range(5):
                app.update()
                rep['completed_steps'] += 1
            rep['torch_imported'] = 'torch' in sys.modules
            rep['physx_enabled'] = manager.is_extension_enabled('omni.physx')
            rep['host_only'] = True
            rep['functional_pass'] = not rep['torch_imported'] and not rep['physx_enabled']
            phase('complete')
            return 0
        import torch
        rep['torch_device_sum'] = torch.arange(64, device='cuda:0').sum().item()
        assert rep['torch_device_sum'] == 2016
        rep['extensions'] = {}
        names = ('omni.usd', 'omni.physx.gpu', 'omni.physx', 'omni.physx.tensors') if args.kit_root else ('omni.physx', 'omni.physx.tensors')
        for name in names:
            phase('enable_' + name)
            manager.set_extension_enabled_immediate(name, True)
            rep['extensions'][name] = {
                'enabled': manager.is_extension_enabled(name),
                'id': manager.get_enabled_extension_id(name),
                'path': manager.get_extension_path(manager.get_enabled_extension_id(name)),
            }
            if args.kit_root and name.startswith('omni.physx'):
                expected = args.extension_root.resolve() / name
                assert Path(rep['extensions'][name]['path']).resolve() == expected, 'Loaded a PhysX extension outside this build'
            assert rep['extensions'][name]['enabled'], name
        loaded_libraries(args.out)
        if args.mode == 'amp':
            from isaaclab_tasks.contrib.humanoid_amp.humanoid_amp_env_cfg import HumanoidAmpWalkEnvCfg
            from isaaclab_tasks.contrib.humanoid_amp.humanoid_amp_env import HumanoidAmpEnv
            from isaaclab_physx.assets.articulation import Articulation
            import newton
            rep['amp_runtime']['newton_import_dependency'] = newton.__file__
            rep['amp_runtime']['articulation_class'] = Articulation.__module__
            import omni.physics.tensors
            original_create_view = omni.physics.tensors.create_simulation_view

            if not args.sim_device.startswith('cuda'):
                # Isolated Kit lacks implicit Kit-bridge attachment; the Lab CPU force_load_physics_from_usd
                # path reports "No USD stage attached" when the global OmniPhysX stage id is empty.
                # Explicitly attach_stage first, as on GPU, and proxy force_load as a no-op
                # to avoid releasing/rebuilding physics objects after attachment.
                import omni.physx
                original_get_interface = omni.physx.get_physx_interface

                class ExplicitAttachPhysxProxy:
                    def __init__(self, inner):
                        self._inner = inner

                    def force_load_physics_from_usd(self):
                        pass  # Explicit attach_stage has already loaded the physics objects.

                    def __getattr__(self, name):
                        return getattr(self._inner, name)

                omni.physx.get_physx_interface = lambda: ExplicitAttachPhysxProxy(original_get_interface())
                from isaaclab_physx.physics.physx_manager import PhysxManager
                original_warmup = PhysxManager._warmup_and_create_views.__func__

                def warmup_with_explicit_attach(cls):
                    from isaaclab.sim.utils.stage import get_current_stage_id
                    physx_sim = omni.physx.get_physx_simulation_interface()
                    stage_id = get_current_stage_id()
                    # Keep warmup idempotent: a second attachment would report "already attached".
                    if physx_sim.get_attached_stage() != stage_id:
                        physx_sim.attach_stage(stage_id)
                    return original_warmup(cls)

                PhysxManager._warmup_and_create_views = classmethod(warmup_with_explicit_attach)
                rep['cpu_explicit_stage_attach'] = True

            def checked_create_view(*view_args, **view_kwargs):
                native_view = original_create_view(*view_args, **view_kwargs)
                import weakref
                native_view_refs.append(weakref.ref(native_view))
                rep.setdefault('amp_native_views', []).append({
                    'device_ordinal': native_view.device_ordinal, 'device': str(native_view.device),
                    'suppress_readback': carb.settings.get_settings().get('/physics/suppressReadback')})
                save(args.out / 'child.json', rep)
                if args.sim_device.startswith('cuda'):
                    assert native_view.device_ordinal == 0, 'AMP initialization found a non-GPU tensor view'
                else:
                    assert str(native_view.device) == 'cpu', 'CPU mode requires a CPU tensor view'
                return native_view

            omni.physics.tensors.create_simulation_view = checked_create_view

            def record_articulation_info(robot):
                # The original table requires full Isaac Sim version files; isolated Kit records actual data without fabricating versions.
                fields = ('joint_stiffness', 'joint_damping', 'joint_armature', 'joint_pos_limits',
                          'joint_vel_limits', 'joint_effort_limits', 'joint_friction_coeff',
                          'joint_dynamic_friction_coeff', 'joint_viscous_friction_coeff')
                rep['articulation_info'] = {'joint_names': list(robot.joint_names),
                    'num_joints': robot.num_joints,
                    'newton_actuators': robot._has_newton_actuators,
                    'data': {key: getattr(robot.data, key).torch.cpu().tolist() for key in fields}}
                rep['diagnostic_table_adapter'] = 'Replace the Isaac Sim version-dependent table with native joint-parameter JSON'
                save(args.out / 'child.json', rep)

            Articulation._log_articulation_info = record_articulation_info
            original_invalidate = Articulation._invalidate_initialize_callback

            def release_articulation_views(robot, event):
                original_invalidate(robot, event)
                # The original invalidation callback clears only root_view; release GPU SimulationView before unloading Kit.
                robot._physics_sim_view = None
                if getattr(robot, '_data', None) is not None:
                    robot._data._physics_sim_view = None
                rep['articulation_view_release_count'] = rep.get('articulation_view_release_count', 0) + 1

            Articulation._invalidate_initialize_callback = release_articulation_views
            original_setup_scene = HumanoidAmpEnv._setup_scene

            def checked_setup_scene(instance):
                original_setup_scene(instance)
                audit_joint_schemas(instance, rep, args.out)
                if args.drive_compat == 'angular':
                    normalize_legacy_drives(instance, rep, args.out)

            HumanoidAmpEnv._setup_scene = checked_setup_scene
            cfg = HumanoidAmpWalkEnvCfg()
            assert type(cfg.sim.physics).__name__ == 'PhysxCfg'
            cfg.scene.num_envs = 2
            cfg.seed = 42
            cfg.sim.device = args.sim_device
            cfg.sim.visualizer_cfgs = []
            cfg.sim.use_fabric = False
            rep['amp_overrides'] = {'num_envs': 2, 'seed': 42, 'device': args.sim_device,
                                    'visualizer_cfgs': [], 'use_fabric': False}
            rep['physics_type'] = type(cfg.sim.physics).__name__
            rep['motion_file'] = cfg.motion_file
            rep['motion_exists'] = Path(cfg.motion_file).is_file()
            phase('construct_amp')
            # This mode checks small-scale reset/step; account for joint-drive causality and training updates separately.
            try:
                env = HumanoidAmpEnv(cfg=cfg)
                env.render_enabled = False
                obs, info = env.reset()
                rep['amp_env_constructed'] = True
                native = env.sim.physics_manager.get_physics_sim_view()
                rep['tensor_device_ordinal'] = native.device_ordinal
                rep['tensor_device'] = str(native.device)
                if args.sim_device.startswith('cuda'):
                    assert native.device_ordinal == 0, 'AMP physics view is not on GPU'
                else:
                    assert str(native.device) == 'cpu', 'AMP physics view is not on CPU'
                rep['joint_names'] = list(env.robot.data.joint_names)
                rep['joint_count'] = env.robot.num_joints
                assert rep['joint_count'] == 28
                phase('step_amp_physics')
                sim_device = torch.device(args.sim_device)
                for i in range(20):
                    action = 0.1 * torch.sin(torch.arange(56, device=sim_device).reshape(2, 28) + i)
                    obs, reward, terminated, truncated, info = env.step(action)
                    assert obs['policy'].shape == (2, 81) and info['amp_obs'].shape == (2, 162)
                    assert all(torch.isfinite(t).all().item() for t in (obs['policy'], info['amp_obs']))
                    rep['completed_steps'] = i + 1
                if sim_device.type == 'cuda':
                    torch.cuda.synchronize()
                rep['policy_obs_shape'] = list(obs['policy'].shape)
                rep['amp_obs_shape'] = list(info['amp_obs'].shape)
                rep['all_joint_drives_verified'] = False
                rep['training_update_verified'] = False
                rep['precision_verified'] = False
                if args.amp_check in ('joints', 'train'):
                    phase('verify_28_joint_drives')
                    verify_joint_drives(env, rep, args.out)
                if args.amp_check == 'train':
                    phase('verify_amp_training')
                    verify_amp_training(env, rep, args.out)
                if args.amp_check == 'precision':
                    phase('verify_precision')
                    verify_precision(env, rep, args.out, args)
                rep['functional_pass'] = True
                phase('complete')
                native = None
            finally:
                native = None
                if env is not None:
                    env.close()
                    env = None
            return 0

        from pxr import UsdGeom, UsdPhysics, PhysxSchema, Gf, UsdUtils
        import omni.usd
        import omni.physx
        import omni.physics.tensors
        phase('create_gpu_scene')
        settings = carb.settings.get_settings()
        settings.set_int('/physics/cudaDevice', 0)
        settings.set_bool('/physics/suppressReadback', True)
        rep['suppress_readback'] = settings.get('/physics/suppressReadback')
        omni.usd.get_context().new_stage()
        stage = omni.usd.get_context().get_stage()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        scene = UsdPhysics.Scene.Define(stage, '/World/PhysicsScene')
        scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
        scene.CreateGravityMagnitudeAttr(9.81)
        api = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
        api.CreateEnableGPUDynamicsAttr(True)
        api.CreateBroadphaseTypeAttr('GPU')
        api.CreateSolverTypeAttr('TGS')
        cube = UsdGeom.Cube.Define(stage, '/World/Cube')
        cube.CreateSizeAttr(0.2)
        cube.AddTranslateOp().Set(Gf.Vec3d(0, 0, 2))
        UsdPhysics.RigidBodyAPI.Apply(cube.GetPrim())
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        UsdPhysics.MassAPI.Apply(cube.GetPrim()).CreateMassAttr(1.0)
        stage.GetRootLayer().Export(str(args.out / 'scene.usda'))
        rep['requested_gpu'] = api.GetEnableGPUDynamicsAttr().Get()
        rep['requested_broadphase'] = api.GetBroadphaseTypeAttr().Get()
        phase('attach_gpu_stage')
        stage_id = UsdUtils.StageCache.Get().Insert(stage).ToLongInt()
        sim = omni.physx.get_physx_simulation_interface()
        rep['attach_success'] = sim.attach_stage(stage_id)
        rep['attached_stage'] = sim.get_attached_stage()
        assert rep['attach_success'] and rep['attached_stage'] == stage_id
        phase('initialize_gpu_physics')
        dt = 1 / 120
        sim.simulate(dt, 0.0)
        sim.fetch_results()
        rep['initialization_steps'] = 1
        phase('create_tensor_view')
        view = omni.physics.tensors.create_simulation_view('torch', stage_id)
        rep['tensor_device_ordinal'] = view.device_ordinal
        rep['tensor_device'] = str(view.device)
        assert rep['tensor_device_ordinal'] == 0, 'PhysX tensor view is not on GPU; refusing fallback'
        body = view.create_rigid_body_view('/World/Cube')
        initial = body.get_transforms().clone()
        rep['initial_transform'] = initial.cpu().tolist()
        phase('step_gpu_physics')
        for i in range(20):
            sim.simulate(dt, (i + 1) * dt)
            sim.fetch_results()
            pose = body.get_transforms().clone()
            assert pose.is_cuda and torch.isfinite(pose).all().item()
            rep['completed_steps'] = i + 1
        torch.cuda.synchronize()
        rep['final_transform'] = pose.cpu().tolist()
        rep['delta_z'] = float((pose[0, 2] - initial[0, 2]).item())
        assert -0.3 < rep['delta_z'] < -0.05, 'Gravity displacement is outside the expected range'
        rep['functional_pass'] = True
        phase('complete')
    except BaseException as exc:
        rep['error'] = f'{type(exc).__name__}: {exc}'
        rep['traceback'] = traceback.format_exc()
        traceback.print_exc()
    finally:
        save(args.out / 'child.json', rep)
        try:
            loaded_libraries(args.out)
            if args.mode == 'amp' and app is not None:
                # Check the singleton and USD context even after construction fails; do not depend on the rigid branch stage.
                from isaaclab.sim import SimulationContext
                import omni.usd
                SimulationContext.clear_instance()
                if omni.usd.get_context().get_stage() is not None:
                    omni.usd.get_context().close_stage()
                for _ in range(5):
                    app.update()
                rep['stage_closed_before_shutdown'] = omni.usd.get_context().get_stage() is None
                get_settings_manager().set_backend(None)
                import isaaclab_physx
                from isaaclab_physx.physics.physx_manager import PhysxManager
                # The process is ending: release Lab class-level host interfaces and extension hooks before unloading plugins.
                isaaclab_physx._SIMULATION_MANAGER_ENABLE_HOOK = None
                PhysxManager._timeline = None
                PhysxManager._event_bus = None
                PhysxManager._message_bus = None
                rep['lab_host_interfaces_released'] = True
            body = None
            if view is not None:
                view.invalidate()
                view = None
            if sim is not None:
                sim.detach_stage()
                sim = None
            if stage is not None:
                # UsdContext owns the scene and removes it from cache; first release only this probe's Python references.
                stage = scene = cube = api = None
                omni.usd.get_context().close_stage()
                for _ in range(5):
                    app.update()
                rep['stage_closed_before_shutdown'] = True
            if app is not None:
                # Release Python-held framework interfaces before unloading their native implementations.
                manager = None
                import gc
                gc.collect()
                rep['live_native_views_before_shutdown'] = sum(ref() is not None for ref in native_view_refs)
                save(args.out / 'child.json', rep)
                rep['shutdown_code'] = app.shutdown()
        except BaseException:
            rep['shutdown_error'] = traceback.format_exc()
        save(args.out / 'child.json', rep)
    return 0 if rep['functional_pass'] else 1


def parent(args):
    q = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.used,utilization.gpu',
                        '--format=csv,noheader,nounits'], capture_output=True, text=True, check=True)
    rows = [r.split(',') for r in q.stdout.strip().splitlines()]
    row = next(r for r in rows if int(r[0]) == args.gpu)
    if int(row[1]) > 100 or int(row[2]) != 0:
        raise RuntimeError('Device load gate failed: ' + str(row))
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    label = args.mode + ('_' + args.amp_check if args.mode == 'amp' else '')
    if args.mode == 'amp' and args.drive_compat != 'none':
        label += '_' + args.drive_compat
    if args.mode == 'amp' and args.amp_check == 'precision' and args.sim_device != 'cuda:0':
        label += '_' + args.sim_device.replace(':', '')
    args.out = Path(__file__).resolve().parent / 'runs' / (label + '_' + stamp)
    args.out.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    host_libraries = {}
    for key, folder in {'HOME': 'home', 'XDG_CACHE_HOME': 'cache', 'XDG_CONFIG_HOME': 'config',
                        'XDG_DATA_HOME': 'data', 'TMPDIR': 'tmp'}.items():
        p = args.out / folder
        p.mkdir()
        env[key] = str(p)
    env.update(CUDA_VISIBLE_DEVICES=str(args.gpu), OMNI_KIT_ALLOW_ROOT='1',
               OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', PYTHONUNBUFFERED='1',
               PYTHONDONTWRITEBYTECODE='1', PYTHONFAULTHANDLER='1',
               ISAAC_PATH=str(ROOT / 'kit_core_overlay/isaacsim'))
    if args.kit_root:
        if os.environ.get('OMNI_KIT_ACCEPT_EULA', '').lower() not in ('y', 'yes', '1'):
            raise RuntimeError('Explicit user acceptance of the Kit EULA is required for this run')
        for key in ('ISAAC_PATH', 'CARB_APP_PATH', 'PYTHONPATH'):
            env.pop(key, None)
        env['CARB_APP_PATH'] = str(args.kit_root.resolve())
        host = ROOT / 'kit_host_libs_v1/root/usr/lib/x86_64-linux-gnu'
        manifest = json.loads((ROOT / 'kit_host_libs_v1/manifest.json').read_text())
        for name, expected in manifest['library_sha256'].items():
            with (host / name).open('rb') as stream:
                actual = hashlib.file_digest(stream, 'sha256').hexdigest()
            assert actual == expected, 'Host distribution library fingerprint mismatch: ' + name
            host_libraries[name] = {'path': str(host / name), 'sha256': actual}
        env['LD_LIBRARY_PATH'] = ':'.join((str(args.kit_root.resolve()), str(host),
                                          '/usr/local/PPU_SDK/CUDA_SDK/lib64'))
        app_config = ('[package]\ntitle = "PhysX Isolated Gate"\nversion = "0.1.0"\n'
                      '[dependencies]\n"omni.kit.loop" = {}\n')
        if args.mode in ('core', 'deps'):
            cache = BASE / 'kit_registry_cache'
            cache.mkdir(exist_ok=True)
            app_config += ('\n[settings.exts."omni.kit.registry.nucleus"]\n'
                           f'cachePath = "{cache}"\ncachePrune.enabled = false\n'
                           'tryBothHttpAndHttps = false\n'
                           '\n[settings.exts."omni.kit.registry.nucleus".registries]\n'
                           "'++' = [{ name = \"isaacsim/prod/6.0\", url = "
                           '"https://ovextensionsprod.blob.core.windows.net/exts/isaacsim/prod/6.0/shared" }]\n')
        (args.out / 'probe.kit').write_text(app_config)
    else:
        from probe_lab_newton import HOST_LIBS
        env['LD_LIBRARY_PATH'] = str(HOST_LIBS) + ':' + env.get('LD_LIBRARY_PATH', '')
    cmd = [sys.executable, str(Path(__file__).resolve()), '--child', '--mode', args.mode,
           '--amp-check', args.amp_check, '--drive-compat', args.drive_compat,
           '--sim-device', args.sim_device, '--precision-steps', str(args.precision_steps),
           '--out', str(args.out)]
    if args.precision_ref is not None:
        cmd += ['--precision-ref', str(args.precision_ref)]
    if args.kit_root:
        cmd += ['--kit-root', str(args.kit_root)]
    if args.extension_root:
        cmd += ['--extension-root', str(args.extension_root)]
    if args.dependency_root:
        cmd += ['--dependency-root', str(args.dependency_root)]
    if args.native_backtrace:
        cmd = ['gdb', '--batch', '--return-child-result', '-ex', 'set pagination off',
               '-ex', 'set print thread-events off', '-ex', 'set disable-randomization off',
               '-ex', 'run', '-ex', 'python gdb.execute("bt 40") if gdb.selected_thread() else None',
               '--args'] + cmd
    rep = {'command': cmd, 'native_backtrace': args.native_backtrace,
           'physical_gpu': args.gpu, 'gpu_before': row, 'strict_pass': False,
           'probe_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
           'host_libraries': host_libraries,
           'note': 'Functional gate without throughput measurements; a few device contexts already exist, so exclusivity is not claimed'}
    save(args.out / 'result.json', rep)
    print('Evidence directory:', args.out, flush=True)
    start = time.monotonic()
    with (args.out / 'stdout.log').open('w') as log:
        proc = subprocess.Popen(cmd, cwd=args.out, env=env, stdout=log,
                                stderr=subprocess.STDOUT, start_new_session=True)
        try:
            proc.wait(timeout=900 if args.mode == 'deps' else 180)
        except subprocess.TimeoutExpired:
            rep['timeout'] = True
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
    rep['returncode'] = proc.returncode
    rep['elapsed_s'] = time.monotonic() - start
    p = args.out / 'child.json'
    rep['child'] = json.loads(p.read_text()) if p.exists() else {}
    lines = (args.out / 'stdout.log').read_text(errors='replace').splitlines()
    rep['error_lines'] = [line for line in lines if '[Error]' in line or '[Fatal]' in line
                          or 'Traceback' in line or 'Fatal Python error:' in line
                          or 'received signal SIG' in line or re.match(r'^[EF]\d{4}\s', line)]
    rep['warning_lines'] = [line for line in lines if '[Warning]' in line or re.match(r'^W\d{4}\s', line)]
    rep['log_audit_version'] = 3
    expected_steps = 5 if args.mode in ('core', 'deps', 'hostdeps') else 20
    if args.mode == 'amp' and args.amp_check in ('joints', 'train'):
        expected_steps += 28 * 2 * 6
        if args.amp_check == 'train':
            expected_steps += 32
    if args.mode == 'amp' and args.amp_check == 'precision':
        expected_steps += 2 * args.precision_steps
    rep['gate_scope'] = label
    rep['strict_pass'] = (proc.returncode == 0 and rep['child'].get('functional_pass') is True
                          and rep['child'].get('completed_steps') == expected_steps and not rep['error_lines']
                          and 'shutdown_error' not in rep['child']
                          and rep['child'].get('shutdown_code') == 0)
    rep['qualified_pass'] = rep['strict_pass']
    if (args.out / 'loaded_libraries.json').is_file():
        rep['vendor_diagnostic_audit'] = classify_vendor_diagnostics(args.out, rep['error_lines'])
        rep['qualified_pass'] = (proc.returncode == 0 and rep['child'].get('functional_pass') is True
                                 and rep['child'].get('completed_steps') == expected_steps
                                 and not rep['vendor_diagnostic_audit']['unclassified_errors']
                                 and 'shutdown_error' not in rep['child']
                                 and rep['child'].get('shutdown_code') == 0)
    # strict_pass always requires zero errors; qualified_pass explicitly discloses the official host diagnostic exception.
    save(args.out / 'result.json', rep)
    print(json.dumps({key: rep[key] for key in ('returncode', 'elapsed_s', 'strict_pass', 'qualified_pass', 'gate_scope')}
                     | {'phase': rep['child'].get('phase'), 'error': rep['child'].get('error'),
                        'error_lines': rep['error_lines']}, ensure_ascii=False), flush=True)
    return 0 if rep['strict_pass'] else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['core', 'deps', 'hostdeps', 'rigid', 'amp'], default='rigid')
    parser.add_argument('--kit-root', type=Path)
    parser.add_argument('--extension-root', type=Path)
    parser.add_argument('--dependency-root', type=Path)
    parser.add_argument('--gpu', type=int, default=7)
    parser.add_argument('--native-backtrace', action='store_true')
    parser.add_argument('--amp-check', choices=['smoke', 'joints', 'train', 'precision'], default='smoke')
    parser.add_argument('--drive-compat', choices=['none', 'angular'], default='none')
    parser.add_argument('--sim-device', choices=['cuda:0', 'cpu'], default='cuda:0')
    parser.add_argument('--precision-steps', type=int, default=32)
    parser.add_argument('--precision-ref', type=Path)
    parser.add_argument('--child', action='store_true')
    parser.add_argument('--out', type=Path)
    opts = parser.parse_args()
    if opts.mode in ('core', 'deps', 'hostdeps') and not opts.kit_root:
        parser.error('core/deps/hostdeps modes require an explicitly specified isolated Kit')
    if opts.kit_root and opts.mode in ('hostdeps', 'rigid', 'amp') and not opts.dependency_root:
        parser.error('Isolated host and simulation gates require a normalized --dependency-root')
    if opts.kit_root and opts.mode in ('deps', 'rigid', 'amp') and not opts.extension_root:
        parser.error('Isolated deps/rigid/amp modes require --extension-root')
    raise SystemExit(child(opts) if opts.child else parent(opts))
