#!/usr/bin/env python3
"""Extended AMP training and held-out-seed effect comparison; frozen probe unchanged on disk."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import types
from datetime import datetime, timezone

from run_customer_scene_b import (
    VENDOR_LIBRARIES, attach_kit_shutdown, capture_vendor_libraries,
    check_device, normalize_kit_paths, save,
)

FROZEN_SHA = '9c0f4c5f9520461f399e68ebf90004254ed5202719e392f1bde52f5bbf4bc93a'
VENDOR_ERROR = r'^E0000\s+\S+\s+\d+ descriptor_database\.cc:633\] File already exists in database: grpc/health/v1/health\.proto$'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def adapt_runtime(source, num_envs, seed):
    """Adapt environment count, seed, and tensor sizes while retaining physics, rewards, and drive tests."""
    changes = [
        ('cfg.scene.num_envs = 2', f'cfg.scene.num_envs = {num_envs}', 1),
        ('cfg.seed = 42', f'cfg.seed = {seed}', 1),
        ("{'num_envs': 2, 'seed': 42, 'device': args.sim_device,",
         f"{{'num_envs': {num_envs}, 'seed': {seed}, 'device': args.sim_device,", 1),
        ('torch.arange(56, device=sim_device).reshape(2, 28)',
         f'torch.arange({num_envs * 28}, device=sim_device).reshape({num_envs}, 28)', 1),
        ("obs['policy'].shape == (2, 81) and info['amp_obs'].shape == (2, 162)",
         f"obs['policy'].shape == ({num_envs}, 81) and info['amp_obs'].shape == ({num_envs}, 162)", 1),
        ('.repeat(2, 1)', f'.repeat({num_envs}, 1)', 2),
        ('torch.zeros((2, 6), device=env.device)', f'torch.zeros(({num_envs}, 6), device=env.device)', 1),
    ]
    audit = []
    for old, new, count in changes:
        assert source.count(old) == count, f'Frozen source adaptation anchor changed: {old}'
        source = source.replace(old, new)
        audit.append({'from': old, 'to': new, 'count': count})
    return source, audit


def model_snapshot(agent):
    import torch
    return {role: torch.cat([p.detach().reshape(-1).cpu() for p in model.parameters() if p.requires_grad])
            for role, model in agent.models.items()}


def snapshot_digest(values):
    return {key: hashlib.sha256(value.numpy().tobytes()).hexdigest() for key, value in values.items()}


def make_runner(env, out, seed, steps):
    import yaml
    from isaaclab_rl.skrl import SkrlVecEnvWrapper, import_skrl_runner
    source = Path(os.environ['ROOT']) / 'dst/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/contrib/humanoid_amp/agents/skrl_walk_amp_cfg.yaml'
    cfg = yaml.safe_load(source.read_text())
    assert cfg['agent']['class'] == 'AMP' and cfg['agent']['task_reward_scale'] == 0.0
    assert cfg['agent']['style_reward_scale'] == 2.0
    # Retain official networks, optimizer, rewards, and motion/replay capacities; change only budget/log paths.
    cfg['seed'] = seed
    cfg['trainer'].update(timesteps=steps, headless=True, disable_progressbar=True, close_environment_at_exit=False)
    cfg['agent']['experiment'].update(directory=str(out / 'training'), experiment_name='effect',
                                    write_interval=0, checkpoint_interval=0, wandb=False)
    save(out / 'training_config.json', {'source': str(source), 'source_sha256': sha(source), 'config': cfg})
    wrapped = SkrlVecEnvWrapper(env)
    runner = import_skrl_runner('torch')(wrapped, cfg)
    assert set(runner.agent.models) == {'policy', 'value', 'discriminator'}
    assert not runner.agent.cfg.mixed_precision
    return runner, wrapped


def train(env, rep, out, args):
    import torch
    assert rep['all_joint_drives_verified']
    runner, wrapped = make_runner(env, out, args.seed, args.train_steps)
    agent = runner.agent
    initial = model_snapshot(agent)
    audit = {'steps': 0, 'updates': 0, 'optimizer_steps': 0, 'losses': {},
             'finite_gradients': True, 'active_gradient_steps': {role: 0 for role in agent.models},
             'initial_model_sha256': snapshot_digest(initial), 'terminated': 0, 'truncated': 0}
    rep['effect_training'] = audit
    model_dir = Path(os.environ['MODEL_ROOT']) / out.parent.name / out.name
    model_dir.mkdir(parents=True, exist_ok=False)
    initial_path = model_dir / 'untrained.pt'
    agent.save(str(initial_path))
    audit['initial_checkpoint'] = {'path': str(initial_path), 'sha256': sha(initial_path)}
    original_step, original_update, original_track = env.step, agent.update, agent.track_data

    def checked_step(actions):
        assert torch.isfinite(actions).all()
        obs, reward, terminated, truncated, info = original_step(actions)
        assert all(torch.isfinite(x).all() for x in (obs['policy'], reward, info['amp_obs'],
                   env.robot.data.joint_pos.torch, env.robot.data.joint_vel.torch))
        audit['steps'] += 1
        audit['terminated'] += int(terminated.sum())
        audit['truncated'] += int(truncated.sum())
        return obs, reward, terminated, truncated, info

    def pre_optimizer(optimizer, positional, keywords):
        for role, model in agent.models.items():
            params = [p for p in model.parameters() if p.requires_grad]
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params), role
            audit['active_gradient_steps'][role] += int(any(torch.count_nonzero(p.grad).item() for p in params))

    def post_optimizer(optimizer, positional, keywords):
        audit['optimizer_steps'] += 1

    def checked_track(tag, value):
        if tag.startswith('Loss / '):
            assert math.isfinite(float(value)), tag
            audit['losses'].setdefault(tag, []).append(float(value))
        original_track(tag, value)

    def checked_update(**kwargs):
        active = audit['active_gradient_steps'].copy()
        original_update(**kwargs)
        assert all(audit['active_gradient_steps'][role] > active[role] for role in active)
        audit['updates'] += 1
        if audit['updates'] % 16 == 0:
            save(out / 'child.json', rep)
            print('TRAIN', audit['steps'], audit['updates'], audit['optimizer_steps'], flush=True)

    handles = [agent.optimizer.register_step_pre_hook(pre_optimizer), agent.optimizer.register_step_post_hook(post_optimizer)]
    env.step, agent.update, agent.track_data = checked_step, checked_update, checked_track
    try:
        wrapped.reset()
        runner.run()
        torch.cuda.synchronize()
        final = model_snapshot(agent)
        audit['final_model_sha256'] = snapshot_digest(final)
        audit['model_changes'] = {role: {'changed_elements': int(torch.count_nonzero(final[role] - initial[role])),
                               'delta_l2': float((final[role] - initial[role]).norm())} for role in initial}
        assert all(row['changed_elements'] > 0 for row in audit['model_changes'].values())
        assert audit['steps'] == args.train_steps and audit['updates'] == args.train_steps // 16
        assert audit['optimizer_steps'] == audit['updates'] * 12
        assert all(len(audit['losses'][tag]) == audit['updates'] for tag in
                   ('Loss / Policy loss', 'Loss / Value loss', 'Loss / Discriminator loss'))
        path = model_dir / 'trained.pt'
        agent.save(str(path))
        restored = torch.load(path, map_location='cpu', weights_only=True)
        assert all(torch.equal(value.detach().cpu(), restored[role][key])
                   for role, model in agent.models.items() for key, value in model.state_dict().items())
        audit['checkpoint'] = {'path': str(path), 'sha256': sha(path), 'model_roundtrip_exact': True}
        rep['training_update_verified'] = True
        save(out / 'child.json', rep)
    finally:
        for handle in handles:
            handle.remove()
        env.step, agent.update, agent.track_data = original_step, original_update, original_track


def evaluate(env, rep, out, args):
    """Measure only each environment's first episode without mixing in post-reset states or displacement."""
    import numpy as np
    import torch
    runner, wrapped = make_runner(env, out, args.train_seed, 16)
    agent = runner.agent
    assert args.checkpoint.is_relative_to(Path('/cpfs/models'))
    agent.load(str(args.checkpoint))
    agent.enable_training_mode(False)
    agent.enable_models_training_mode(False)
    before = model_snapshot(agent)
    preprocessors = {key: {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}
                     for key, module in agent.checkpoint_modules.items() if 'preprocessor' in key}
    dt = env.cfg.sim.dt * env.cfg.decimation
    loader = env._motion_loader
    steps = min(args.eval_steps, env.max_episode_length)
    assert steps > 0
    rng = np.random.default_rng(args.seed)
    times = rng.uniform(0, float(loader.duration), env.num_envs)
    # The official walk clip is about 2.55 s; do not clamp to its last frame or assume seamless looping.
    # Select the closest real reference joint pose and use that frame for joint/body/velocity errors.
    reference_joints = loader.dof_positions[:, env.motion_dof_indexes]
    reference_keys = (loader.body_positions[:, env.motion_key_body_indexes]
                      - loader.body_positions[:, env.motion_ref_body_index].unsqueeze(1))
    reference_velocities = loader.body_linear_velocities[:, env.motion_ref_body_index]
    original_sample = loader.sample_times
    # Use matching held-out seeds/reference starts and preserve the official random-reset state writes.
    loader.sample_times = lambda count, duration=None: times.copy() if count == env.num_envs else original_sample(count, duration)
    try:
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        obs, info = env.reset()
    finally:
        loader.sample_times = original_sample
    state = {'root_pos': env.robot.data.root_pos_w.torch.cpu().clone(),
             'root_quat': env.robot.data.root_quat_w.torch.cpu().clone(),
             'joint_pos': env.robot.data.joint_pos.torch.cpu().clone(),
             'joint_vel': env.robot.data.joint_vel.torch.cpu().clone()}
    initial_sha = snapshot_digest(state)
    alive = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    lengths = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    sums = {key: torch.zeros(env.num_envs, device=env.device) for key in
            ('forward_speed', 'reference_forward_speed', 'velocity_error', 'joint_rmse', 'key_body_rmse')}
    falls = torch.zeros_like(alive)
    steady_sum = torch.zeros(env.num_envs, device=env.device)
    steady_samples = torch.zeros_like(lengths)
    trajectory = []
    with torch.inference_mode():
        for t in range(steps):
            pos = env.robot.data.body_pos_w.torch
            velocity = env.robot.data.body_lin_vel_w.torch[:, env.ref_body_index]
            joints = env.robot.data.joint_pos.torch
            distances = (joints[:, None, :] - reference_joints[None, :, :]).square().mean(dim=2)
            frame = distances.argmin(dim=1)
            ref_velocity = reference_velocities[frame]
            ref_joints = reference_joints[frame]
            key = pos[:, env.key_body_indexes] - pos[:, env.ref_body_index].unsqueeze(1)
            ref_key = reference_keys[frame]
            current = {'forward_speed': velocity[:, 0], 'reference_forward_speed': ref_velocity[:, 0],
                       'velocity_error': (velocity - ref_velocity).norm(dim=1),
                       'joint_rmse': (joints - ref_joints).square().mean(dim=1).sqrt(),
                       'key_body_rmse': (key - ref_key).square().mean(dim=(1, 2)).sqrt()}
            assert all(torch.isfinite(x).all() for x in current.values())
            for key, value in current.items():
                sums[key] += torch.where(alive, value, 0)
            lengths += alive.long()
            if t * dt >= 1.0:
                steady_sum += torch.where(alive, velocity[:, 0], 0)
                steady_samples += alive.long()
            inputs = {'observations': agent._observation_preprocessor(obs['policy']), 'states': None}
            _, output = agent.policy.act(inputs, role='policy')
            actions = output['mean_actions']
            assert torch.isfinite(actions).all()
            if t % 10 == 0:
                trajectory.append({'step': t, 'alive': alive.cpu().clone(), 'root_pos': pos[:, env.ref_body_index].cpu().clone(),
                                   'joint_pos': joints.cpu().clone(), 'action': actions.cpu().clone()})
            obs, reward, terminated, truncated, info = env.step(actions)
            assert all(torch.isfinite(x).all() for x in (obs['policy'], info['amp_obs'], reward))
            done = (terminated | truncated).reshape(-1)
            falls |= alive & terminated.reshape(-1)
            alive &= ~done
            if not alive.any():
                break
    metrics = {key: (value / lengths.clamp_min(1)).cpu().tolist() for key, value in sums.items()}
    metrics.update(survival_fraction=(lengths.float() / steps).cpu().tolist(),
                   survival_seconds=(lengths.float() * dt).cpu().tolist(), falls=falls.cpu().tolist(),
                   steady_forward_speed=(steady_sum / steady_samples.clamp_min(1)).cpu().tolist(),
                   steady_sample_count=steady_samples.cpu().tolist())
    after = model_snapshot(agent)
    assert all(torch.equal(before[key], after[key]) for key in before), 'Evaluation must not update networks'
    assert all(torch.equal(value, agent.checkpoint_modules[key].state_dict()[name].detach().cpu())
               for key, values in preprocessors.items() for name, value in values.items()), 'Evaluation must not update preprocessors'
    rep['effect_evaluation'] = {'seed': args.seed, 'num_envs': env.num_envs, 'steps': steps, 'dt': dt,
                               'checkpoint': str(args.checkpoint), 'checkpoint_sha256': sha(args.checkpoint),
                               'initial_state_sha256': initial_sha, 'reference_start_times': times.tolist(),
                               'metrics': metrics, 'deterministic_mean_actions': True,
                               'model_and_preprocessors_unchanged': True,
                               'reference_alignment': 'Closest real reference frame by joint pose; same-frame velocity and key-body errors',
                               'scope': 'Matching-start first episodes; no post-reset mixing; separate post-first-second speed; no discriminator scores'}
    torch.save({'initial_state': state, 'trajectory': trajectory}, out / 'evaluation_trajectory.pt')
    rep['training_update_verified'] = False
    save(out / 'child.json', rep)


def child(args, root, config):
    import logging
    import warnings
    amp = root / 'ppu_work/physx_amp_20261120'
    frozen = amp / 'probe_kit_gpu.py'
    assert sha(frozen) == FROZEN_SHA
    source, changes = adapt_runtime(frozen.read_text(), args.num_envs, args.seed)
    save(args.out / 'runtime_overrides.json', {'frozen_sha256': FROZEN_SHA, 'changes': changes,
         'scope': 'In-memory environment/seed/tensor-size adaptation; separate training callbacks; frozen disk file unchanged'})
    mod = types.ModuleType('customer_effect_runtime')
    mod.__file__ = str(frozen)
    exec(compile(source, str(frozen), 'exec'), mod.__dict__)
    original_start = mod.start_isolated_kit
    original_libraries = mod.loaded_libraries

    def libraries(out):
        original_libraries(out)
        capture_vendor_libraries(out)

    def start(ns, rep):
        sys.path.insert(0, str(ns.kit_root.resolve()))
        import kit_app
        startup = kit_app.KitApp.startup
        kit_app.KitApp.startup = lambda app, argv: startup(app, normalize_kit_paths(argv, amp, ns.out))
        try:
            app = original_start(ns, rep)
        finally:
            kit_app.KitApp.startup = startup
        return attach_kit_shutdown(app, ns.out)

    def work(env, rep, out):
        import carb
        import skrl
        old_handlers, old_propagate = skrl.logger.handlers[:], skrl.logger.propagate
        old_warning = warnings.showwarning

        class KitHandler(logging.Handler):
            def emit(self, record):
                emit = carb.log_error if record.levelno >= logging.ERROR else (
                    carb.log_warn if record.levelno >= logging.WARNING else carb.log_info)
                emit(self.format(record))

        skrl.logger.handlers, skrl.logger.propagate = [KitHandler()], False
        warnings.showwarning = lambda message, category, filename, lineno, file=None, line=None: carb.log_warn(
            warnings.formatwarning(message, category, filename, lineno, line).strip())
        try:
            (train if args.stage == 'train' else evaluate)(env, rep, out, args)
        finally:
            skrl.logger.handlers, skrl.logger.propagate = old_handlers, old_propagate
            warnings.showwarning = old_warning

    mod.start_isolated_kit, mod.loaded_libraries, mod.verify_amp_training = start, libraries, work
    ns = argparse.Namespace(mode='amp', amp_check='train', drive_compat='angular', sim_device='cuda:0',
                            precision_steps=32, precision_ref=None, kit_root=Path(config['KIT']),
                            extension_root=Path(config['EXT']), dependency_root=Path(config['DEP']),
                            gpu=args.gpu, native_backtrace=False, out=args.out, child=True)
    return mod.child(ns)


def mean(values):
    return sum(values) / len(values)


def compare_pairs(pairs, adequate_budget):
    """Preset effect gates for local experiments; no claims of official accuracy or cross-card equivalence."""
    assert pairs
    means = {role: {key: mean([mean(row[role]['metrics'][key]) for row in pairs]) for key in
                   ('survival_fraction', 'forward_speed', 'steady_forward_speed', 'reference_forward_speed',
                    'velocity_error', 'joint_rmse', 'key_body_rmse')}
             for role in ('baseline', 'trained')}
    for role in means:
        means[role]['fall_rate'] = mean([mean(row[role]['metrics']['falls']) for row in pairs])
    baseline, trained = means['baseline'], means['trained']
    initial_matches = all(row['baseline']['initial_state_sha256'] == row['trained']['initial_state_sha256']
                          and row['baseline']['reference_start_times'] == row['trained']['reference_start_times']
                          for row in pairs)
    gates = {'adequate_budget': adequate_budget, 'initial_states_match': initial_matches,
             'survival_at_least_80pct': trained['survival_fraction'] >= 0.8,
             'survival_not_regressed': trained['survival_fraction'] >= baseline['survival_fraction'],
             'steady_forward_speed_positive': trained['steady_forward_speed'] >= max(0.2, 0.5 * trained['reference_forward_speed']),
             'velocity_error_improved_20pct': trained['velocity_error'] < baseline['velocity_error'] and trained['velocity_error'] <= 0.8 * baseline['velocity_error'],
             'joint_rmse_improved_10pct': trained['joint_rmse'] < baseline['joint_rmse'] and trained['joint_rmse'] <= 0.9 * baseline['joint_rmse'],
             'key_body_rmse_not_regressed': trained['key_body_rmse'] <= baseline['key_body_rmse'],
             'majority_heldout_seeds_improved': sum(
                 mean(row['trained']['metrics']['velocity_error']) < mean(row['baseline']['metrics']['velocity_error'])
                 and mean(row['trained']['metrics']['joint_rmse']) < mean(row['baseline']['metrics']['joint_rmse'])
                 for row in pairs) > len(pairs) / 2}
    return {'means': means, 'gates': gates, 'effect_verified': all(gates.values()),
            'scope': 'Preset local external gates; held-out seeds with the same official motion, not unseen motions or cross-card accuracy'}


def parent(args, root, config):
    import fcntl
    assert not sys.flags.optimize
    assert os.environ.get('OMNI_KIT_ACCEPT_EULA', '').lower() in ('y', 'yes', '1')
    lock = (root / 'ppu_work/physx_amp_20261120/customer/verify.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert args.gate_summary and args.gate_summary.resolve().is_relative_to(root)
    gate = json.loads(args.gate_summary.read_text())
    assert gate['training_gate_pass'] and gate['frozen_probe_sha256'] == FROZEN_SHA
    assert gate['runtime_adapter_sha256'] == sha(Path(__file__).with_name('run_customer_scene_b.py'))
    out = args.out or root / 'ppu_work/physx_amp_20261120/customer/runs' / datetime.now(timezone.utc).strftime('effect_%Y%m%dT%H%M%S%fZ')
    out = out.resolve()
    assert out.is_relative_to(root)
    out.mkdir(parents=True, exist_ok=False)
    model_root = Path(os.environ.get('MODEL_ROOT', '/cpfs/models/EmbodiedAI.Humanoid-AMP-isaac-sim/' + root.name)).resolve()
    assert model_root.is_relative_to('/cpfs/models')
    os.environ['MODEL_ROOT'] = str(model_root)
    report = {'schema': 'customer_amp_effect_v1', 'gate_summary': str(args.gate_summary), 'gate_sha256': sha(args.gate_summary),
              'entry_sha256': sha(__file__), 'train_steps': args.train_steps, 'train_num_envs': args.num_envs,
              'train_seed': args.seed, 'heldout_seeds': args.eval_seeds, 'runs': [], 'effect_evaluated': False,
              'effect_verified': False, 'gpu_before': check_device(args)}
    save(out / 'summary.json', report)

    def identities(path):
        rows = [row for row in json.loads((path / 'loaded_libraries.json').read_text())
                if Path(row['path']).name in VENDOR_LIBRARIES]
        result = {Path(row['path']).name: row['sha256'] for row in rows}
        assert len(rows) == len(result) == len(VENDOR_LIBRARIES)
        return result

    host = args.gate_summary.parent / 'hostdeps'
    expected = identities(host)
    host_errors = [line for line in (host / 'stdout.log').read_text(errors='replace').splitlines()
                   if '[Error]' in line or '[Fatal]' in line or 'Traceback' in line or re.match(r'^[EF]\d{4}\s', line)]
    assert len(host_errors) <= 1 and all(re.fullmatch(VENDOR_ERROR, line) for line in host_errors)

    def run(stage, label, seed, num_envs, checkpoint=None):
        check_device(args)
        target = out / label
        target.mkdir()
        env = os.environ.copy()
        for key in ('PYTHONPATH', 'ISAAC_PATH', 'CARB_APP_PATH'):
            env.pop(key, None)
        for key, folder in {'HOME': 'home', 'XDG_CACHE_HOME': 'cache', 'XDG_CONFIG_HOME': 'config',
                            'XDG_DATA_HOME': 'data', 'TMPDIR': 'tmp'}.items():
            (target / folder).mkdir()
            env[key] = str(target / folder)
        env.update(CUDA_VISIBLE_DEVICES=str(args.gpu), OMNI_KIT_ALLOW_ROOT='1', OMP_NUM_THREADS='2',
                   OPENBLAS_NUM_THREADS='2', PYTHONUNBUFFERED='1', PYTHONFAULTHANDLER='1', CARB_APP_PATH=config['KIT'])
        env['LD_LIBRARY_PATH'] = ':'.join((config['KIT'], config['HOSTLIB'], '/usr/local/PPU_SDK/CUDA_SDK/lib64'))
        (target / 'probe.kit').write_text('[package]\ntitle = "AMP effect experiment"\nversion = "0.1.0"\n[dependencies]\n"omni.kit.loop" = {}\n')
        command = ['/usr/local/bin/python3', str(Path(__file__).resolve()), '--stage', stage, '--ppu', str(args.gpu),
                   '--out', str(target), '--seed', str(seed), '--train-seed', str(args.seed), '--num-envs', str(num_envs),
                   '--train-steps', str(args.train_steps), '--eval-steps', str(args.eval_steps)]
        if checkpoint:
            command += ['--checkpoint', str(checkpoint)]
        start_time = time.monotonic()
        with (target / 'stdout.log').open('w') as log:
            proc = subprocess.Popen(command, cwd=target, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                proc.wait(timeout=args.timeout)
            except subprocess.TimeoutExpired:
                import signal
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
        c = json.loads((target / 'child.json').read_text()) if (target / 'child.json').exists() else {}
        errors = [line for line in (target / 'stdout.log').read_text(errors='replace').splitlines()
                  if '[Error]' in line or '[Fatal]' in line or 'Traceback' in line or re.match(r'^[EF]\d{4}\s', line)]
        same = identities(target) == expected if (target / 'loaded_libraries.json').exists() else False
        qualified = (proc.returncode == 0 and c.get('functional_pass') is True and c.get('shutdown_code') == 0
                     and 'shutdown_error' not in c and c.get('all_joint_drives_verified') is True
                     and (not errors or (same and len(host_errors) == 1 and len(errors) == 1
                                         and re.fullmatch(VENDOR_ERROR, errors[0]) is not None)))
        result = {'command': command, 'returncode': proc.returncode, 'elapsed_s': time.monotonic() - start_time,
                  'qualified_pass': qualified, 'strict_pass': qualified and not errors,
                  'error_lines': errors, 'vendor_library_identity_matches': same, 'child': c}
        save(target / 'result.json', result)
        report['runs'].append({'label': label, 'path': str(target), 'returncode': proc.returncode,
                               'qualified_pass': qualified, 'strict_pass': result['strict_pass']})
        save(out / 'summary.json', report)
        print(label, proc.returncode, c.get('phase'), c.get('error'), flush=True)
        assert qualified, result
        return c

    trained = run('train', 'train', args.seed, args.num_envs)
    assert trained.get('training_update_verified') is True
    audit = trained['effect_training']
    pairs = []
    for seed in args.eval_seeds:
        assert seed != args.seed, 'Evaluation seeds must be held out'
        pair = {}
        for role, path in (('baseline', audit['initial_checkpoint']['path']), ('trained', audit['checkpoint']['path'])):
            c = run('eval', f'{role}_{seed}', seed, args.eval_num_envs, Path(path))
            pair[role] = c['effect_evaluation']
        pairs.append(pair)
    report['pairs'] = pairs
    adequate = args.train_steps >= 8192 and len(args.eval_seeds) >= 3 and all(
        row[role]['steps'] * row[role]['dt'] >= 5.0 for row in pairs for role in row)
    report['comparison'] = compare_pairs(pairs, adequate)
    report['effect_evaluated'] = True
    report['effect_verified'] = report['comparison']['effect_verified']
    save(out / 'summary.json', report)
    print(json.dumps(report['comparison'], ensure_ascii=False, indent=2))
    # Completed measurement does not imply accepted effects; report independent status fields.
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    # Retain gpu attributes for frozen-probe compatibility; public entry uses PPU.
    parser.add_argument('--ppu', '--gpu', dest='gpu', type=int)
    parser.add_argument('--ppu-uuid', '--gpu-uuid', dest='gpu_uuid')
    parser.add_argument('--reserved-ppu-uuid', '--reserved-gpu-uuid', dest='reserved_gpu_uuid', help='Optional caller-reserved UUID; no card is excluded by default')
    parser.add_argument('--gate-summary', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--stage', choices=['train', 'eval'])
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--train-seed', type=int, default=42)
    parser.add_argument('--train-steps', type=int, default=8192)
    parser.add_argument('--num-envs', type=int, default=64)
    parser.add_argument('--eval-num-envs', type=int, default=16)
    parser.add_argument('--eval-steps', type=int, default=300)
    parser.add_argument('--eval-seeds', type=int, nargs='+', default=[1001, 1002, 1003])
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--timeout', type=int, default=14400)
    args = parser.parse_args()
    assert args.num_envs >= 2 and args.eval_num_envs >= 2
    assert args.train_steps > 0 and args.train_steps % 16 == 0
    assert len(set(args.eval_seeds)) == len(args.eval_seeds) and args.eval_steps > 0
    root = Path(os.environ['ROOT']).resolve()
    envfile = root / 'ppu_work/physx_amp_20261120/customer/env.sh'
    config = dict(line.split('=', 1) for line in envfile.read_text().splitlines() if '=' in line and not line.startswith('#'))
    if args.stage:
        assert args.out and args.out.resolve().is_relative_to(root)
        return child(args, root, config)
    return parent(args, root, config)


if __name__ == '__main__':
    raise SystemExit(main())
