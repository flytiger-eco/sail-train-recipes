#!/usr/bin/env python3
"""Host/container launch with exact inputs, idle-device guards and normal-exit evidence."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from setup_runtime import HERE, digest, exclusive_json, real_directory
from device_guard import check
from preflight import inspect

KEYS = {'policy_state_dict', 'value_state_dict', 'optimizer_state_dict', 'lr_scheduler_state_dict', 'state', 'args', 'env_state_dict'}


def container_info(name, root, ppu):
    value = json.loads(subprocess.check_output(['docker', 'inspect', name], text=True, timeout=20))[0]
    if not value['State']['Running']:
        raise RuntimeError('Selected container is not running')
    mounts = {m['Destination']: m for m in value['Mounts'] if m['Type'] == 'bind'}
    if str(root) not in mounts or Path(mounts[str(root)]['Source']).resolve() != root:
        raise RuntimeError('ROOT must be mounted at the same host/container path')
    for path in ('/cpfs/models', '/cpfs/datasets'):
        if path not in mounts or Path(mounts[path]['Source']).resolve() != Path(path):
            raise RuntimeError('Models and datasets need their explicit same-path mounts')
    config = value['HostConfig']
    if config.get('Privileged') or config.get('DeviceCgroupRules') or config.get('DeviceRequests'):
        raise RuntimeError('Privileged or broad device access is not an isolated single-card container')
    protected = (root, Path('/cpfs/models'), Path('/cpfs/datasets'))
    for mount in value['Mounts']:
        destination = Path(mount['Destination'])
        if destination == Path('/dev') or destination.is_relative_to('/dev'):
            raise RuntimeError('Device bind mounts cannot bypass the explicit card mapping')
        if any(destination != parent and destination.is_relative_to(parent) for parent in protected):
            raise RuntimeError('Nested mounts must not shadow verified runtime or input files')
    devices = config.get('Devices') or []
    selected = f'/dev/alixpu_ppu{ppu}'
    expected = {('/dev/alixpu', '/dev/alixpu'), ('/dev/alixpu_ctl', '/dev/alixpu_ctl'),
                (selected, '/dev/alixpu_ppu0')}
    if len(devices) != 3 or {(d['PathOnHost'], d['PathInContainer']) for d in devices} != expected:
        raise RuntimeError('Expose only the two control nodes and the selected card as /dev/alixpu_ppu0')
    return value


def validate_args():
    for key in ('ROOT', 'CONTAINER', 'PPU', 'TERRAIN', 'RUN_NAME', 'MODEL_INPUT', 'DATA_INPUT', 'ASSET_LOCK'):
        if not os.environ.get(key):
            raise RuntimeError(f'Set {key} explicitly')
    if not re.fullmatch('[A-Za-z0-9][A-Za-z0-9_.-]*', os.environ['CONTAINER']):
        raise RuntimeError('Invalid explicit container name or ID')
    if not re.fullmatch('0|[1-9][0-9]*', os.environ['PPU']):
        raise RuntimeError('Invalid explicit PPU index')
    if not re.fullmatch('[A-Za-z0-9][A-Za-z0-9_.-]*', os.environ['RUN_NAME']):
        raise RuntimeError('Invalid RUN_NAME')
    if os.environ['TERRAIN'] != 'plane':
        raise RuntimeError('Set TERRAIN=plane to acknowledge the historical deviation')
    seed = os.environ.get('SEED', '1337')
    if seed not in ('1337', '2026'):
        raise RuntimeError('Use SEED=1337 or SEED=2026 with separate output names')
    if os.environ.get('WBC_BATCH_GRAD_CHECK', '0') not in ('0', '1'):
        raise RuntimeError('Use WBC_BATCH_GRAD_CHECK=0 or 1')
    return int(seed)


def verify_inputs(model, data, lock):
    from acquire_assets import validate_lock, verify
    content = json.loads(lock.read_text())
    validate_lock(content)
    model_status = json.loads((model / 'assets.json').read_text())
    data_status = json.loads((data / 'motion-status.json').read_text())
    identity = digest(lock)
    if model_status['lock_sha256'] != identity or data_status['asset_lock_sha256'] != identity or not data_status['ready']:
        raise RuntimeError('Model/data receipts do not refer to the selected official lock')
    repo = next(r for r in content['repositories'] if r['repo_id'] == 'nvidia/GEAR-SONIC')
    for record in repo['files'][:2]:
        verify(model / record['path'], record)
    from prepare_motion import manifest
    if (manifest(data / 'motion_lib_bones_seed/robot_filtered', '.pkl') != data_status['filtered_sha256']
            or {'smpl/' + name: value for name, value in manifest(data / 'smpl', None).items()}
            != data_status['smpl_sha256']):
        raise RuntimeError('Robot/SMPL motion contents or complete file sets changed')
    if (data_status.get('fps_source'), data_status.get('fps_target')) != (120, 30):
        raise RuntimeError('Unexpected motion conversion FPS')
    return identity


def host():
    seed = validate_args()
    root = real_directory(os.environ['ROOT'])
    # No Docker/device activity if the build receipt is missing or changed.
    status = inspect(HERE / 'source-lock.json', root)
    if not status['ready']:
        print(json.dumps(status, indent=2))
        return 78
    model = real_directory(os.environ['MODEL_INPUT'], Path('/cpfs/models'))
    data = real_directory(os.environ['DATA_INPUT'], Path('/cpfs/datasets'))
    lock = Path(os.environ['ASSET_LOCK'])
    if not lock.is_file() or lock.resolve() != lock or not lock.is_relative_to(root):
        raise RuntimeError('ASSET_LOCK must be a real file below the same-path workspace mount')
    lock_hash = verify_inputs(model, data, lock)
    run_dir = root / 'runs' / os.environ['RUN_NAME']
    model_dir = Path('/cpfs/models') / ('gear-sonic-' + os.environ['RUN_NAME'])
    if run_dir.exists() or model_dir.exists():
        raise RuntimeError('Run/log/model output names must be unused')
    info = container_info(os.environ['CONTAINER'], root, os.environ['PPU'])
    uuid = check(os.environ['PPU'])
    subprocess.run(['docker', 'exec', os.environ['CONTAINER'], 'python3',
        '/opt/EmbodiedAI.GEAR-SONIC-NVlabs/drivers/device_guard.py', '--index', '0', '--expected-uuid', uuid], check=True)
    run_dir.mkdir(parents=True)
    model_dir.mkdir()
    source = model / 'sonic_release/last.pt'
    checkpoint = model_dir / 'sonic_release_last.pt'
    shutil.copyfile(source, checkpoint)
    if digest(checkpoint) != digest(source):
        raise RuntimeError('Checkpoint copy differs from the official input')
    grad_check = os.environ.get('WBC_BATCH_GRAD_CHECK', '0')
    command = ['docker', 'exec', '-e', f'ROOT={root}', '-e', f'RUN_DIR={run_dir}',
        '-e', f'MODEL_RUN={model_dir}', '-e', f'MODEL_INPUT={model}', '-e', f'ASSET_LOCK={lock}',
        '-e', f'DATA_INPUT={data}', '-e', f'SEED={seed}',
        '-e', f'WBC_BATCH_GRAD_CHECK={grad_check}',
        '-e', f'EXPECTED_UUID={uuid}', os.environ['CONTAINER'], 'python3',
        '/opt/EmbodiedAI.GEAR-SONIC-NVlabs/drivers/launch_train.py', '--inside']
    exclusive_json(run_dir / 'launch.json', {'container_id': info['Id'], 'image_id': info['Image'],
        'host_ppu': int(os.environ['PPU']), 'container_ppu': 0, 'uuid': uuid, 'seed': seed,
        'asset_lock_sha256': lock_hash, 'input_checkpoint_sha256': digest(checkpoint),
        'terrain': 'plane', 'absolute_target_step': 43550, 'command': command})
    # Recheck immediately before starting; do not preempt a racing third-party job.
    check(os.environ['PPU'], uuid)
    with (run_dir / 'stdout.log').open('x') as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
    receipt = run_dir / 'training-status.json'
    if result.returncode != 0 or not receipt.is_file() or not json.loads(receipt.read_text())['passed']:
        print(f'TRAINING_NOT_ACCEPTED: exit={result.returncode}; inspect {run_dir}')
        return result.returncode or 1
    print(f'TRAINING_AND_NORMAL_EXIT_COMPLETE: {receipt}')
    return 0


def checkpoint_state(path):
    # Official full training-state pickle is intentionally trusted only after
    # revision + content verification. A SHA does not sandbox pickle execution.
    import torch
    # Mirror the pinned WBC PPO trainer alias in this standalone reader.
    import trl.trainer.utils as utils

    if not hasattr(utils, "OnlineTrainerState"):
        # The release pickle names trl.trainer.utils. TRL 0.28 moved the class.
        from trl.experimental.ppo.ppo_trainer import OnlineTrainerState

        utils.OnlineTrainerState = OnlineTrainerState
    value = torch.load(path, map_location='cpu', weights_only=False)
    if not KEYS.issubset(value):
        raise RuntimeError('Checkpoint is missing required complete training state')
    state = value['state']
    step = state.get('global_step') if isinstance(state, dict) else state.global_step
    return value, int(step)


def inside():
    root = real_directory(os.environ['ROOT'])
    if not inspect(HERE / 'source-lock.json', root)['ready']:
        raise RuntimeError('Container runtime receipt mismatch')
    run_dir = real_directory(os.environ['RUN_DIR'], root / 'runs')
    model = real_directory(os.environ['MODEL_RUN'], Path('/cpfs/models'))
    data = real_directory(os.environ['DATA_INPUT'], Path('/cpfs/datasets'))
    inputs = real_directory(os.environ['MODEL_INPUT'], Path('/cpfs/models'))
    launch = json.loads((run_dir / 'launch.json').read_text())
    if (verify_inputs(inputs, data, Path(os.environ['ASSET_LOCK'])) != launch['asset_lock_sha256']
            or digest(model / 'sonic_release_last.pt') != launch['input_checkpoint_sha256']
            or digest(model / 'sonic_release_last.pt') != digest(inputs / 'sonic_release/last.pt')):
        raise RuntimeError('Container input identity differs from the verified host launch')
    environment = json.loads((root / 'runtime/environment.json').read_text())
    env = {**os.environ, **environment, 'CUDA_VISIBLE_DEVICES': '0', 'RECIPE_RUN_DIR': str(run_dir)}
    if env.get('WBC_BATCH_GRAD_CHECK') == '1':
        trainer = Path(env['WBC_REPO']) / 'gear_sonic/trl/trainer/ppo_trainer.py'
        if 'WBC_BATCH_GRAD_CHECK' not in trainer.read_text():
            raise RuntimeError('Rebuild the image and runtime with the batched gradient check patch')
    check(0, os.environ['EXPECTED_UUID'])
    python = root / 'runtime/venv310/bin/python'
    # Checkpoint inspection occurs in a separate process, not before Kit in the
    # training process, preserving Kit-before-Torch initialization ordering.
    verify_command = [str(python), str(HERE / 'launch_train.py'), '--checkpoint', str(model / 'sonic_release_last.pt'), '--expected-step', '41550']
    subprocess.run(verify_command, env=env, check=True)
    command = [str(python), str(HERE / 'train_agent.py'),
        '+exp=manager/universal_token/all_modes/sonic_release',
        f'checkpoint={model}/sonic_release_last.pt', '+resume=True',
        f'seed={os.environ["SEED"]}', 'num_envs=4096', 'headless=True', 'use_wandb=False',
        f'experiment_dir={model}', f'base_dir={run_dir}/logs_rl', f'output_dir={run_dir}/output',
        f'hydra.run.dir={run_dir}/hydra', '++algo.config.num_learning_iterations=43550',
        '++manager_env.config.terrain_type=plane', '++callbacks.model_save.save_last_frequency=20',
        '++callbacks.model_save.save_frequency=2000',
        f'++manager_env.commands.motion.motion_lib_cfg.motion_file={data}/motion_lib_bones_seed/robot_filtered',
        f'++manager_env.commands.motion.motion_lib_cfg.smpl_motion_file={data}/smpl/smpl_filtered']
    exclusive_json(run_dir / 'training-command.json', {'args': command, 'environment': environment})
    result = subprocess.run(command, env=env, cwd=environment['WBC_REPO'])
    if result.returncode:
        return result.returncode
    end = json.loads((run_dir / 'training-end.json').read_text())
    if end['global_step'] != 43550 or not end['normal_shutdown_complete']:
        raise RuntimeError('Missing actual PPO completion or normal shutdown')
    subprocess.run([str(python), str(HERE / 'launch_train.py'), '--checkpoint', str(model / 'last.pt'),
                    '--expected-step', '43540'], env=env, check=True)
    exclusive_json(run_dir / 'training-status.json', {'passed': True, 'process_exit': 0,
        'global_step': 43550, 'last_saved_step': 43540, 'checkpoint_sha256': digest(model / 'last.pt'),
        'normal_shutdown_verified': True, 'scope': 'PPO completion/save/reload/exit; not independent learning quality or cross-card equivalence'})
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inside', action='store_true')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--expected-step', type=int)
    args = parser.parse_args()
    if args.checkpoint:
        _, step = checkpoint_state(args.checkpoint)
        if step != args.expected_step:
            raise RuntimeError(f'Expected checkpoint step {args.expected_step}; got {step}')
        print(f'CHECKPOINT_RELOAD_COMPLETE: step={step}')
        return 0
    return inside() if args.inside else host()


if __name__ == '__main__':
    sys.exit(main())
