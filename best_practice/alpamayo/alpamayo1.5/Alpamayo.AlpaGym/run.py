#!/usr/bin/env python3
"""Initial closed-loop runner: generate configuration, monitor progress and clean up only owned processes."""
import argparse
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import time

import psutil
import yaml
from omegaconf import OmegaConf

import session_seeds

HERE = Path(__file__).resolve().parent
RECIPE_ROOT = Path('/opt/alpagym')
REF = Path('/opt/alpagym')
WORK = REF / 'sources'
BP = WORK / 'runtime'
PY = REF / 'rl/bin/python'
SIM_PY = REF / 'sim/bin/python'
PORTS = (17002, 18080, 18081, 16005, 16789, 50157, 16012, 29622)
CHILDREN = []
OWNED = {}
ROOT = None


def base_env(model=False):
    env = {k: v for k, v in os.environ.items() if not k.startswith(('A15_', 'ALPAGYM_', 'CLRL_', 'TRITON_ROPE', 'NCCL_', 'PCCL_', 'TORCH_NCCL_', 'TORCH_FR_'))
           and k not in {'PYTHONPATH', 'CUDA_LAUNCH_BLOCKING', 'PPU_LIB_PERF_INSTRUMENT', 'TORCH_DISTRIBUTED_DEBUG'}}
    env.update(PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               CUDA_VISIBLE_DEVICES='6', PPU_PROBE_DEVICE='6', PYTHONPATH=str(BP),
               A15_GT_WINDOW_V2='1', A15_FULL_LOAD_AUDIT_DIR='', A15_STRICT_STREAM_SEED='',
               A15_ROLLOUT_KV_RESIDUAL='0', A15_DF_PHASE_TIMING='0', A15_LIFECYCLE_TIMING='0')
    if model:
        paths = [BP, BP / 'a15_sde_plugin/src', WORK / 'alpamayo15_source/src', WORK / 'cosmos_rl_source', WORK / 'alpamayo_recipes/recipes']
        paths += [WORK / 'alpagym_source/packages' / p for p in ['runtime/src', 'host/src', 'plugins/src', 'alpasim_configs/src']]
        # The launcher enumerates 8 GPUs; role workers use policy 0,1,3,4 and rollout 5.
        # Vendor torchrun is in the system environment; pin worker Python to the RL venv.
        env.update(CUDA_VISIBLE_DEVICES='0,1,3,4,5,6,2,7', PYTHON_EXEC=str(PY), PYTHONPATH=':'.join(map(str, paths)),
                   PATH=str(BP / 'bin_shims') + ':' + str(PY.parent) + ':' + env['PATH'], COSMOS_NCCL_SO_FILE='/usr/local/pccl/nccl_wrapper/lib/libnccl.so.2',
                   ALPAMAYO_ATTN_IMPLEMENTATION='sdpa', TOKENIZERS_PARALLELISM='false',
                   A15_SDE_BATCH_INFERENCE='1', ALPAGYM_INFER_BATCH_WAIT_S='3.0',
                   A15_LIGER_RMSNORM='1', A15_VISION_COMBO='1', A15_DECODE_FUSION='1',
                   A15_VISION_LAYOUT_REUSE='0', A15_P2R_AUDIT_DIR='',
                   TORCH_NCCL_TRACE_BUFFER_SIZE='0', TORCH_NCCL_ENABLE_TIMING='0')
    return env


def connected(port):
    with socket.socket() as s:
        s.settimeout(0.3)
        return s.connect_ex(('127.0.0.1', port)) == 0


def collect():
    for proc, _ in CHILDREN:
        try:
            parent = psutil.Process(proc.pid)
            if parent.create_time() != OWNED.get(proc.pid):
                continue
            for p in [parent, *parent.children(recursive=True)]:
                OWNED[p.pid] = p.create_time()
        except psutil.NoSuchProcess:
            pass
    data = {'runner_pid': os.getpid(), 'pids': {**OWNED, os.getpid(): psutil.Process().create_time()}}
    tmp = ROOT / 'owned_processes.tmp'
    tmp.write_text(json.dumps(data))
    tmp.replace(ROOT / 'owned_processes.json')


def guard():
    collect()
    value = json.loads((ROOT / 'host_guard.json').read_text())
    if not value['ok'] or time.time() - value['time'] > 120:
        raise RuntimeError('Host GPU guard rejected the run or heartbeat expired')


def spawn(command, path, env, cwd=BP):
    f = path.open('w')
    p = subprocess.Popen(list(map(str, command)), stdout=f, stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, cwd=cwd, env=env, start_new_session=True)
    CHILDREN.append((p, f))
    OWNED[p.pid] = psutil.Process(p.pid).create_time()
    collect()
    return p


def cleanup():
    collect()
    targets = []
    for pid, created in OWNED.items():
        try:
            p = psutil.Process(pid)
            if p.create_time() == created:
                targets.append(p)
                p.terminate()
        except psutil.NoSuchProcess:
            pass
    _, alive = psutil.wait_procs(targets, timeout=30)
    for p in alive:
        try:
            if p.create_time() == OWNED[p.pid]:
                p.kill()
        except psutil.NoSuchProcess:
            pass
    _, alive = psutil.wait_procs(alive, timeout=10)
    for p, f in CHILDREN:
        p.poll()
        f.close()
    remaining = []
    for p in alive:
        try:
            if p.create_time() == OWNED[p.pid] and p.status() != psutil.STATUS_ZOMBIE:
                remaining.append(p.pid)
        except psutil.NoSuchProcess:
            pass
    return remaining


def wait(ports):
    deadline = time.monotonic() + 1200
    while not all(connected(p) for p in ports):
        guard()
        if any(p.poll() is not None for p, _ in CHILDREN):
            raise RuntimeError('Service exited early; see services/*.log')
        if time.monotonic() > deadline:
            raise TimeoutError('Timed out waiting for services')
        time.sleep(5)
    print('Dedicated ports are ready:', ports, flush=True)


def prepare_services():
    root = ROOT / 'services'
    root.mkdir()
    network = yaml.safe_load((BP / 'alpasim_gen/network.yaml').read_text())
    for name, port in [('physics', 17002), ('renderer', 18081), ('controller', 16005), ('driver', 16789)]:
        network[name]['endpoints'] = [{'address': f'localhost:{port}', 'managed': name == 'controller'}]
    (root / 'network-config.yaml').write_text(yaml.safe_dump(network, sort_keys=False))
    user = yaml.safe_load((BP / 'alpasim_gen/four-cameras.yaml').read_text())
    user['scene_provider']['usdz']['data_dir'] = '/assets/scenes'
    user['simulation_config']['n_sim_steps'] = 57
    user['simulation_config']['force_gt_frame_cache']['cache_dir'] = str(root / 'frame_cache')
    user['prometheus']['worker_ports'] = [16012]
    user['scenes'] = [{'scene_id': s} for s in yaml.safe_load((BP / 'recipe_base.yaml').read_text())['dataset']['scene_ids']]
    (root / 'user-config.yaml').write_text(yaml.safe_dump(user, sort_keys=False))
    (root / 'runtime_out').mkdir()
    (root / 'runtime_out/run_metadata.yaml').write_text(yaml.safe_dump({'run_uuid': ROOT.name, 'run_name': ROOT.name}))
    return root


def start_services(root):
    for kind in ['physics', 'renderer', 'bridge', 'controller', 'driver', 'runtime']:
        env = base_env()
        if kind == 'runtime':
            env['PYTHONPATH'] = '/tmp/seed_overlay:' + str(BP)
        if kind == 'renderer':
            ws = Path('/opt/alpamayo-alpagym/workspace')
            src = ws / 'sources/nurec'
            env.update(PYTHONPATH=f'/opt/nurec-python:{src}:{ws}/gsplat/install:{ws}/tinycudann/install',
                       RUNFILES_DIR='/opt/nurec-runfiles', HOME='/tmp', TMPDIR='/tmp',
                       SLANGC_PATH=str(ws / 'nurec-components/slang-build/Release/bin/slangc'),
                       CUDA_HOME='/usr/local/PPU_SDK/CUDA_SDK', TORCH_CUDA_ARCH_LIST='8.9',
                       MAX_JOBS='2', PATH='/usr/local/PPU_SDK/CUDA_SDK/bin:' + env['PATH'])
        cwd = WORK / f'alpasim_source/src/{kind}' if kind in {'controller', 'driver'} else BP
        if kind == 'renderer':
            spawn(['/usr/local/bin/python3', '-B', HERE / 'render.py'], root / 'renderer.log', env, src)
        else:
            spawn([SIM_PY, HERE / 'service.py', kind, '--root', root], root / f'{kind}.log', env, cwd)
        if kind == 'driver':
            wait(PORTS[:5])
    wait([50157])


def add_train_seed(text, seed):
    import tomllib
    before = tomllib.loads(text)
    assert text.count('[train]\n') == 1 and 'seed' not in before['train']
    text = text.replace('[train]\n', f'[train]\nseed = {seed}\n', 1)
    after = tomllib.loads(text)
    assert after['train'].pop('seed') == seed and after == before
    return text


def prepare_train(steps, seed):
    from alpagym_host.run_artifacts import build_artifact_paths, build_run_config, write_run_artifacts
    from alpagym_host.config_validation import validate_run_config
    from alpagym_host.endpoint_registry import FileTopologyRegistry, TopologyEndpoint
    raw = yaml.safe_load((BP / 'recipe_base.yaml').read_text())
    raw.pop('artifact_paths', None)
    raw['run_root'] = str(ROOT / 'training')
    raw['policy']['model']['path'] = str(BP / 'a15_sde_bundle')
    raw['alpasim']['repo_ref'] = json.loads((RECIPE_ROOT / 'runtime.lock.json').read_text())['repos']['alpasim_source']['commit']
    raw['cosmos']['launch']['controller_port'] = 29622
    train = raw['cosmos']['train']
    train['max_num_steps'] = steps
    train['num_epochs'] = max(17, (steps + 2) // 3)
    train['ckpt'].update(enable_checkpoint=True, save_freq=steps, max_keep=2)
    cfg = OmegaConf.create(raw)
    cfg = build_run_config(cfg, build_artifact_paths(cfg))
    validate_run_config(cfg, 'run')
    write_run_artifacts(cfg)
    ap = cfg.artifact_paths
    FileTopologyRegistry(ap.topology_registry_dir).publish_alpasim_runtime(TopologyEndpoint('alpasim-runtime-0', '127.0.0.1', 50157, 4))
    ap.alpasim_scene_ids_path.write_text(yaml.safe_dump({'scene_ids': cfg.dataset.scene_ids}))
    ap.cosmos_config_path.write_text(add_train_seed(ap.cosmos_config_path.read_text(), seed))
    env = base_env(model=True)
    env.update(raw['transport']['nccl_env'])
    (ROOT / 'effective_env.json').write_text(json.dumps({k: v for k, v in env.items() if k.startswith(('A15_', 'ALPAGYM_', 'NCCL_', 'TORCH_NCCL_'))
        or k in ['CUDA_VISIBLE_DEVICES', 'PYTHON_EXEC', 'PYTHONPATH', 'COSMOS_NCCL_SO_FILE']}, indent=2))
    command = [PY, '-m', 'cosmos_rl.launcher.launch_all', '--config', ap.cosmos_config_path,
               '--policy', '1', '--rollout', '1', '--num-workers', '1', '--worker-idx', '0',
               '--port', '29622', '--log-dir', ap.log_dir, 'alpagym_runtime.cosmos.entrypoint']
    return ap, command, env


def watch(ap, steps):
    progress = time.monotonic() + 1800
    deadline = time.monotonic() + max(7200, steps * 900)
    last = 0
    while True:
        guard()
        for path in [ROOT / 'training.log', *(ROOT / 'services').glob('*.log'), *ap.log_dir.rglob('*.log')]:
            text = path.read_text(errors='replace')
            if re.search(r'Traceback \(most recent call last\):|Dropping payload after exhausted retries|ERROR[^\n]*Error during event handling', text):
                raise RuntimeError(f'Closed-loop process error: {path}')
        ctrl = ap.log_dir / 'logs_latest/controller.log'
        text = ctrl.read_text(errors='replace') if ctrl.exists() else ''
        done = max([int(n) for n in re.findall(r'INFO - Step: (\d+)/' + str(steps), text)], default=0)
        launcher = (ROOT / 'training.log').read_text(errors='replace')
        assigned = re.findall(r'with gpu devices: ([0-9]+(?:,[0-9]+)*)', launcher)
        if any({'2', '7'} & set(row.split(',')) for row in assigned):
            raise RuntimeError('Reserved GPUs 2/7 were incorrectly assigned')
        if any(row not in {'0,1,3,4', '5'} for row in assigned):
            raise RuntimeError(f'Policy/rollout GPU assignments do not match layout 0,1,3,4 / 5: {assigned}')
        if done > last:
            print(f'Complete RL step={done}/{steps}', flush=True)
            last = done
            progress = time.monotonic() + 1200
        if done >= steps:
            print('Target steps completed; waiting for normal launcher exit and checkpoint writes.', flush=True)
            break
        if any(p.poll() is not None for p, _ in CHILDREN):
            raise RuntimeError(f'Process exited early; completed {done}/{steps}')
        if time.monotonic() > min(progress, deadline):
            raise TimeoutError(f'No progress in complete training steps: {done}/{steps}')
        time.sleep(5)
    launcher = CHILDREN[-1][0]
    end = time.monotonic() + 600
    while launcher.poll() is None:
        guard()
        if time.monotonic() > end:
            raise TimeoutError('Launcher/checkpoint did not finish after training')
        time.sleep(5)
    if launcher.returncode != 0:
        raise RuntimeError(f'Launcher failed: {launcher.returncode}')


def main():
    global ROOT
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--seed', type=int, default=1234)
    p.add_argument('--steps', type=int, default=2)
    p.add_argument('--prepare-only', action='store_true')
    args = p.parse_args()
    if not 2 <= args.steps <= 1000:
        raise ValueError('steps must be in 2..1000')
    ROOT = args.root.resolve()
    assert ROOT.is_relative_to(BP / 'recipe_runs')
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / 'runner.lock').open('x') as lock:
        lock.write(str(os.getpid()) + '\n')
    result = {'complete': False, 'steps': args.steps, 'performance_improvement_confirmed': False}
    for signum in [signal.SIGINT, signal.SIGTERM]:
        signal.signal(signum, lambda s, f: (_ for _ in ()).throw(RuntimeError(f'Received stop signal {s}')))
    try:
        if args.prepare_only:
            import torch
            def forbidden(*a, **kw):
                raise RuntimeError('GPU initialization is forbidden in prepare-only mode')
            torch.cuda._lazy_init = forbidden
            torch.cuda.init = forbidden
            torch.cuda.is_available = lambda: False
            torch.cuda.device_count = lambda: 0
        ap, command, env = prepare_train(args.steps, args.seed)
        services = prepare_services()
        package = WORK / 'alpasim_source/src/runtime/alpasim_runtime'
        session_seeds.prepare_overlay(package, Path('/tmp'), args.seed)
        result['seed'] = args.seed
        result['training_run'] = str(ap.run_dir)
        if args.prepare_only:
            subprocess.run([PY, HERE / 'preflight.py', 'policy'], env=env, check=True)
            sim_env = base_env()
            sim_env['PYTHONPATH'] = '/tmp/seed_overlay:' + str(BP)
            subprocess.run([SIM_PY, HERE / 'preflight.py', 'simulator'], env=sim_env, check=True)
            result['prepared_only'] = True
            return
        guard()
        if any(connected(port) for port in PORTS):
            raise RuntimeError('Dedicated ports are occupied; existing services will not be taken over')
        start_services(services)
        spawn(command, ROOT / 'training.log', env)
        watch(ap, args.steps)
        subprocess.run([PY, str(HERE / 'check_result.py'), str(ROOT)], check=True, env=env)
        result['complete'] = True
    except Exception as e:
        result['error'] = str(e)
        raise
    finally:
        # The host may request a stop; ignore repeated signals during cleanup to preserve the original error and status.
        for signum in [signal.SIGINT, signal.SIGTERM]:
            signal.signal(signum, signal.SIG_IGN)
        result['remaining_owned_pids'] = cleanup() if CHILDREN else []
        if result['remaining_owned_pids']:
            result.update(complete=False, error='Run-owned child processes have not all exited')
        (ROOT / 'status.json').write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
        if result['remaining_owned_pids']:
            raise RuntimeError(result['error'])


if __name__ == '__main__':
    main()
