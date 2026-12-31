"""Run one isolated training job. Only the process supervisor needs a host PID view."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from assets import verify
import guard
import processor

HERE = Path(__file__).resolve().parent
BP = Path('/opt/alpagym/sources/runtime')
MODEL = Path('/assets/model')
SCENES = Path('/assets/scenes')


def assets():
    import yaml
    from transformers import AutoProcessor, GenerationConfig, PretrainedConfig
    verify(MODEL, SCENES)
    config = json.loads((MODEL / 'config.json').read_text())
    if config['model_type'] != 'alpamayo1_5':
        raise ValueError('Expected the original Alpamayo 1.5 checkpoint')
    index = json.loads((MODEL / 'model.safetensors.index.json').read_text())
    shards = set(index['weight_map'].values())
    if len(shards) != 5:
        raise ValueError('Expected the released five-shard weight index')
    for name in shards:
        if Path(name).name != name or not name.endswith('.safetensors') or (MODEL / name).stat().st_size == 0:
            raise ValueError(name)
    for scene in yaml.safe_load((BP / 'recipe_base.yaml').read_text())['dataset']['scene_ids']:
        sid = scene.removeprefix('pai_')
        path = SCENES / sid / (sid + '.usdz')
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(path)
    directory = Path('/assets/processor')
    processor.prepare(directory)
    AutoProcessor.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
    bundle = BP / 'a15_sde_bundle'
    bundle.mkdir()
    # The release has no generation_config.json. Materialize the same Transformers
    # fallback locally so Cosmos-RL can export the checkpoint while offline.
    GenerationConfig.from_model_config(PretrainedConfig.from_dict(config)).save_pretrained(bundle)
    for name in processor.HASHES:
        if name != 'config.json':
            (bundle / name).symlink_to(directory / name)
    for name in sorted(shards | {'config.json', 'model.safetensors.index.json'}):
        (bundle / name).symlink_to(MODEL / name)


def supervise(steps, prepare, seed):
    root = BP / 'recipe_runs' / 'job'
    if not 1 <= seed <= 2**31 - 50000:
        raise ValueError('Seed must be positive and leave room for the session and decision offsets')
    if not 2 <= steps <= 1000:
        raise ValueError('steps must be in 2..1000')
    if not prepare:
        guard.require_idle()
    assets()
    if not prepare:
        # Hashing a full checkpoint can take minutes. A card may have been taken meanwhile.
        guard.require_idle()
    root.mkdir()
    cmd = [sys.executable, HERE / 'run.py', '--root', root, '--steps', str(steps), '--seed', str(seed)]
    env = dict(os.environ, PYTHONPATH=str(BP), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    if prepare:
        subprocess.run([*cmd, '--prepare-only'], check=True, env=env)
        print('Configuration generated. No services or training started.')
        return
    guard_file = root / 'host_guard.json'
    guard.atomic(guard_file, dict(ok=True, time=time.time(), errors=[]))
    known = {}
    with (root / 'runner.log').open('x') as log:
        child = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
        try:
            for sig in (signal.SIGINT, signal.SIGTERM):
                signal.signal(sig, lambda *_: child.terminate() if child.poll() is None else None)
            while child.poll() is None:
                guard.discover(root, known)
                gpus, apps = guard.gpu_state()
                guard.discover(root, known)
                errors = guard.classify(gpus, apps, guard.gpu_owners(known))
                guard.atomic(guard_file, dict(ok=not errors, time=time.time(), errors=errors))
                if errors:
                    raise RuntimeError(errors)
                time.sleep(5)
        finally:
            if child.poll() is None:
                child.terminate()
                child.wait(timeout=120)
    if child.returncode:
        raise RuntimeError((root / 'runner.log').read_text()[-2400:])
    status = json.loads((root / 'status.json').read_text())
    result = json.loads((root / 'acceptance.json').read_text())
    if not status['complete'] or status['remaining_owned_pids'] or not result['closed_loop_complete']:
        raise RuntimeError(status)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--steps', default=2, type=int)
    parser.add_argument('--seed', default=1234, type=int)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    supervise(args.steps, args.prepare_only, args.seed)
