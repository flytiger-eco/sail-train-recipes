#!/usr/bin/env python3
"""Compare static/shared CUDA runtimes in the PPU SDK; account for these separately from Kit/AMP acceptance."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import subprocess

BASE = Path(__file__).resolve().parent
SDK = Path('/usr/local/PPU_SDK/CUDA_SDK')


def no_core():
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def execute(command, out, env, limit):
    with out.open('w') as stream:
        proc = subprocess.Popen(command, env=env, cwd=out.parent, stdout=stream,
                                stderr=subprocess.STDOUT, start_new_session=True,
                                preexec_fn=no_core)
        try:
            return proc.wait(timeout=limit)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            return 124


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', type=int, default=7)
    args = parser.parse_args()
    out = BASE / 'runs' / ('runtime_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    out.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    for key in ('HOME', 'TMPDIR', 'XDG_CACHE_HOME', 'CUDA_CACHE_PATH'):
        path = out / key.lower()
        path.mkdir()
        env[key] = str(path)
    env.update(CUDA_VISIBLE_DEVICES=str(args.gpu), OMP_NUM_THREADS='2',
               LD_LIBRARY_PATH=str(SDK / 'lib64') + ':' + env.get('LD_LIBRARY_PATH', ''))
    rep = {'physical_gpu': args.gpu, 'variants': {}, 'kit_pass': False, 'amp_pass': False}
    print('Evidence directory:', out, flush=True)
    try:
        for variant in ('static', 'shared'):
            binary = out / ('probe_' + variant)
            row = rep['variants'][variant] = {'strict_pass': False}
            command = [str(SDK / 'bin/nvcc'), '-std=c++17', '-O2', '-arch=sm_89',
                       '--cudart=' + variant, str(BASE / 'probe_cuda_runtime.cu'),
                       '-L' + str(SDK / 'lib64'), '-lcuda',
                       '-Xlinker=-rpath,' + str(SDK / 'lib64'), '-o', str(binary)]
            row['compile_command'] = command
            row['compile_rc'] = execute(command, out / (variant + '_build.log'), env, 120)
            if row['compile_rc'] != 0:
                continue
            with binary.open('rb') as stream:
                row['sha256'] = hashlib.file_digest(stream, 'sha256').hexdigest()
            row['needed'] = subprocess.check_output(['readelf', '-d', str(binary)], text=True)
            usage = subprocess.check_output([
                'nvidia-smi', '-i', str(args.gpu), '--query-gpu=name,memory.used,utilization.gpu',
                '--format=csv,noheader,nounits'], text=True, timeout=10).strip()
            row['gpu_before'] = usage
            name, used, util = [x.strip() for x in usage.split(',')]
            if name != 'ZW-M890P' or float(used) > 100 or float(util) != 0:
                raise RuntimeError('GPU does not satisfy the low-load gate')
            row['returncode'] = execute([str(binary)], out / (variant + '_run.log'), env, 60)
            log = (out / (variant + '_run.log')).read_text()
            row['strict_pass'] = row['returncode'] == 0 and 'STRICT_PASS ' in log
    except Exception as exc:
        rep['error'] = f'{type(exc).__name__}: {exc}'
    finally:
        (out / 'result.json').write_text(json.dumps(rep, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({k: {f: v.get(f) for f in ('compile_rc', 'returncode', 'strict_pass')}
                      for k, v in rep['variants'].items()}, ensure_ascii=False), flush=True)
    return 0 if len(rep['variants']) == 2 and all(v['strict_pass'] for v in rep['variants'].values()) else 1


if __name__ == '__main__':
    raise SystemExit(main())
