#!/usr/bin/env python3
"""Fetch isolated build dependencies without changing active environments; retain commands, output, and exit status."""
import json
import os
from pathlib import Path
import subprocess
import signal
import sys
from datetime import datetime, timezone

BASE = Path(__file__).resolve().parent
PACKMAN = BASE / 'PhysX-5.9.1/omni/ovexts/tools/packman/packman'


def main():
    out = BASE / 'runs' / ('deps_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    out.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    for key, path in {
        'PM_PACKAGES_ROOT': BASE / 'packman_cache',
        'HOME': out / 'home', 'TMPDIR': out / 'tmp',
        'XDG_CACHE_HOME': out / 'cache', 'XDG_CONFIG_HOME': out / 'config',
    }.items():
        path.mkdir(parents=True, exist_ok=True)
        env[key] = str(path)
    env['PM_PYTHON_EXT'] = sys.executable
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    command = ['bash', str(PACKMAN), *sys.argv[1:]]
    rep = {'command': command, 'cache': env['PM_PACKAGES_ROOT'], 'returncode': None}
    (out / 'result.json').write_text(json.dumps(rep, ensure_ascii=False, indent=2) + '\n')
    print('Evidence directory:', out, flush=True)
    try:
        with (out / 'stdout.log').open('w') as stream:
            proc = subprocess.Popen(command, cwd=BASE, env=env, stdout=stream,
                                    stderr=subprocess.STDOUT, start_new_session=True)
            try:
                proc.wait(timeout=900)
            except subprocess.TimeoutExpired:
                rep['timeout'] = True
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
        rep['returncode'] = proc.returncode
    except Exception as exc:
        rep['error'] = f'{type(exc).__name__}: {exc}'
    finally:
        (out / 'result.json').write_text(json.dumps(rep, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(rep, ensure_ascii=False), flush=True)
    return 0 if rep['returncode'] == 0 else 1


if __name__ == '__main__':
    raise SystemExit(main())
