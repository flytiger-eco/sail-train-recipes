#!/usr/bin/env python3
"""Download Packman bootstrap in segments from the official source and verify the pinned source SHA256."""
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--amp', required=True, type=Path)
    parser.add_argument('--downloader', required=True, type=Path)
    args = parser.parse_args()
    root = Path(os.environ['ROOT']).resolve()
    amp = args.amp.resolve()
    assert amp == root / 'ppu_work/physx_amp_20261120', 'Only the current isolated workspace is allowed'
    tools = amp / 'PhysX-5.9.1/omni/ovexts/tools/packman'
    version = re.search(r'^export PM_PACKMAN_VERSION=([0-9.]+)$',
                        (tools / 'packman').read_text(), re.M).group(1)
    installer = tools / 'bootstrap/install_package.py'
    sha = re.search(r'COMMON_SHA256 = "([0-9a-f]{64})"', installer.read_text()).group(1)
    assert version == '8.2.1'
    assert sha == '09f0615cbc788ce4043c32275732bd020463f008fd90336f3a944bbafa3f81dc'
    target = amp / 'packman_cache/packman-common' / version
    out = amp / 'customer/packman_bootstrap'
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        url = f'https://bootstrap.packman.nvidia.com/packman-common@{version}.zip'
        report = {'url': url, 'version': version, 'expected_sha256': sha,
                  'hash_source': str(installer), 'target': str(target), 'success': False,
                  'boundary': 'Bootstrap acquisition only; not Kit dependency-closure acceptance'}
        started = time.monotonic()
        try:
            spec = importlib.util.spec_from_file_location('customer_range_download', args.downloader)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            artifact = (url, f'packman-common@{version}.zip', 13752460, sha)
            archive = mod.download(out, artifact, workers=8, chunk_size=1024 * 1024)
            report['actual_sha256'] = hashlib.file_digest(archive.open('rb'), 'sha256').hexdigest()
            if not (target / 'run.py').is_file():
                target.parent.mkdir(parents=True, exist_ok=True)
                subprocess.run([sys.executable, '-S', '-s', str(installer), str(archive), str(target)], check=True)
            assert (target / 'run.py').is_file()
            report['success'] = True
        except Exception as exc:
            report['error'] = f'{type(exc).__name__}: {exc}'
            raise
        finally:
            report['elapsed_s'] = time.monotonic() - started
            (out / 'result.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
            print(json.dumps(report, ensure_ascii=False), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
