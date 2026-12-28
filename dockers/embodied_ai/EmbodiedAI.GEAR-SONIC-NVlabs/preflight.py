#!/usr/bin/env python3
"""Verify actual fresh-build receipts; release flags alone never authorize training."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent


def inspect(lock_path, root=None):
    from setup_runtime import digest, real_directory, runtime_manifest
    raw = lock_path.read_bytes()
    lock = json.loads(raw)
    blockers = []
    try:
        if root is None:
            raise RuntimeError('No workspace build receipt supplied')
        root = real_directory(str(root))
        receipt = root / 'setup-status.json'
        if receipt.is_symlink():
            raise RuntimeError('Linked setup receipt is not accepted')
        status = json.loads(receipt.read_text())
        if (status.get('schema_version') != 2 or not status.get('ready')
                or not status.get('fresh_build_verified') or status.get('recipe') != lock['recipe']
                or status.get('source_lock_sha256') != hashlib.sha256(raw).hexdigest()):
            raise RuntimeError('Setup receipt identity or completion mismatch')
        required = {'runtime/environment.json', 'runtime/assembly.json', 'runtime/omni-build.json',
                    'runtime/build/warp/warp/bin/warp.so',
                    'runtime/staging/omni.physx.foundation/bin/libPhysXGpu_64.so'}
        if not required.issubset(status['files']) or not status['driver_sha256']:
            raise RuntimeError('Incomplete setup artifact manifest')
        files, links = runtime_manifest(root)
        if files != status['files'] or links != status.get('symlinks', {}):
            raise RuntimeError('Runtime artifact contents, complete file set or symlink targets changed')
        delivered = {p.name for p in HERE.iterdir() if p.is_file()}
        if set(status['driver_sha256']) != delivered:
            raise RuntimeError('Driver manifest does not cover the delivered payload')
        for name, expected in status['driver_sha256'].items():
            if digest(HERE / name) != expected:
                raise RuntimeError(f'Driver changed since setup: {name}')
    except (RuntimeError, OSError, ValueError, KeyError, TypeError) as error:
        blockers.append({'id': 'fresh_build_receipt', 'detail': str(error)})
    return {'schema_version': 2, 'recipe': lock['recipe'], 'ready': not blockers,
            'source_lock_sha256': hashlib.sha256(raw).hexdigest(),
            'fresh_build_verified': not blockers, 'training_verified': False,
            'release_accepted': False, 'pending_release_checks': lock['unresolved'], 'blockers': blockers}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path)
    parser.add_argument('--root', type=Path)
    args = parser.parse_args()
    status = inspect(HERE / 'source-lock.json', args.root)
    if args.output:
        # Exclusive creation also rejects dangling symlinks and concurrent overwrites.
        with args.output.open('x', encoding='utf-8') as output:
            output.write(json.dumps(status, indent=2) + '\n')
    print(json.dumps(status, indent=2))
    return 0 if status['ready'] else 78


if __name__ == '__main__':
    sys.exit(main())
