#!/usr/bin/env python3
"""Fetch complete pinned upstream trees; do not borrow historical checkouts."""
import hashlib
import json
import os
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
LOCK = json.loads((HERE / 'source-lock.json').read_text())


def run(*args, **kwargs):
    return subprocess.check_output(args, text=True, **kwargs).strip()


def main():
    root = HERE.parent / 'sources'
    root.mkdir(exist_ok=True)
    for name, spec in LOCK['sources'].items():
        dest = root / name
        if dest.exists():
            raise RuntimeError(f'Refusing an existing source checkout: {dest}')
        run('git', 'init', '-q', str(dest))
        run('git', '-C', str(dest), 'fetch', '--depth', '1', spec['url'], spec['commit'])
        run('git', '-C', str(dest), 'checkout', '--detach', '-q', 'FETCH_HEAD',
            env={**os.environ, 'GIT_LFS_SKIP_SMUDGE': '1'})
        if run('git', '-C', str(dest), 'rev-parse', 'HEAD') != spec['commit']:
            raise RuntimeError(f'Pinned source commit mismatch: {name}')
        run('git', '-C', str(dest), 'fsck', '--full', '--no-dangling')
        # LFS files are materialized from the same upstream, with object hashes verified by git-lfs.
        if any(dest.rglob('.gitattributes')):
            run('git', '-C', str(dest), 'remote', 'add', 'origin', spec['url'])
            # WBC excludes motionbricks/out in .lfsconfig; a complete tree must
            # override upstream include/exclude filters without editing that file.
            run('git', '-C', str(dest), 'lfs', 'fetch', '--include=*', '--exclude=',
                'origin', spec['commit'])
            run('git', '-C', str(dest), 'lfs', 'checkout')
            run('git', '-C', str(dest), '-c', 'lfs.fetchinclude=', '-c', 'lfs.fetchexclude=',
                'lfs', 'fsck', '--objects', spec['commit'])
        manifest = {}
        tracked = run('git', '-C', str(dest), 'ls-files', '--stage', '-z')
        for entry in tracked.split('\0'):
            if not entry:
                continue
            metadata, rel = entry.split('\t', 1)
            mode = metadata.split()[0]
            p = dest / rel
            if mode == '160000':
                raise RuntimeError(f'Submodule acquisition is not delivered; refusing incomplete tree: {rel}')
            if p.is_symlink():
                if not p.resolve().is_relative_to(dest.resolve()):
                    raise RuntimeError(f'Source symlink escapes its checkout: {rel}')
                raw = os.readlink(p).encode('utf-8')
            elif p.is_file():
                raw = p.read_bytes()
            else:
                raise RuntimeError(f'Missing tracked source file: {rel}')
            if raw.startswith(b'version https://git-lfs.github.com/spec/v1\n'):
                raise RuntimeError(f'Unresolved LFS pointer: {p}')
            manifest[rel] = hashlib.sha256(raw).hexdigest()
        if not manifest:
            raise RuntimeError(f'Empty tracked source manifest: {name}')
        (root / f'{name}.tree-sha256.json').write_text(json.dumps(manifest, sort_keys=True) + '\n')
        print(f'Fetched and verified {name}@{spec["commit"]}', flush=True)


if __name__ == '__main__':
    main()
