#!/usr/bin/env python3
"""Freeze official Hub identities, then acquire and safely extract training inputs."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import tarfile

from setup_runtime import digest, exclusive_json, real_directory

MODEL = 'nvidia/GEAR-SONIC'
DATA = 'bones-studio/seed'
PARTS = [f'bones_seed_smpl/bones_seed_smpl.tar.part_a{c}' for c in 'abcdefg']
MODEL_FILES = ['sonic_release/last.pt', 'sonic_release/config.yaml', *PARTS]


def freeze(model_revision, data_revision):
    from huggingface_hub import HfApi
    api = HfApi()
    result = {'schema_version': 1, 'origin': 'Official Hugging Face API metadata; review before acquisition', 'repositories': []}
    for repo, kind, revision, names in ((MODEL, 'model', model_revision, MODEL_FILES),
                                         (DATA, 'dataset', data_revision, ['g1.tar.gz'])):
        info = api.repo_info(repo, repo_type=kind, revision=revision, files_metadata=True)
        if not re.fullmatch('[0-9a-f]{40}', info.sha):
            raise RuntimeError('Hub did not return an immutable revision')
        entries = {entry.rfilename: entry for entry in info.siblings}
        records = []
        for name in names:
            entry = entries[name]
            lfs = entry.lfs
            sha = lfs.sha256 if lfs else entry.blob_id
            size = lfs.size if lfs else entry.size
            if not sha or size is None or size <= 0:
                raise RuntimeError(f'Missing remote content identity: {repo}/{name}')
            records.append({'path': name, 'size': size, 'algorithm': 'sha256' if lfs else 'git-sha1', 'digest': sha})
        result['repositories'].append({'repo_id': repo, 'repo_type': kind, 'revision': info.sha, 'files': records})
    return result


def validate_lock(lock):
    if lock.get('schema_version') != 1:
        raise RuntimeError('Unsupported official asset lock schema')
    expected = {(MODEL, 'model'): MODEL_FILES, (DATA, 'dataset'): ['g1.tar.gz']}
    seen = set()
    for repo in lock['repositories']:
        key = repo['repo_id'], repo['repo_type']
        if key in seen or key not in expected or not re.fullmatch('[0-9a-f]{40}', repo['revision']):
            raise RuntimeError('Unexpected repository or mutable/duplicate revision')
        seen.add(key)
        if [entry['path'] for entry in repo['files']] != expected[key]:
            raise RuntimeError('Lock does not cover the exact training inputs in order')
        for entry in repo['files']:
            length = {'sha256': 64, 'git-sha1': 40}.get(entry['algorithm'])
            if not length or not re.fullmatch('[0-9a-f]{' + str(length) + '}', entry['digest']):
                raise RuntimeError('Invalid remote digest')
            if type(entry['size']) is not int or entry['size'] <= 0:
                raise RuntimeError('Invalid remote size')
    if seen != set(expected):
        raise RuntimeError('Incomplete repository lock')


def verify(path, record):
    if path.stat().st_size != record['size']:
        raise RuntimeError(f'Input size mismatch: {path}')
    if record['algorithm'] == 'sha256':
        value = digest(path)
    else:
        h = hashlib.sha1()
        h.update(f'blob {record["size"]}\0'.encode())
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                h.update(block)
        value = h.hexdigest()
    if value != record['digest']:
        raise RuntimeError(f'Input digest mismatch: {path}')


class PartsStream(io.RawIOBase):
    def __init__(self, paths):
        super().__init__()
        self.paths = iter(paths)
        self.current = None

    def readable(self):
        return True

    def readinto(self, buffer):
        while True:
            if self.current is None:
                try:
                    self.current = next(self.paths).open('rb')
                except StopIteration:
                    return 0
            count = self.current.readinto(buffer)
            if count:
                return count
            self.current.close()
            self.current = None

    def close(self):
        if self.current:
            self.current.close()
        super().close()


def safe_extract(stream, destination, mode):
    """Streaming extraction accepts only regular files/directories, never links."""
    destination.mkdir()
    seen = set()
    count = 0
    with tarfile.open(fileobj=stream, mode=mode) as archive:
        for member in archive:
            name = PurePosixPath(member.name)
            if (name.is_absolute() or '..' in name.parts or '\\' in member.name
                    or not (member.isdir() or member.isfile())):
                raise RuntimeError(f'Unsafe archive member: {member.name}')
            relative = str(name)
            if relative in ('', '.'):
                if member.isdir():
                    continue
                raise RuntimeError('Empty archive filename')
            if relative in seen:
                raise RuntimeError(f'Duplicate archive member: {relative}')
            seen.add(relative)
            target = destination / relative
            if not target.resolve().is_relative_to(destination.resolve()):
                raise RuntimeError('Archive destination escapes output')
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(member) as source, target.open('xb') as output:
                    shutil.copyfileobj(source, output, 8 * 1024 * 1024)
                if target.stat().st_size != member.size:
                    raise RuntimeError('Truncated archive member')
                count += 1
    if not count:
        raise RuntimeError('Empty archive')
    return count


def local_inputs(manifest, lock):
    mapping = json.loads(manifest.read_text())
    entries = {e['path']: e for repo in lock['repositories'] for e in repo['files']}
    if not isinstance(mapping, dict) or mapping.keys() != entries.keys():
        raise RuntimeError('Local inputs must match all locked filenames')
    result = {}
    for name, record in entries.items():
        files = mapping[name]
        if not isinstance(files, list) or not files or not all(isinstance(f, str) for f in files):
            raise RuntimeError(f'Expected an ordered list of paths for {name}')
        root = Path('/cpfs/models' if name.startswith('sonic_release/') else '/cpfs/datasets')
        paths = [Path(f) for f in files]
        if any(not f.is_absolute() or not f.resolve().is_relative_to(root) or not f.is_file() for f in paths):
            raise RuntimeError(f'Invalid input path for {name}')
        if sum(f.stat().st_size for f in paths) != record['size']:
            raise RuntimeError(f'Input size mismatch for {name}')
        h = hashlib.sha256() if record['algorithm'] == 'sha256' else hashlib.sha1()
        if record['algorithm'] == 'git-sha1':
            h.update(f'blob {record["size"]}\0'.encode())
        with io.BufferedReader(PartsStream(paths)) as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                h.update(block)
        if h.hexdigest() != record['digest']:
            raise RuntimeError(f'Input digest mismatch for {name}')
        result[name] = paths
        print(f'VERIFIED {name} {record["size"]} bytes ({len(paths)} files)', flush=True)
    return result


def acquire(args):
    lock = json.loads(args.lock.read_text())
    validate_lock(lock)
    local = local_inputs(args.local_inputs, lock) if args.local_inputs else None
    if args.command == 'verify-local':
        return
    if local is None:
        from huggingface_hub import hf_hub_download
    model = real_directory(str(args.model_dir), Path('/cpfs/models'), exists=False)
    data = real_directory(str(args.data_dir), Path('/cpfs/datasets'), exists=False)
    for output in (model, data):
        if output.exists():
            raise RuntimeError(f'Refusing existing asset output: {output}')
    model.mkdir()
    data.mkdir()
    inputs = {}
    for repo in lock['repositories']:
        for entry in repo['files']:
            destination = model / entry['path'] if entry['path'].startswith('sonic_release/') else data / 'downloads' / entry['path']
            if local is not None:
                paths = local[entry['path']]
            else:
                cache = (model if destination.is_relative_to(model) else data) / '.hf-cache'
                downloaded = Path(hf_hub_download(repo_id=repo['repo_id'], repo_type=repo['repo_type'],
                    revision=repo['revision'], filename=entry['path'], cache_dir=cache, force_download=True,
                    token=os.environ.get('HF_TOKEN') or None))
                verify(downloaded, entry)
                paths = [downloaded]
            destination.parent.mkdir(parents=True, exist_ok=True)
            with io.BufferedReader(PartsStream(paths)) as source, destination.open('xb') as output:
                shutil.copyfileobj(source, output, 8 * 1024 * 1024)
            verify(destination, entry)
            inputs[entry['path']] = {'path': str(destination), 'sha256': digest(destination), 'bytes': entry['size']}
    with (data / 'downloads/g1.tar.gz').open('rb') as stream:
        safe_extract(stream, data / 'raw', 'r|gz')
    with io.BufferedReader(PartsStream([data / 'downloads' / name for name in PARTS])) as stream:
        safe_extract(stream, data / 'smpl', 'r|')
    if not (data / 'raw/g1/csv').is_dir() or not (data / 'smpl/smpl_filtered').is_dir():
        raise RuntimeError('Official archive layout differs; inspect before adapting')
    exclusive_json(model / 'assets.json', {'lock_sha256': digest(args.lock), 'files': {k: v for k, v in inputs.items() if k.startswith('sonic_release/')}})
    exclusive_json(data / 'assets.json', {'lock_sha256': digest(args.lock), 'inputs': inputs,
        'extracted_sha256': {str(p.relative_to(data)): digest(p) for folder in ('raw', 'smpl')
                            for p in sorted((data / folder).rglob('*')) if p.is_file()}})
    print('ASSET_ACQUISITION_COMPLETE: source identity verified; no training acceptance')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    create = commands.add_parser('lock', help='Resolve and freeze official revisions without downloading large files')
    create.add_argument('--model-revision', default='main')
    create.add_argument('--data-revision', default='main')
    create.add_argument('--output', type=Path, required=True)
    fetch = commands.add_parser('fetch')
    fetch.add_argument('--lock', type=Path, required=True)
    fetch.add_argument('--model-dir', type=Path, required=True)
    fetch.add_argument('--data-dir', type=Path, required=True)
    fetch.add_argument('--local-inputs', type=Path, help='Use verified local files in place of Hub downloads')
    check = commands.add_parser('verify-local', help='Verify local inputs without copying or extracting')
    check.add_argument('--lock', type=Path, required=True)
    check.add_argument('--local-inputs', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'lock':
        value = freeze(args.model_revision, args.data_revision)
        validate_lock(value)
        exclusive_json(args.output, value)
    else:
        acquire(args)


if __name__ == '__main__':
    main()
