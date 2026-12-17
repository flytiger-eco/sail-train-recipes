#!/usr/bin/env python3
"""Download pinned source archives and verify all files against the original remote commit/tree."""
import argparse
import hashlib
import json
import os
import signal
from pathlib import Path
import re
import subprocess
import tarfile
import time
import urllib.request
import urllib.parse
import urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading


def git(directory, *args, timeout=120):
    command = ['git', '-C', str(directory), '-c', 'http.version=HTTP/1.1',
               '-c', 'protocol.version=2', '-c', 'core.autocrlf=false',
               '-c', 'filter.lfs.clean=cat', '-c', 'filter.lfs.required=false', *args]
    proc = subprocess.Popen(command, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, start_new_session=True)
    try:
        output, _ = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        # Terminate this command's remote-https children on timeout as well.
        os.killpg(proc.pid, signal.SIGKILL)
        proc.communicate()
        raise
    if proc.returncode:
        raise subprocess.CalledProcessError(proc.returncode, command, output)
    return output.strip()


def ranged_blob(url, oid, parts, stop, deadline):
    """Resume failed blobs with small Ranges; verify against the pinned Git blob SHA."""
    headers = {'User-Agent': 'pinned-source-verifier/1.0', 'Accept-Encoding': 'identity'}
    request = urllib.request.Request(url, headers={**headers, 'Range': 'bytes=0-0'})
    with urllib.request.urlopen(request, timeout=30) as response:
        match = re.fullmatch(r'bytes 0-0/(\d+)', response.headers.get('Content-Range', ''))
        assert response.status == 206 and match, 'Source does not support exact Range requests'
        assert len(response.read(2)) == 1, 'Range metadata length mismatch'
        size = int(match.group(1))
        assert 0 < size <= 16 * 1024 * 1024, 'Blob size exceeds allowed bounds'
    parts.mkdir(parents=True, exist_ok=True)
    part = parts / (oid + '.part')
    while (part.stat().st_size if part.exists() else 0) < size:
        assert not stop.is_set() and time.monotonic() < deadline, 'Part source exceeded the deadline or was stopped'
        have = part.stat().st_size if part.exists() else 0
        end = min(have + 65536, size) - 1
        request = urllib.request.Request(url, headers={**headers, 'Range': f'bytes={have}-{end}'})
        with urllib.request.urlopen(request, timeout=30) as response:
            assert response.status == 206, 'Part response did not return 206'
            assert response.headers.get('Content-Range') == f'bytes {have}-{end}/{size}', 'Part Range mismatch'
            assert int(response.headers.get('Content-Length', '-1')) == end - have + 1, 'Part declared length mismatch'
            remaining = end - have + 1
            with part.open('ab') as stream:
                while remaining:
                    assert time.monotonic() < deadline, 'Part source time budget exhausted'
                    block = response.read1(min(8192, remaining))
                    assert block, 'Part ended prematurely; retaining downloaded bytes'
                    stream.write(block)
                    remaining -= len(block)
                assert not response.read(1), 'Part exceeds expected length'
    assert part.stat().st_size == size, 'Local blob exceeds expected length'
    content = part.read_bytes()
    assert hashlib.sha1(b'blob ' + str(len(content)).encode() + b'\0' + content).hexdigest() == oid, 'Segmented blob SHA mismatch'
    return content


def fetch_raw(directory, owner, name, commit, report, save):
    """Transfer and verify each blob independently; retain verified files if another file fails."""
    listing = git(directory, 'ls-tree', '-r', '-z', 'FETCH_HEAD')
    groups = {}
    for entry in listing.split('\0'):
        if not entry:
            continue
        head, relative = entry.split('\t', 1)
        mode, kind, oid = head.split()
        assert kind == 'blob' and mode in ('100644', '100755', '120000'), head
        assert not relative.startswith('/') and '..' not in Path(relative).parts and '.git' not in Path(relative).parts
        groups.setdefault(oid, []).append((mode, relative))
    report['raw'] = {'unique_blobs': len(groups), 'verified_blobs': 0, 'verified_bytes': 0, 'workers': 8}
    stop = threading.Event()
    start = time.monotonic()
    pending = {}
    links = []
    for oid, entries in groups.items():
        restored = False
        for mode, relative in entries:
            target = directory / relative
            if target.exists() or target.is_symlink():
                if mode == '120000':
                    assert target.is_symlink(), 'Existing source symlink type mismatch'
                    content = os.readlink(target).encode()
                else:
                    assert target.is_file() and not target.is_symlink(), 'Existing source file type mismatch'
                    content = target.read_bytes()
                actual = hashlib.sha1(b'blob ' + str(len(content)).encode() + b'\0' + content).hexdigest()
                assert actual == oid, 'Existing source blob verification failed: ' + relative
                if mode != '120000':
                    assert bool(target.stat().st_mode & 0o111) == (mode == '100755'), 'Existing source permissions mismatch'
                restored = True
        if restored and all((directory / path).is_symlink() if mode == '120000' else (directory / path).is_file() for mode, path in entries):
            report['raw']['verified_blobs'] += 1
            report['raw']['verified_bytes'] += len(content)
        else:
            pending[oid] = entries
    report['raw']['resumed_verified_blobs'] = report['raw']['verified_blobs']
    save()

    # Fetch missing objects in small pack batches; Git still verifies every object.
    blob_ids = list(pending)
    batches = [blob_ids[i:i + 32] for i in range(0, len(blob_ids), 32)]

    def fetch_batch(batch):
        try:
            git(directory, 'fetch', '--no-write-fetch-head', '--no-tags',
                'https://gh-proxy.com/https://github.com/' + owner + '/' + name + '.git',
                *batch, timeout=90)
            return True
        except Exception:
            return False

    with ThreadPoolExecutor(max_workers=8) as pool:
        for index, ok in enumerate(pool.map(fetch_batch, batches)):
            report['raw']['git_batches_completed'] = index + 1
            report['raw']['git_batches_total'] = len(batches)
            if index % 8 == 0:
                print('GIT_BLOB_BATCH_PROGRESS', index + 1, len(batches), flush=True)
                save()

    def download(oid, entries):
        if stop.is_set():
            raise RuntimeError('Another file failure or rate limit triggered a stop')
        relative = entries[0][1]
        upstream = f'https://raw.githubusercontent.com/{owner}/{name}/{commit}/' + urllib.parse.quote(relative)
        failures = []
        sources = ['git-object']
        if round_index or report['raw']['resumed_verified_blobs']:
            sources += ['range:https://ghfast.top/', 'range:https://gh-proxy.com/', 'range:']
        sources += ['https://gh-proxy.com/', 'https://ghfast.top/', '']
        for base in sources:
            if stop.is_set():
                raise RuntimeError('Concurrent downloads have stopped')
            try:
                if base == 'git-object':
                    content = subprocess.check_output(['git', '-C', str(directory), 'cat-file', 'blob', oid],
                                                      stderr=subprocess.DEVNULL, timeout=5,
                                                      env={**os.environ, 'GIT_NO_LAZY_FETCH': '1'})
                elif base.startswith('range:'):
                    content = ranged_blob(base[6:] + upstream, oid,
                                          directory.parent / 'source_downloads' / directory.name / 'parts',
                                          stop, min(start + 3600, time.monotonic() + 600))
                else:
                    request = urllib.request.Request(base + upstream, headers={'User-Agent': 'pinned-source-verifier/1.0'})
                    started = time.monotonic()
                    with urllib.request.urlopen(request, timeout=30) as response:
                        assert response.status == 200
                        blocks, size = [], 0
                        while True:
                            block = response.read1(65536)
                            if not block:
                                break
                            size += len(block)
                            assert size <= 16 * 1024 * 1024, 'Blob exceeds the size limit'
                            assert time.monotonic() - started < 120, 'Blob source exceeded the deadline'
                            blocks.append(block)
                        content = b''.join(blocks)
                assert len(content) <= 16 * 1024 * 1024
                actual = hashlib.sha1(b'blob ' + str(len(content)).encode() + b'\0' + content).hexdigest()
                assert actual == oid, f'Original blob SHA mismatch: {relative}'
                for mode, path in entries:
                    target = directory / path
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if mode == '120000':
                        # Defer symlinks until regular files finish to prevent changes to parent paths.
                        continue
                    if target.exists():
                        assert target.is_file() and not target.is_symlink() and target.read_bytes() == content, 'Existing source contents mismatch'
                    else:
                        with target.open('xb') as stream:
                            stream.write(content)
                    target.chmod(0o755 if mode == '100755' else 0o644)
                return oid, len(content), content if any(m == '120000' for m, _ in entries) else None
            except urllib.error.HTTPError as exc:
                failures.append(str(exc))
                if exc.code in (429,):
                    stop.set()
                    raise RuntimeError('Source rate-limited; stop concurrent downloads without rapid restart') from exc
            except Exception as exc:
                failures.append(str(exc))
        raise RuntimeError(relative + ': ' + '; '.join(failures))

    failures = {}
    last_report = start
    for round_index in range(3):
        if round_index:
            time.sleep(30 * round_index)
            # Raw HTTP may reject workflow paths; recover original Git objects on retries.
            retry_ids = list(pending)
            retry_batches = [retry_ids[i:i + 32] for i in range(0, len(retry_ids), 32)]
            with ThreadPoolExecutor(max_workers=8) as pool:
                report['raw']['retry_git_batches_ok'] = sum(pool.map(fetch_batch, retry_batches))
            save()
        failures = {}
        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = {pool.submit(download, oid, entries): oid for oid, entries in pending.items()}
            try:
                for future in as_completed(futures):
                    oid = futures[future]
                    try:
                        oid, size, content = future.result()
                    except Exception as exc:
                        failures[oid] = str(exc)
                        if stop.is_set():
                            raise
                        continue
                    report['raw']['verified_blobs'] += 1
                    report['raw']['verified_bytes'] += size
                    report['raw']['elapsed_s'] = time.monotonic() - start
                    assert time.monotonic() - start < 3600, 'Raw file downloads exceeded the deadline'
                    if content is not None:
                        links += [(path, content.decode()) for mode, path in groups[oid] if mode == '120000']
                    if time.monotonic() - last_report >= 15:
                        print('RAW_BLOB_PROGRESS', report['raw'], flush=True)
                        save()
                        last_report = time.monotonic()
            except BaseException:
                stop.set()
                for future in futures:
                    future.cancel()
                raise
        report['raw']['failed_blobs'] = failures
        save()
        if not failures:
            break
        print('Retrying only failed blobs:', len(failures), 'Verified:', report['raw']['verified_blobs'], flush=True)
        pending = {oid: groups[oid] for oid in failures}
    assert not failures, f'Source files still have download failures: {failures}'
    for relative, dest in links:
        target = directory / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        assert (target.parent / dest).resolve().is_relative_to(directory), 'Source symlink escapes the workspace'
        if target.is_symlink():
            assert os.readlink(target) == dest, 'Existing source symlink content mismatch'
        else:
            target.symlink_to(dest)
    save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('repository')
    parser.add_argument('commit')
    parser.add_argument('--raw', action='store_true', help='Fetch blobs directly for connections with repeated archive interruptions')
    parser.add_argument('--resume', action='store_true', help='Resume only the current incomplete raw sources at the same commit')
    args = parser.parse_args()
    match = re.fullmatch(r'https://github\.com/([\w.-]+)/([\w.-]+)\.git', args.repository)
    assert match and re.fullmatch(r'[0-9a-f]{40}', args.commit), 'An explicit pinned GitHub commit is required'
    owner, name = match.groups()
    directory = args.directory.resolve()
    evidence = directory.parent / 'source_downloads' / directory.name
    if args.resume:
        assert args.raw and directory.is_dir() and (directory / '.git').is_dir(), 'Resume is supported only for incomplete raw workspaces'
        previous = json.loads((evidence / 'result.json').read_text())
        assert previous['repository'] == args.repository and previous['commit'] == args.commit and previous.get('verified') is False
        assert git(directory, 'rev-parse', 'FETCH_HEAD') == args.commit, 'Resume commit identity mismatch'
        report = {'repository': args.repository, 'commit': args.commit, 'attempts': [], 'verified': False,
                  'previous_attempt': previous}
    else:
        assert not directory.exists(), 'Source directory must be new; use explicit --resume for an existing failed run'
        directory.mkdir(parents=True)
        evidence.mkdir(parents=True, exist_ok=False)
        report = {'repository': args.repository, 'commit': args.commit, 'attempts': [], 'verified': False}

    def save():
        (evidence / 'result.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')

    save()
    try:
        if not args.resume:
            git(directory, 'init')
            git(directory, 'remote', 'add', 'origin', args.repository)
        mirror = os.getenv("GIT_MIRROR_BASE", "").rstrip("/")
        if mirror and not args.resume:
            remote = mirror + "/" + args.repository.rsplit("/", 1)[-1]
            git(directory, "fetch", "--depth=1", "--no-tags", remote, args.commit, timeout=900)
            if git(directory, "rev-parse", "FETCH_HEAD") != args.commit:
                raise RuntimeError("Mirror commit mismatch")
            git(directory, "fsck", "--full", "--no-dangling")
            git(directory, "checkout", "--detach", args.commit)
            tree = git(directory, "rev-parse", "HEAD^{tree}")
            if git(directory, "write-tree") != tree or git(directory, "status", "--porcelain"):
                raise RuntimeError("Mirror worktree mismatch")
            report.update(verified=True, actual_tree=tree, expected_tree=tree, method="pinned-git-mirror")
            print("PINNED_TREE_VERIFIED", args.commit, tree, flush=True)
            return 0
        # Fetch commit/tree metadata without waiting for a large blob pack.
        metadata_ok = args.resume
        for base in (() if args.resume else ('https://gh-proxy.com/', '', 'https://ghfast.top/')):
            row = {'kind': 'git_metadata', 'url': base + args.repository}
            report['attempts'].append(row)
            try:
                output = git(directory, 'fetch', '--filter=blob:none', '--depth=1', '--no-tags',
                             base + args.repository, args.commit, timeout=120)
                assert git(directory, 'rev-parse', 'FETCH_HEAD') == args.commit
                row['output'] = output
                metadata_ok = True
                break
            except Exception as exc:
                row['error'] = str(exc)
                print('Metadata source failed:', row['url'], row['error'], flush=True)
            finally:
                save()
        assert metadata_ok, 'Cannot download pinned commit metadata; do not fabricate a substitute commit'
        expected_tree = git(directory, 'rev-parse', 'FETCH_HEAD^{tree}')
        report['expected_tree'] = expected_tree
        archive = None
        upstream = f'https://codeload.github.com/{owner}/{name}/tar.gz/{args.commit}'
        github_archive = f'https://github.com/{owner}/{name}/archive/{args.commit}.tar.gz'
        urls = ['https://ghfast.top/' + github_archive, 'https://gh-proxy.com/' + github_archive, upstream]
        for trial, url in enumerate([] if args.raw else urls):
            path = evidence / f'archive_{trial}.tar.gz'
            row = {'kind': 'archive', 'url': url, 'path': str(path)}
            report['attempts'].append(row)
            start = time.monotonic()
            try:
                request = urllib.request.Request(row['url'], headers={'User-Agent': 'pinned-source-verifier/1.0'})
                digest = hashlib.sha256()
                count = 0
                with urllib.request.urlopen(request, timeout=60) as response, path.open('xb') as stream:
                    assert response.status == 200, response.status
                    row['response_url'] = response.url
                    declared = response.headers.get('Content-Length')
                    last_report = start
                    while True:
                        block = response.read1(65536)
                        if not block:
                            break
                        stream.write(block)
                        digest.update(block)
                        count += len(block)
                        row.update(bytes=count, elapsed_s=time.monotonic() - start)
                        assert count <= 512 * 1024 * 1024, 'Archive exceeds the safe size limit'
                        assert time.monotonic() - start < 900, 'Archive source exceeded the 900-second deadline'
                        if time.monotonic() - last_report >= 15:
                            print('Archive byte progress:', row['url'], count, declared, flush=True)
                            save()
                            last_report = time.monotonic()
                    assert not declared or count == int(declared), 'Archive length does not match the response declaration'
                    row.update(bytes=count, sha256=digest.hexdigest())
                with tarfile.open(path, 'r:gz') as tar:
                    members = tar.getmembers()
                    assert members and len(members) < 100000
                    prefix = members[0].name.rstrip('/') + '/'
                    unpack = []
                    for member in members:
                        if member.name.rstrip('/') == prefix.rstrip('/'):
                            continue
                        assert member.name.startswith(prefix), member.name
                        relative = member.name[len(prefix):]
                        assert relative and not relative.startswith('/') and '..' not in Path(relative).parts
                        assert '.git' not in Path(relative).parts
                        unpack.append(member.replace(name=relative))
                    # The data filter rejects path escapes, device nodes, and unsafe links.
                    tar.extractall(directory, members=unpack, filter='data')
                archive = path
                row['elapsed_s'] = time.monotonic() - start
                break
            except Exception as exc:
                row['error'] = str(exc)
                print('Archive source failed:', row['url'], row['error'], flush=True)
                # Do not unpack failed downloads; stop on unpack failure to avoid mixed archives.
                if 'unpack' in locals():
                    raise
            finally:
                save()
        if archive is None:
            print('Switching to independent blob downloads and SHA verification instead of one large transfer', flush=True)
            fetch_raw(directory, owner, name, args.commit, report, save)
        git(directory, 'add', '--force', '--all', timeout=120)
        actual_tree = git(directory, 'write-tree')
        report['actual_tree'] = actual_tree
        assert actual_tree == expected_tree, f'Complete source Git tree mismatch: {actual_tree} != {expected_tree}'
        # The commit comes from the remote; index/tree come from per-file verified contents.
        git(directory, 'update-ref', '--no-deref', 'HEAD', args.commit)
        assert git(directory, 'rev-parse', 'HEAD') == args.commit
        assert not git(directory, 'status', '--porcelain')
        report.update(verified=True, archive=str(archive), boundary='No previous build artifacts; the complete Git tree matches the pinned commit')
        print('PINNED_TREE_VERIFIED', args.commit, actual_tree, flush=True)
        return 0
    except Exception as exc:
        report['error'] = str(exc)
        raise
    finally:
        save()


if __name__ == '__main__':
    raise SystemExit(main())
