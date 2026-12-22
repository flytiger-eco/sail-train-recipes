#!/usr/bin/env python3
"""Packman transport adapter: exact Range resumption with unchanged official parsing, validation, and installation."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import threading
import time
from urllib.parse import urlparse
import xml.etree.ElementTree as ET


def save(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def ranged_download(transport, source_url, target_file_path):
    from packman._vendor import requests
    from packman import utils
    parsed = urlparse(source_url)
    if parsed.scheme != 'https' or parsed.hostname not in (
            'd4i3qtqj3r0z5.cloudfront.net', 'd2cerybs4newgl.cloudfront.net',
            'bootstrap.packman.nvidia.com') or parsed.query:
        raise RuntimeError('Only official HTTPS package sources without query parameters are allowed')
    out = Path(os.environ['SCENE_B_PACKMAN_OUT'])
    key = hashlib.sha256(source_url.encode()).hexdigest()
    parts = out.parent.parent / 'customer/packman_parts' / key
    parts.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    deadline = started + 10800
    common = {'Accept-Encoding': 'identity'}
    kwargs = dict(auth=transport._auth, proxies=transport.proxies, timeout=(20, 30), stream=True)
    # Keep the same official URL and proxy; do not bypass 403 responses.
    for attempt in range(6):
        try:
            with requests.get(source_url, headers={**common, 'Range': 'bytes=0-0'}, **kwargs) as response:
                response.raise_for_status()
                match = re.fullmatch(r'bytes 0-0/(\d+)', response.headers.get('Content-Range', ''))
                if response.status_code != 206 or not match or len(response.content) != 1:
                    raise RuntimeError('Official package source did not return the exact Range; refusing concatenation')
                size = int(match.group(1))
                etag = response.headers.get('ETag', '')
                version = response.headers.get('x-amz-version-id', '')
                if not etag or etag.startswith('W/'):
                    raise RuntimeError('Missing strong ETag; cross-request concatenation is not allowed')
            break
        except (requests.exceptions.ConnectionError, requests.exceptions.Timeout):
            if attempt == 5:
                raise
            print(f'Package object metadata network retry {attempt + 1}', flush=True)
            time.sleep(2 * (attempt + 1))
    identity = {'url': source_url, 'size': size, 'etag': etag, 'version': version}
    identity_path = parts / 'identity.json'
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        raise RuntimeError('Official object identity changed; refusing reuse of existing parts')
    save(identity_path, identity)
    utils.raise_if_less_space(str(parts / 'archive'), size * 2)
    chunk_size = 1024 * 1024
    count = (size + chunk_size - 1) // chunk_size
    thread_state = threading.local()
    progress = {'last_bytes_at': time.monotonic(), 'finished': 0}
    progress_lock = threading.Lock()

    def session():
        if not hasattr(thread_state, 'session'):
            thread_state.session = requests.Session()
        return thread_state.session

    def advance(amount=0, completed=False):
        with progress_lock:
            if amount:
                progress['last_bytes_at'] = time.monotonic()
            if completed:
                progress['finished'] += 1
                if progress['finished'] % 16 == 0 or progress['finished'] == count:
                    print(f"Completed parts {progress['finished']}/{count}", flush=True)
            if time.monotonic() - progress['last_bytes_at'] > 300:
                raise RuntimeError('No new download bytes for 300 seconds; stopping this pull')

    print(f'Range download {Path(parsed.path).name}: {size} bytes, {count} parts', flush=True)

    def fetch(index):
        start = index * chunk_size
        end = min(start + chunk_size, size) - 1
        expected = end - start + 1
        part = parts / f'{index:06d}.part'
        receipt = parts / f'{index:06d}.json'
        if receipt.exists() and part.exists():
            info = json.loads(receipt.read_text())
            if part.stat().st_size == expected and digest(part) == info['sha256']:
                advance(completed=True)
                return
            raise RuntimeError('Local verification of a completed part failed')
        for attempt in range(6):
            advance()
            if time.monotonic() >= deadline:
                raise RuntimeError('Segmented package download exceeded the 10800-second budget')
            have = part.stat().st_size if part.exists() else 0
            if have > expected:
                raise RuntimeError('Part exceeds expected length')
            if have == expected:
                save(receipt, {'sha256': digest(part), 'bytes': expected})
                advance(completed=True)
                return
            try:
                headers = {**common, 'Range': f'bytes={start + have}-{end}', 'If-Match': etag}
                with session().get(source_url, headers=headers, **kwargs) as response:
                    response.raise_for_status()
                    wanted = f'bytes {start + have}-{end}/{size}'
                    if (response.status_code != 206 or response.headers.get('Content-Range') != wanted
                            or response.headers.get('ETag') != etag
                            or response.headers.get('x-amz-version-id', '') != version
                            or int(response.headers.get('Content-Length', '-1')) != expected - have):
                        raise ValueError('Range or official object identity mismatch')
                    remaining = expected - have
                    with part.open('ab') as stream:
                        for block in response.iter_content(chunk_size=64 * 1024):
                            if time.monotonic() >= deadline:
                                raise ValueError('Package time budget exhausted')
                            if not block:
                                continue
                            if len(block) > remaining:
                                raise ValueError('Response exceeds expected length')
                            stream.write(block)
                            remaining -= len(block)
                            advance(amount=len(block))
                    if remaining:
                        raise requests.exceptions.ConnectionError('Part ended prematurely')
                save(receipt, {'sha256': digest(part), 'bytes': expected})
                advance(completed=True)
                return
            except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as exc:
                if attempt == 5:
                    raise RuntimeError(f'Part {index} retries exhausted') from exc
                print(f'Part {index} network retry {attempt + 1}', flush=True)
                time.sleep(min(2 * (attempt + 1), 10))
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(fetch, range(count)))
    target = Path(target_file_path)
    partial = target.with_name(target.name + '.customer-incomplete')
    with partial.open('wb') as stream:
        for index in range(count):
            part = parts / f'{index:06d}.part'
            receipt = json.loads((parts / f'{index:06d}.json').read_text())
            if digest(part) != receipt['sha256']:
                raise RuntimeError('Part verification failed before assembly')
            with part.open('rb') as source:
                while block := source.read(1024 * 1024):
                    stream.write(block)
    if partial.stat().st_size != size:
        raise RuntimeError('Assembled archive size mismatch')
    sha = digest(partial)
    partial.replace(target)
    save(out / f'download_{key}.json', {**identity, 'sha256_local': sha,
         'elapsed_s': time.monotonic() - started, 'transport_complete': True,
         'boundary': 'Local SHA256 is not a publisher digest; the original installer validates declared checksums and archive CRC'})
    print(f'Range assembly complete: {size} bytes, local SHA256={sha}', flush=True)


def child(amp, out):
    module = amp / 'packman_cache/packman-common/8.2.1'
    assert (module / 'run.py').is_file()
    sys.path.insert(0, str(module))
    os.environ['SCENE_B_PACKMAN_OUT'] = str(out)
    from packman.transport.httptransport import HttpTransport
    from packman._vendor import requests
    original_head = requests.head

    def bounded_head(*args, **kwargs):
        kwargs.setdefault('timeout', (20, 30))
        return original_head(*args, **kwargs)

    requests.head = bounded_head
    HttpTransport.download_from_url = ranged_download
    import packman.main
    packman.main.main_with_exception_handler(['pull', 'kit_build_deps.packman.xml',
                                              '-p', 'manylinux_2_35_x86_64'])


def download_status(amp):
    """Read-only persistent-part statistics; stored bytes do not imply validation or installation success."""
    rows = []
    for identity_file in sorted((amp / 'customer/packman_parts').glob('*/identity.json')):
        identity = json.loads(identity_file.read_text())
        folder = identity_file.parent
        stored = sum(part.stat().st_size for part in folder.glob('*.part'))
        receipts = list(folder.glob('[0-9][0-9][0-9][0-9][0-9][0-9].json'))
        rows.append({**identity, 'stored_bytes_unverified': stored,
                     'receipt_count_unverified': len(receipts),
                     'download_percent_unverified': round(100 * stored / identity['size'], 2),
                     'boundary': 'Read-only disk statistics; digests not rechecked; no claim of official installation success'})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--amp', required=True, type=Path)
    parser.add_argument('--child-out', type=Path)
    parser.add_argument('--status', action='store_true', help='Read persistent-part progress without starting downloads')
    args = parser.parse_args()
    amp = args.amp.resolve()
    assert amp == Path(os.environ['ROOT']).resolve() / 'ppu_work/physx_amp_20261120'
    if args.status:
        assert not args.child_out, '--status cannot be combined with a download child process'
        print(json.dumps(download_status(amp), ensure_ascii=False, indent=2))
        return 0
    if args.child_out:
        child(amp, args.child_out.resolve())
        return 0
    customer = amp / 'customer'
    customer.mkdir(exist_ok=True)
    with (customer / 'packman_pull.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        out = amp / 'runs' / ('deps_customer_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
        out.mkdir(parents=True, exist_ok=False)
        env = os.environ.copy()
        for key, path in {'HOME': out / 'home', 'TMPDIR': out / 'tmp',
                          'XDG_CACHE_HOME': out / 'cache', 'XDG_CONFIG_HOME': out / 'config',
                          'PM_PACKAGES_ROOT': amp / 'packman_cache'}.items():
            path.mkdir(parents=True, exist_ok=True)
            env[key] = str(path)
        env['PM_INSTALL_PATH'] = str(amp / 'PhysX-5.9.1/omni/ovexts/tools/packman')
        for key in ('PYTHONPATH', 'PM_PACKAGES_READ_CACHE', 'PM_MODULE_DIR_EXT'):
            env.pop(key, None)
        command = [sys.executable, '-S', '-s', '-E', str(Path(__file__).resolve()),
                   '--amp', str(amp), '--child-out', str(out)]
        report = {'command': command, 'returncode': None, 'timeout': False,
                  'success': False, 'boundary': 'Build dependencies only; not Kit extension-closure or training acceptance'}
        save(out / 'result.json', report)
        print('Evidence directory:', out, flush=True)
        started = time.monotonic()
        try:
            with (out / 'stdout.log').open('w') as stream:
                proc = subprocess.Popen(command, cwd=amp, env=env, stdout=stream,
                                        stderr=subprocess.STDOUT, start_new_session=True)
                try:
                    proc.wait(timeout=14400)
                except subprocess.TimeoutExpired:
                    report['timeout'] = True
                    os.killpg(proc.pid, signal.SIGTERM)
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait()
            report['returncode'] = proc.returncode
            if proc.returncode == 0:
                dependencies = ET.parse(amp / 'kit_build_deps.packman.xml').getroot().findall('dependency')
                assert all((amp / dep.attrib['linkPath']).is_dir() for dep in dependencies)
                assert (amp / 'kit_target_deps/kit_sdk_release/kit_app.py').is_file()
                report['success'] = True
                save(customer / 'packman_pull_complete.json', {'result': str(out / 'result.json'), 'returncode': 0})
        except Exception as exc:
            report['error'] = f'{type(exc).__name__}: {exc}'
        finally:
            report['elapsed_s'] = time.monotonic() - started
            save(out / 'result.json', report)
        print(json.dumps(report, ensure_ascii=False), flush=True)
        return 0 if report['success'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
