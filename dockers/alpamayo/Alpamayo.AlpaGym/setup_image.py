#!/usr/bin/env python3
"""Fetch locked upstream sources into an empty workspace; never restore runtime artifacts."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from http.client import IncompleteRead
import json
from pathlib import Path, PurePosixPath
import tarfile
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

RECIPE = Path(__file__).resolve().parents[3]
LOCK_PATH = RECIPE / 'dockers/alpamayo/Alpamayo.AlpaGym/versions.lock.json'
DOWNLOAD_CHUNK_BYTES = 1 << 20
DOWNLOAD_WORKERS = 4


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def download(url, destination, digest, size, headers=None):
    """Download fresh bytes and check both the locked size and SHA-256."""
    chunk_size = DOWNLOAD_CHUNK_BYTES

    def fetch_range(start):
        end = min(start + chunk_size, size) - 1
        request_headers = dict(headers or {}, Range=f'bytes={start}-{end}')
        request_headers['Accept-Encoding'] = 'identity'
        separator = '&' if '?' in url else '?'
        for attempt in range(3):
            range_url = url + separator + urlencode({'range_start': start, 'range_attempt': attempt})
            try:
                with urlopen(Request(range_url, headers=request_headers), timeout=180) as response:
                    if response.status != 206 or response.headers.get('Content-Range') != f'bytes {start}-{end}/{size}':
                        raise RuntimeError(f'Source range response does not match the lock: {destination.name}')
                    if response.headers.get('Content-Encoding', 'identity').lower() != 'identity':
                        raise RuntimeError(f'Source range response is encoded: {destination.name}')
                    data = response.read(chunk_size + 1)
            except (TimeoutError, ConnectionError, URLError, IncompleteRead) as exc:
                if isinstance(exc, HTTPError):
                    exc.close()
                    if exc.code not in (408, 500, 502, 503, 504):
                        raise
                if attempt == 2:
                    raise RuntimeError(f'Source range transport failed: {destination.name}; '
                                       f'range={start}-{end}, attempts=3') from exc
                time.sleep(2 ** attempt)
                continue
            if len(data) == end - start + 1:
                return data
            if attempt == 2:
                raise RuntimeError(f'Source range response is truncated: {destination.name}; '
                                   f'range={start}-{end}, expected={end - start + 1}, received={len(data)}')

    total = 0
    with destination.open('xb') as output, ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS) as executor:
        for batch_start in range(0, size, chunk_size * DOWNLOAD_WORKERS):
            starts = range(batch_start, min(batch_start + chunk_size * DOWNLOAD_WORKERS, size), chunk_size)
            for data in executor.map(fetch_range, starts):
                output.write(data)
                total += len(data)
    if total != size or sha(destination) != digest:
        raise RuntimeError(f'Source download failed integrity checks: {destination.name}')


def fetch_registry_sources(lock, destination, result=None):
    """Fetch only source layers from the official registry, never its wheelhouse."""
    registry = lock['source_registry']
    repository = registry['repository']
    query = urlencode({'service': 'ghcr.io', 'scope': f'repository:{repository}:pull'})
    with urlopen('https://ghcr.io/token?' + query, timeout=60) as response:
        token = json.load(response)['token']
    headers = {'Authorization': 'Bearer ' + token,
               'Accept': 'application/vnd.oci.image.manifest.v1+json'}
    base = f'https://ghcr.io/v2/{repository}'
    with urlopen(Request(base + '/manifests/sha256:' + registry['manifest_sha256'], headers=headers), timeout=60) as response:
        raw = response.read()
    if hashlib.sha256(raw).hexdigest() != registry['manifest_sha256']:
        raise RuntimeError('Registry manifest does not match the source lock')
    layers = {row['digest']: row for row in json.loads(raw)['layers']}
    if result is None:
        result = {}
    for name, row in registry['layers'].items():
        digest = row['sha256']
        if layers['sha256:' + digest]['size'] != row['bytes']:
            raise RuntimeError(f'Layer size differs from source lock: {name}')
        archive = destination / (name + '.tar')
        download(base + '/blobs/sha256:' + digest, archive, digest, row['bytes'], headers)
        result[name] = {'sha256': digest, 'bytes': row['bytes']}
    for name, row in registry['archives'].items():
        archive = destination / (name + '.tar.gz')
        with tarfile.open(destination / (row['layer'] + '.tar')) as source:
            matches = [m for m in source.getmembers() if PurePosixPath(m.name).as_posix().removeprefix('./') == row['member']]
            if len(matches) != 1 or not matches[0].isfile():
                raise RuntimeError(f'Expected exactly one regular source archive: {name}')
            member = matches[0]
            if member.size != row['bytes']:
                raise RuntimeError(f'Source archive size differs from source lock: {name}')
            with source.extractfile(member) as data, archive.open('xb') as output:
                while chunk := data.read(8 << 20):
                    output.write(chunk)
        if sha(archive) != row['sha256']:
            raise RuntimeError(f'Source archive SHA-256 differs from source lock: {name}')
        result[name] = {'sha256': row['sha256'], 'bytes': row['bytes']}
    return result
