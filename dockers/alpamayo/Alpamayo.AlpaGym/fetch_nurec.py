"""Fetch upstream PyPI distributions for the pinned SDK, verifying size and SHA-256."""
from concurrent.futures import ThreadPoolExecutor
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
import sys
import setup_image as setup

MANIFEST = setup.RECIPE / 'dockers/requirements/alpamayo/Alpamayo.AlpaGym.nurec.json'


def fetch(directory, manifest=MANIFEST):
    directory.mkdir()
    wheels = json.loads(manifest.read_text())

    def download(item):
        name, row = item
        if (Path(name).name != name or not name.endswith(('.whl', '.tar.gz'))
                or type(row['size']) is not int or row['size'] <= 0
                or not re.fullmatch('[0-9a-f]{64}', row['sha256'])
                or not row['url'].startswith('https://files.pythonhosted.org/packages/')
                or not row['url'].endswith('/' + name)):
            raise ValueError(f'Invalid PyPI artifact: {name}')
        # Try the SDK's configured wheel index first. Only accept the locked bytes.
        if name.endswith('.whl') and row['size'] > 500_000:
            with tempfile.TemporaryDirectory() as tmp:
                dist, version = name.split('-')[:2]
                result = subprocess.run([sys.executable, '-m', 'pip', 'download', '--disable-pip-version-check',
                    '--no-deps', '--only-binary=:all:', '--retries', '1', '--dest', tmp,
                    f'{dist}=={version}'], stdout=subprocess.DEVNULL)
                wheel = Path(tmp) / name
                if result.returncode == 0 and wheel.is_file() and wheel.stat().st_size == row['size'] and setup.sha(wheel) == row['sha256']:
                    shutil.move(wheel, directory / name)
        if not (directory / name).exists():
            setup.download(row['url'], directory / name, row['sha256'], row['size'])
        print('Verified', name, flush=True)

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(download, wheels.items()))


if __name__ == '__main__':
    fetch(Path(sys.argv[1]))
