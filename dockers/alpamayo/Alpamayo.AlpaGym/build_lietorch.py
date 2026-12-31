"""Build NuRec's patched LieTorch on the M890 SDK in a fresh Docker stage."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import setup_image as setup

SOURCES = {
    'lie': ('princeton-vl/lietorch', 'e7df86554156b36846008d8ddbcc4d8521a16554',
            '856ff3792a4d4b5343ad642fd699a077a556758526d9b231616fc277b170c847'),
    'eigen': ('eigenteam/eigen-git-mirror', '824272cde8ca2541e8b67b0887f5ded92b128d1f',
              'dd23219e18ab323ce488b9020eca802ebaf8c4c1777d74fbe44e36ae192f53f8'),
}
PATCH_SHA = '7c0c666b5132f12c4268b0c343dab74cd2a3723f331d59851f0fa08b67f7f34b'


def build(work):
    deps = setup.RECIPE / 'workspace/sources/nurec/deps/custom_wheels/lietorch'
    patch = deps / 'lietorch-pytorch-cuda-stream.patch'
    changes = (deps / 'NUREC_CHANGES.txt').read_text()
    if setup.sha(patch) != PATCH_SHA or any(rev not in changes for _, rev, _ in SOURCES.values()):
        raise ValueError('NuRec LieTorch inputs changed')
    source = work / 'lie'
    for key, (repo, rev, digest) in SOURCES.items():
        archive = work / (key + '.tar.gz')
        dest = source if key == 'lie' else source / 'eigen'
        dest.mkdir(exist_ok=True)
        subprocess.run(['curl', '-fsSL', '--retry', '3', '--max-time', '300',
                        f'https://codeload.github.com/{repo}/tar.gz/{rev}', '-o', archive], check=True)
        if setup.sha(archive) != digest:
            raise ValueError(f'Unexpected {key} archive')
        subprocess.run(['tar', '-xzf', archive, '--strip-components=1', '-C', dest], check=True)
    subprocess.run(['git', 'apply', patch], cwd=source, check=True)
    sdk = '/usr/local/PPU_SDK/CUDA_SDK'
    env = dict(os.environ, CUDA_HOME=sdk, PATH=sdk+'/bin:'+os.environ['PATH'],
               TORCH_CUDA_ARCH_LIST='8.9', MAX_JOBS='2')
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps',
                    '--no-cache-dir', '--no-build-isolation', '--target', '/opt/nurec-python', '.'],
                   cwd=source, env=env, check=True)


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as tmp:
        build(Path(tmp))
