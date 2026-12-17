#!/usr/bin/env python3
"""Fresh device-free builds for the M890 renderer dependencies."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tarfile

import build_native as native
import setup_image as setup

TCNN = '3daa6e5b8b8e0fa17971a1a20acfbb3754494b38'
HEADERS = {
    'glm': ('g-truc/glm', '2d4c4b4dd31fde06cfffad7915c2b3006402322f'),
    'cccl': ('NVIDIA/cccl', 'a5630ac57111e1aaef8cfe0069ede566c3d15f60'),
}
PATCHES = {
    'gsplat': '2062b24ebb86edf7ffbfb3c29d4951b26d65583a41f14842451c93c5b6399a62',
    'tinycudann': '0d8f3006e8d886328e9edc73b4d8188e98118b5bcb6295fcf497e393a8061d7e',
}


def patch_source(name, source, env, log):
    patch = setup.RECIPE / 'dockers/patches' / f'alpagym-{name}.patch'
    if setup.sha(patch) != PATCHES[name]:
        raise RuntimeError(f'Unexpected {name} patch')
    native.execute(['git', 'apply', '--check', patch], env, log, source)
    native.execute(['git', 'apply', patch], env, log, source)


def tinycudann(work, env, log, lock, report):
    source = work / 'tinycudann'
    report.update(required_revision=lock['native_source_requirements']['tiny-cuda-nn'],
                  revision=TCNN, official_pin_reproduced=False)
    url = 'https://github.com/NVlabs/tiny-cuda-nn.git'
    native.execute(['git', 'init', source], env, log)
    git = ['git', '-C', str(source)]
    native.execute(git + ['fetch', '--depth=1', url, TCNN], env, log)
    native.execute(git + ['checkout', '--detach', 'FETCH_HEAD'], env, log)
    if subprocess.check_output(git + ['rev-parse', 'HEAD'], env=env, text=True).strip() != TCNN:
        raise RuntimeError('Unexpected tiny-cuda-nn revision')
    native.execute(git + ['submodule', 'update', '--init', '--depth=1', '--jobs=3'], env, log)
    mods = subprocess.check_output(git + ['submodule', 'status'], env=env, text=True).splitlines()
    if len(mods) != 3 or any(not row.startswith(' ') for row in mods):
        raise RuntimeError('tiny-cuda-nn gitlinks differ or are missing')
    report['gitlinks'] = {r.split()[1]: r.split()[0] for r in mods}
    patch_source('tinycudann', source, env, log)
    native.execute([sys.executable, '-m', 'pip', 'install', '--no-build-isolation', '--no-deps',
                    '--no-cache-dir', '--target', work / 'install', source / 'bindings/torch'],
                   dict(env, TCNN_CUDA_ARCHITECTURES='89'), log)
    return 'tinycudann_bindings/_89_C*.so'


def extract_gsplat(archive, source, revision):
    prefix = f'gsplat-{revision}-{revision}'
    with tarfile.open(archive, 'r:gz') as package:
        members = package.getmembers()
        if not members or any(m.name.split('/')[0] != prefix or '..' in Path(m.name).parts
                              or not (m.isdir() or m.isfile()) for m in members):
            raise ValueError('Unexpected gsplat source tree')
        package.extractall(source.parent, members=members, filter='data')
    (source.parent / prefix).rename(source)


def gsplat(work, env, log, lock, report):
    registry = lock['source_registry']
    arch = registry['archives']['gsplat']
    layer = arch['layer']
    registry = dict(registry, archives={'gsplat': arch}, layers={layer: registry['layers'][layer]})
    report['revision'] = lock['native_source_requirements']['gsplat']
    report['sources'] = setup.fetch_registry_sources({'source_registry': registry}, work)
    source = work / 'gsplat'
    extract_gsplat(work / 'gsplat.tar.gz', source, report['revision'])
    patch_source('gsplat', source, env, log)
    report['headers'] = {}
    for name, (repo, commit) in HEADERS.items():
        row = {'url': f'https://github.com/{repo}.git', 'commit': commit}
        report['headers'][name] = native.fetch_repo(name, row, work, env, log)
    flags = ' '.join(f'-I{work}/cccl/{inc}' for inc in ('cub', 'libcudacxx/include', 'thrust'))
    flags += ' -DGSPLAT_PPU_TAGGED_BWD_OVERLOAD=1'
    build = work / 'build'
    cuda = env['CUDA_HOME']
    native.execute(['cmake', '-S', source, '-B', build, '-G', 'Ninja',
        '-DCMAKE_BUILD_TYPE=Release', '-DCMAKE_CUDA_ARCHITECTURES=89-real',
        f'-DCMAKE_CUDA_COMPILER={cuda}/bin/nvcc', f'-DCUDAToolkit_ROOT={cuda}',
        f'-DPython_EXECUTABLE={sys.executable}', f'-DCPM_glm_SOURCE={work}/glm',
        f'-DCPM_cccl_SOURCE={work}/cccl', '-DGSPLAT_BUILD_TESTS=OFF',
        '-DGSPLAT_KERNEL_FAMILIES=3DGS,3DGUT,RELOC', '-DGSPLAT_NUM_CHANNELS=1,3,4',
        '-DGSPLAT_PPU_FIXED_CARVEOUT=ON', f'-DCMAKE_CXX_FLAGS={flags}',
        f'-DCMAKE_CUDA_FLAGS={flags}', f'-DCMAKE_INSTALL_PREFIX={work}/install'], env, log)
    native.execute(['cmake', '--build', build, '--parallel', env['MAX_JOBS']], env, log)
    native.execute(['cmake', '--install', build], env, log)
    return 'gsplat/csrc*.so'


def build(work, name, jobs):
    work = native.checked_workspace(work)
    if not work.is_relative_to(setup.RECIPE / 'workspace') or any(c.isspace() for c in str(work)):
        raise ValueError('Use a fresh directory below workspace without whitespace')
    work.mkdir(parents=True)
    for folder in ('home', 'cache', 'tmp', 'guard'):
        (work / folder).mkdir()
    log = work / 'build.log'
    env = native.build_env(work, '8.9', jobs)
    cuda = '/usr/local/PPU_SDK/CUDA_SDK'
    env.update(CUDA_HOME=cuda, PATH=cuda + '/bin:' + env['PATH'])
    report = dict(component=name, component_build_complete=False, runtime_ready=False,
                  device_execution_verified=False, patch_sha256=PATCHES[name],
                  source_lock_sha256=setup.sha(setup.LOCK_PATH), builder_sha256=setup.sha(Path(__file__)))
    try:
        lock = json.loads(setup.LOCK_PATH.read_text())
        native.execute([sys.executable, '-c', 'import torch,sys; assert sys.version_info[:2]==(3,12); '
                        'assert torch.version.cuda=="13.0" and torch.__version__.split("+")[0]=="2.10.0"'], env, log)
        pattern = {'gsplat': gsplat, 'tinycudann': tinycudann}[name](work, env, log, lock, report)
        install = work / 'install'
        files = list(install.glob(pattern))
        if len(files) != 1 or not files[0].stat().st_size:
            raise RuntimeError(f'Expected exactly one freshly built {pattern}')
        (work / 'guard/sitecustomize.py').write_text(native.GUARD)
        check = 'import ctypes, torch, sys; ctypes.CDLL(sys.argv[1])'
        native.execute([sys.executable, '-c', check, files[0]],
                       dict(env, PYTHONPATH=str(work / 'guard')), log, work)
        report['libraries'] = {str(p.relative_to(install)): setup.sha(p) for p in install.rglob('*.so')}
        report['component_build_complete'] = True
    except Exception as error:
        report['error'] = str(error)
        raise
    finally:
        (work / 'm890-build.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('component', choices=PATCHES)
    parser.add_argument('--work-dir', required=True, type=Path)
    parser.add_argument('--jobs', type=int, choices=range(1, 9), default=2)
    args = parser.parse_args()
    build(args.work_dir, args.component, args.jobs)
