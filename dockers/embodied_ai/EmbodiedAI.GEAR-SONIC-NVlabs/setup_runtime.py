#!/usr/bin/env python3
"""Fresh acquisition, source build and assembly; never use a reference runtime."""
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
IMAGE = HERE.parent
SDK = Path('/usr/local/PPU_SDK/CUDA_SDK')
ARTIFACT_ROOTS = ('runtime/staging', 'runtime/urdf', 'runtime/compat', 'runtime/sources',
                  'runtime/python310', 'runtime/venv310', 'runtime/build/warp/warp',
                  'runtime/build/usd/release', 'runtime/environment.json', 'runtime/assembly.json',
                  'runtime/omni-build.json', 'runtime/sources.json', 'runtime/download-sha256.json',
                  'runtime/wheel-sha256.json', 'runtime/torch-retarget.json', 'runtime/torch-verneed.json',
                  'runtime/torchvision-retarget.json', 'runtime/torchvision-verneed.json')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def exclusive_json(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write('\n')


def run(*args, cwd=None, env=None):
    command = [str(a) for a in args]
    print('+ ' + shlex.join(command), flush=True)
    subprocess.run(command, cwd=cwd, env=env, check=True)


def one(paths, label):
    paths = sorted(set(Path(p).resolve() for p in paths if Path(p).exists()))
    if len(paths) != 1:
        raise RuntimeError(f'Expected exactly one {label}; found {paths}')
    return paths[0]


def real_directory(value, parent=None, exists=True):
    path = Path(value)
    if (not path.is_absolute() or path == Path('/') or any(c.isspace() for c in str(path))
            or path.resolve() != path or (exists and not path.is_dir())):
        raise RuntimeError(f'Use an absolute real directory without whitespace: {path}')
    if parent and not path.is_relative_to(parent):
        raise RuntimeError(f'Directory must be below {parent}: {path}')
    return path


def converter_library_dir(site):
    # Resolve the native dependency without starting the Kit asset importer UI.
    return one((site / 'isaacsim/extscache').glob(
        'omni.kit.asset_converter-*/asset_converter_native_bindings/libs/libomniverse_asset_converter.so'
    ), 'Isaac Sim asset converter library').parent


def runtime_manifest(root):
    """Hash the complete executable closure, including workspace-local link targets."""
    files, links, seen = {}, {}, set()
    pending = [root / name for name in ARTIFACT_ROOTS]
    while pending:
        path = pending.pop()
        if path.name in ('.git', '__pycache__'):
            continue
        if path.is_symlink():
            links[str(path.relative_to(root))] = os.readlink(path)
        target = path.resolve(strict=True)
        if not target.is_relative_to(root):
            raise RuntimeError(f'Runtime input escapes the fresh workspace: {path}')
        if target in seen:
            continue
        seen.add(target)
        if target.is_dir():
            pending.extend(sorted(target.iterdir()))
        elif target.is_file():
            files[str(target.relative_to(root))] = digest(target)
        else:
            raise RuntimeError(f'Unsupported runtime artifact: {path}')
    return files, links


def bootstrap_python(work, sources, env):
    """Use the interpreter installed by the pinned PhysX Packman launcher."""
    packman = sources / 'PhysX/omni/tools/packman/packman'
    # The launcher downloads its own Python from the NVIDIA bootstrap service.
    # The regular Packman package registry may not carry that same build.
    clean = {k: v for k, v in env.items() if k not in ('PM_PYTHON_EXT', 'PM_MODULE_DIR_EXT')}
    run('bash', packman, '--help', env=clean)
    package = work / 'packman/python/3.10.18-nv1-linux-x86_64'
    if not (package / 'python').resolve(strict=True).is_relative_to(work.resolve()):
        raise RuntimeError('Packman interpreter escapes the new workspace')
    link = work / 'python310'
    link.symlink_to(package.relative_to(work), target_is_directory=True)
    py = link / 'python'
    run(py, '-c', 'import sys; assert sys.version_info[:3] == (3, 10, 18)', env=clean)
    return py


def main():
    root = real_directory(os.environ['ROOT'])
    if os.environ.get('ACCEPT_ISAAC_EULA') != 'yes':
        raise RuntimeError('Read the NVIDIA Isaac Sim/Kit terms and explicitly set ACCEPT_ISAAC_EULA=yes')
    if not (SDK / 'bin/nvcc').is_file():
        raise RuntimeError('The selected base image must supply the PPU CUDA SDK/compiler')
    if (root / 'setup-status.json').exists() or (root / 'setup-status.json').is_symlink():
        raise RuntimeError('Existing setup receipt; use a new workspace')
    work = root / 'runtime'
    work.mkdir()  # A failed build remains evidence; a retry needs a new ROOT.
    home = work / 'home'
    home.mkdir()
    clean_env = {k: v for k, v in os.environ.items() if not k.startswith('PIP_')}
    env = {**clean_env, 'PIP_CONFIG_FILE': '/dev/null', 'PIP_DISABLE_PIP_VERSION_CHECK': '1',
           'HOME': str(home), 'PM_PACKAGES_ROOT': str(work / 'packman'),
           'PYTHONNOUSERSITE': '1', 'PYTHONPATH': '', 'PYTHONDONTWRITEBYTECODE': '1',
           'OMNI_KIT_ACCEPT_EULA': 'yes', 'OMNI_KIT_ALLOW_ROOT': '1'}
    sources = work / 'sources'
    sources.mkdir()
    lock = json.loads((HERE / 'source-lock.json').read_text())
    for name, spec in lock['sources'].items():
        src = IMAGE / 'sources' / name
        head = subprocess.check_output(['git', '-C', str(src), 'rev-parse', 'HEAD'], text=True).strip()
        if head != spec['commit']:
            raise RuntimeError(f'Source pin mismatch: {name}')
        shutil.copytree(src, sources / name, symlinks=True)
        patch_names = {'PhysX': 'physx1073', 'warp': 'warp150', 'gr00t_wbc': 'wbc'}
        patch = IMAGE / 'patches' / f'{lock["recipe"]}.{patch_names[name]}.patch' if name in patch_names else None
        if patch:
            run('git', '-C', sources / name, 'apply', '--reverse', patch, env=env)
        manifest = json.loads((IMAGE / 'sources' / f'{name}.tree-sha256.json').read_text())
        for relative, expected in manifest.items():
            path = sources / name / relative
            if not path.resolve().is_relative_to(sources / name):
                raise RuntimeError(f'Source path escapes checkout: {name}/{relative}')
            actual = hashlib.sha256(os.readlink(path).encode()).hexdigest() if path.is_symlink() else digest(path)
            if actual != expected:
                raise RuntimeError(f'Source manifest mismatch: {name}/{relative}')
        if patch:
            run('git', '-C', sources / name, 'apply', patch, env=env)
    exclusive_json(work / 'sources.json', lock['sources'])

    py = bootstrap_python(work, sources, env)
    venv = work / 'venv310'
    run(py, '-m', 'venv', venv, env=env)
    python = venv / 'bin/python'
    env.update(VIRTUAL_ENV=str(venv), PATH=f'{venv}/bin:' + os.environ['PATH'])
    downloads = work / 'downloads'
    wheels = work / 'wheels'
    downloads.mkdir()
    wheels.mkdir()
    requirements = IMAGE / 'requirements.txt'
    # Source-owned packages are built separately. No pip resolver may silently
    # fetch NVIDIA CUDA runtime wheels or replace the PPU Torch distribution.
    lines = [line for line in requirements.read_text().splitlines()
             if line.strip() and not line.startswith('#')
             and not line.startswith(('smpl_sim ', 'smplx ', 'warp-lang=='))]
    acquisition = work / 'acquisition.txt'
    acquisition.write_text('\n'.join(lines) + '\n')
    run(python, '-m', 'pip', 'download', '--no-cache-dir', '--no-deps',
        '--index-url', 'https://pypi.org/simple', '--extra-index-url', 'https://pypi.nvidia.com', '-r', acquisition, '-d', downloads, env=env)
    exclusive_json(work / 'download-sha256.json', {p.name: digest(p) for p in sorted(downloads.iterdir())})
    # Build tools must be local before building source distributions offline.
    tools = [p for p in downloads.iterdir() if p.suffix == '.whl'
             and p.name.lower().startswith(('setuptools-', 'wheel-', 'numpy-', 'packaging-'))]
    run(python, '-m', 'pip', 'install', '--no-index', '--no-deps', *tools, env=env)
    run(python, '-m', 'pip', 'wheel', '--no-index', '--no-deps', '--no-build-isolation',
        '--find-links', downloads, '--wheel-dir', wheels, *sorted(downloads.iterdir()), env=env)
    run(python, '-m', 'pip', 'install', '--no-index', '--no-deps', *sorted(wheels.glob('*.whl')), env=env)
    for name in ('SMPLSim', 'smplx'):
        run(python, '-m', 'pip', 'wheel', '--no-index', '--no-deps', '--no-build-isolation',
            '--wheel-dir', wheels, sources / name, env=env)
    for prefix in ('smpl_sim-', 'smplx-'):
        run(python, '-m', 'pip', 'install', '--no-index', '--no-deps',
            one(wheels.glob(prefix + '*.whl'), prefix), env=env)
    for name in ('isaaclab', 'isaaclab_assets', 'isaaclab_tasks', 'isaaclab_rl'):
        run(python, '-m', 'pip', 'install', '--no-index', '--no-deps', '--no-build-isolation',
            '-e', sources / 'IsaacLab/source' / name, env=env)
    exclusive_json(work / 'wheel-sha256.json', {p.name: digest(p) for p in sorted(wheels.glob('*.whl'))})
    site = venv / 'lib/python3.10/site-packages'
    # Retarget only this fresh wheel installation, never SDK/system libraries.
    for package, libdir in (('torch', site / 'torch/lib'), ('torchvision', site / 'torchvision')):
        run(python, HERE / 'retarget_cuda13.py', libdir, '--output', work / f'{package}-retarget.json', env=env)
        run(python, HERE / 'patch_verneed.py', libdir, '--output', work / f'{package}-verneed.json', env=env)
    build = work / 'build'
    build_env = {**env, 'SOURCE_ROOT': str(sources), 'BUILD_ROOT': str(build), 'PY310': str(python)}
    run('bash', HERE / 'build_sources.sh', env=build_env)
    run(python, '-m', 'pip', 'install', '--no-index', '--no-deps', '--no-build-isolation',
        '-e', build / 'warp', env=env)
    run(python, '-m', 'pip', 'check', env=env)
    run(python, HERE / 'build_omni.py', '--work', work, env=env)
    run(python, HERE / 'assemble_runtime.py', '--work', work, env=env)
    compat = work / 'compat'
    compat.mkdir()
    run('gcc', '-shared', '-fPIC', '-O2', HERE / 'gpa_fix.c', '-ldl', '-o', compat / 'libgpa_fix.so', env=env)
    run('gcc', '-shared', '-fPIC', '-O2', HERE / 'cuda_alias_shim.c', '-L' + str(SDK / 'lib64'),
        '-lcudart', '-Wl,--version-script=' + str(HERE / 'cuda_alias_shim.map'),
        '-o', compat / 'libcuda_alias_shim.so', env=env)
    usd = one((site / 'isaacsim/extscache').glob('omni.usd.libs-*/bin'), 'host USD library directory')
    environment = {
        'VIRTUAL_ENV': str(venv), 'WBC_REPO': str(sources / 'gr00t_wbc'),
        'PHYSX_STAGING': str(work / 'staging'), 'URDF_EXTS': str(work / 'urdf'),
        'EXP_PATH': str(sources / 'IsaacLab/apps/isaacsim_4_5'),
        'PYTHONPATH': str(HERE) + ':' + str(sources / 'gr00t_wbc'),
        'PYTHONNOUSERSITE': '1', 'PYTHONDONTWRITEBYTECODE': '1', 'WANDB_MODE': 'disabled',
        'HOME': str(home), 'OMNI_KIT_ALLOW_ROOT': '1', 'OMNI_KIT_ACCEPT_EULA': 'yes',
        'PATH': str(venv / 'bin') + ':' + env['PATH'],
        'LD_PRELOAD': f'{compat}/libgpa_fix.so:{compat}/libcuda_alias_shim.so',
        'LD_LIBRARY_PATH': ':'.join(map(str, [converter_library_dir(site),
            work / 'staging/omni.physx.foundation/bin',
            work / 'staging/omni.usd.schema.physx/bin', build / 'usd/release/lib', usd,
            SDK / 'lib64', SDK / 'extras/CUPTI/lib64']))}
    exclusive_json(work / 'environment.json', environment)
    artifacts, links = runtime_manifest(root)
    payload_hashes = {p.name: digest(p) for p in HERE.iterdir() if p.is_file()}
    exclusive_json(root / 'setup-status.json', {
        'schema_version': 2, 'recipe': lock['recipe'], 'ready': True,
        'source_lock_sha256': digest(HERE / 'source-lock.json'), 'driver_sha256': payload_hashes,
        'symlinks': links,
        'dependency_identity_scope': 'Downloaded packages use first-acquisition hashes; not a published all-wheel lock',
        'fresh_build_verified': True, 'training_verified': False,
        'scope': 'Source build and structural assembly only; no Kit load or training acceptance',
        'files': artifacts})
    print('SETUP_BUILD_AND_ASSEMBLY_COMPLETE: training and native shutdown remain unverified', flush=True)


if __name__ == '__main__':
    main()
