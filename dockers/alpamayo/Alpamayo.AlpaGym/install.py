"""Build the simulator and Flow-GRPO environments separately from the NuRec Python stack."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path('/opt/alpagym')
SRC = ROOT / 'sources'
PROTO = SRC / 'alpasim_source/src/grpc'


def run(*args, **kwargs):
    subprocess.run(list(map(str, args)), check=True, **kwargs)


def checkout():
    lock = json.loads((ROOT / 'runtime.lock.json').read_text())
    for name, spec in lock['repos'].items():
        dst = SRC / name
        dst.mkdir(parents=True)
        run('git', 'init', '-q', dst)
        run('git', '-C', dst, 'remote', 'add', 'origin', spec['url'])
        for i in range(3):
            try:
                run('git', '-C', dst, 'fetch', '--quiet', '--depth=1', 'origin', spec['commit'], timeout=600)
                break
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                if i == 2:
                    raise
        run('git', '-C', dst, 'checkout', '-q', '--detach', 'FETCH_HEAD')
        revision = subprocess.check_output(['git', '-C', dst, 'rev-parse', 'HEAD'], text=True).strip()
        if revision != spec['commit']:
            raise ValueError(name)
        if 'patch' in spec:
            patch = ROOT / 'patches' / spec['patch']
            if hashlib.sha256(patch.read_bytes()).hexdigest() != spec['patch_sha256']:
                raise ValueError(patch)
            run('git', 'apply', '--check', patch, cwd=dst)
            run('git', 'apply', patch, cwd=dst)
        print('Verified', name, revision)


def environment(name):
    venv = ROOT / name
    run(sys.executable, '-m', 'venv', '--system-site-packages', venv)
    python = venv / 'bin/python'
    env = dict(os.environ, PATH=str(venv / 'bin') + ':' + os.environ['PATH'])
    run(python, '-m', 'pip', 'install', '--no-cache-dir', '--ignore-installed',
        '--no-deps', '-r', ROOT / (name + '.txt'), env=env)


def packages():
    # Generate stubs in a separate environment. Keep both services on the same bindings.
    tools = Path('/tmp/protoc')
    run(sys.executable, '-m', 'venv', tools)
    run(tools / 'bin/python', '-m', 'pip', 'install', '--no-cache-dir',
        'grpcio-tools==1.62.3', 'protobuf==4.25.8', 'setuptools==75.8.0')
    protos = sorted(PROTO.glob('alpasim_grpc/**/*.proto'))
    if not protos:
        raise RuntimeError('Missing AlpaSim protocols')
    run(tools / 'bin/python', '-m', 'grpc_tools.protoc', '-I.', '--python_out=.',
        '--grpc_python_out=.', '--pyi_out=.', *(p.relative_to(PROTO) for p in protos), cwd=PROTO)
    for p in protos:
        if not p.with_name(p.stem + '_pb2_grpc.py').exists():
            raise RuntimeError(p)
    # Skip the upstream hatch hook which would regenerate these using a different protoc.
    project = PROTO / 'pyproject.toml'
    text = project.read_text()
    old = 'requires = [ "hatchling>=1.26", "grpcio-tools", "protobuf>=4.0.0,<5.0.0", "setuptools<82" ]\nbuild-backend = "hatchling.build"'
    if text.count(old) != 1:
        raise RuntimeError('Unexpected AlpaSim gRPC build backend')
    text = text.replace(old, 'requires = ["setuptools>=64"]\nbuild-backend = "setuptools.build_meta"')
    project.write_text(text + '\n[tool.setuptools.packages.find]\nwhere = ["."]\ninclude = ["alpasim_grpc*", "scripts*"]\n')
    for name in ('sim', 'rl'):
        venv = ROOT / name
        env = dict(os.environ, PATH=str(venv / 'bin') + ':' + os.environ['PATH'])
        pip = [venv / 'bin/python', '-m', 'pip', 'install', '--no-deps', '--no-build-isolation', '--no-cache-dir']
        sim = SRC / 'alpasim_source/src'
        if name == 'sim':
            run(*pip, sim / 'utils_rs', env=dict(env, CARGO_BUILD_JOBS='3', MATURIN_PEP517_ARGS='--locked'))
            run(*pip, SRC / 'trajdata', env=env)
        pkgs = ['grpc'] if name == 'rl' else [
            'grpc', 'utils', 'physics', 'controller', 'driver', 'runtime', 'eval', 'trafficsim', 'plugins', 'wizard']
        for pkg in pkgs:
            run(*pip, '--no-index', '-e', sim / pkg, env=env)
        if name == 'rl':
            for pkg in ('host', 'plugins', 'alpasim_configs', 'runtime'):
                run(*pip, '--no-index', '-e', SRC / 'alpagym_source/packages' / pkg, env=env)
        paths = [SRC / 'cosmos_rl_source', SRC / 'alpamayo15_source/src', SRC / 'alpamayo_recipes/recipes']
        (venv / 'lib/python3.12/site-packages/recipe_sources.pth').write_text('\n'.join(map(str, paths)) + '\n')
        run(venv / 'bin/python', '-c', 'import alpasim_grpc.v0.sensorsim_pb2_grpc', env=env)


if __name__ == '__main__':
    {'checkout': checkout, 'sim': lambda: environment('sim'), 'rl': lambda: environment('rl'),
     'packages': packages}[sys.argv[1]]()
