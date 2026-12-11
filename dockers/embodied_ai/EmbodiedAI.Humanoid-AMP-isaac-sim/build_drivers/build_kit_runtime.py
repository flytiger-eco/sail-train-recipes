#!/usr/bin/env python3
"""Configure/build Kit runtime in an isolated tree without installing or overwriting active plugins."""
import argparse
import hashlib
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import shutil
import tomllib
import xml.etree.ElementTree as ET

from run_cuda_runtime import execute

BASE = Path(__file__).resolve().parent
SOURCE = BASE / 'PhysX-5.9.1'
DEPS = BASE / 'kit_target_deps'
BUILD = BASE / 'build_kit01'
CUDA = Path('/usr/local/PPU_SDK/CUDA_SDK')


def stage_runtime(out, env, rep):
    """Stage isolated candidate extensions using the official runtime CMake layout; do not start Kit or change active environments."""
    runtime = SOURCE / 'omni/ovruntime'
    ext_source = SOURCE / 'omni/ovexts/extensions/runtime/source'
    schema = DEPS / 'usd_ext_physics/release'
    binary_root = BUILD / 'release'
    layout = {
        'omni.convexdecomposition': ('omni/convexdecomposition', '_convexdecomposition'),
        'omni.usdphysics': ('omni/usdphysics', '_usdphysics'),
        'omni.physx': ('omni/physx', '_physx'),
        'omni.physx.cooking': ('omni/physxcooking', '_physxCooking'),
        'omni.physx.fabric': ('omni/physxfabric', '_physxFabric'),
        'omni.physics.tensors': ('omni/physics/tensors', '_physicsTensors'),
        'omni.physx.gpu': (None, None),
        'omni.physx.tensors': (None, None),
    }
    required = [binary_root / f'lib{name}.plugin.so' for name in layout]
    required += [binary_root / (binding + '.so') for _, binding in layout.values() if binding]
    required += [binary_root / name for name in ('libPhysXGpu_64.so', 'libPVDRuntime_64.so')]
    required += [schema / 'lib' / name for name in ('libphysxSchema.so', 'libphysicsSchemaTools.so')]
    missing = [str(p) for p in required if not p.is_file()]
    rep['missing_artifacts'] = missing
    if missing:
        raise RuntimeError('Incomplete runtime artifacts: ' + ', '.join(missing))
    rep['artifacts'] = []
    audit = out / 'link_audit'
    audit.mkdir()
    for path in required:
        row = {'path': str(path), 'bytes': path.stat().st_size}
        with path.open('rb') as stream:
            row['sha256'] = hashlib.file_digest(stream, 'sha256').hexdigest()
        row['readelf_rc'] = execute(['readelf', '-d', str(path)], audit / (path.name + '.dynamic'), env, 30)
        row['ldd_rc'] = execute(['ldd', '-r', str(path)], audit / (path.name + '.ldd'), env, 30)
        log = (audit / (path.name + '.ldd')).read_text(errors='replace')
        row['link_errors'] = [line for line in log.splitlines()
                              if 'not found' in line or 'undefined symbol' in line]
        row['link_resolved'] = row['readelf_rc'] == 0 and row['ldd_rc'] == 0 and not row['link_errors']
        rep['artifacts'].append(row)
    rep['link_audit_pass'] = all(row['link_resolved'] for row in rep['artifacts'])
    rep['extensions'] = {}
    exts = out / 'exts'
    exts.mkdir()

    def copy_file(source, dest):
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dest)

    def copy_tree(source, dest):
        shutil.copytree(source, dest, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))

    def static_content(name):
        src, dst = ext_source / name, exts / name
        dst.mkdir()
        # Preserve official configuration and versions; do not remove dependencies to conceal missing artifacts.
        copy_tree(src / 'config', dst / 'config')
        for folder in ('data', 'docs'):
            if (src / folder).is_dir():
                (dst / folder).symlink_to(src / folder, target_is_directory=True)
        config = tomllib.loads((dst / 'config/extension.toml').read_text())
        if config['package']['version'] != '110.3.2':
            raise RuntimeError('Extension version does not match the expected source: ' + name)
        rep['extensions'][name] = {'version': config['package']['version'],
                                   'dependencies': config.get('dependencies', {})}
        return dst

    for name, (namespace, binding) in layout.items():
        dst = static_content(name)
        copy_file(binary_root / f'lib{name}.plugin.so', dst / 'bin' / f'lib{name}.plugin.so')
        if namespace:
            copy_tree(runtime / 'source' / name / 'python', dst / namespace)
            copy_file(binary_root / (binding + '.so'), dst / namespace / 'bindings' / (binding + '.so'))
            if name in ('omni.physx', 'omni.physx.cooking', 'omni.physx.fabric'):
                copy_tree(runtime / 'source/common/python/ifacecache', dst / namespace / 'ifacecache')
    for name in ('libPhysXGpu_64.so', 'libPVDRuntime_64.so'):
        copy_file(binary_root / name, exts / 'omni.physx.gpu/bin' / name)
    copy_file(binary_root / 'libPVDRuntime_64.so', exts / 'omni.physx/bin/libPVDRuntime_64.so')
    dst = static_content('omni.usd.schema.physx')
    copy_tree(ext_source / 'omni.usd.schema.physx/python', dst / 'usd/schema/physx')
    for module in ('PhysxSchema', 'PhysicsSchemaTools'):
        copy_tree(schema / 'lib/python' / module, dst / 'pxr' / module)
    for plugin in ('PhysxSchema', 'PhysxSchemaAddition', 'OmniUsdPhysicsDeformableSchema'):
        copy_tree(schema / 'share/usd/plugins' / plugin / 'resources', dst / 'plugins' / plugin / 'resources')
    for name in ('libphysxSchema.so', 'libphysicsSchemaTools.so'):
        copy_file(schema / 'lib' / name, dst / 'bin' / name)
    rep['external_extension_dependencies'] = sorted({
        dep for ext in rep['extensions'].values() for dep in ext['dependencies']
        if dep not in rep['extensions']})
    rep['dependency_manifests'] = {}
    for label, manifest in [('build', BASE / 'kit_build_deps.packman.xml'),
                            ('kit', DEPS / 'kit_sdk_release/dev/all-deps.packman.xml')]:
        rep['dependency_manifests'][label] = {
            dep.get('name'): dict(dep.find('package').attrib)
            for dep in ET.parse(manifest).getroot().findall('dependency')
            if dep.find('package') is not None}
        copy_file(manifest, out / (label + '_deps.packman.xml'))
    rep['dependency_version_differences'] = {
        name: {'build': package, 'kit': rep['dependency_manifests']['kit'][name]}
        for name, package in rep['dependency_manifests']['build'].items()
        if name in rep['dependency_manifests']['kit'] and package != rep['dependency_manifests']['kit'][name]}
    execute(['git', '-C', str(SOURCE), 'diff', '--'], out / 'source.patch', env, 30)
    rep.update(stage_complete=True, extension_root=str(exts),
               dependency_closure_verified=False, kit_abi_verified=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('configure', 'build', 'kernels', 'test-kernels', 'stage'))
    parser.add_argument('--target', nargs='+', default=['OvruntimePhysXTensors'])
    parser.add_argument('--kernel-object', type=Path)
    parser.add_argument('--gpu', type=int, default=7)
    args = parser.parse_args()
    out = BASE / 'runs' / ('kitbuild_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    out.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    for key in ('HOME', 'TMPDIR', 'XDG_CACHE_HOME'):
        path = out / key.lower()
        path.mkdir()
        env[key] = str(path)
    env['CPATH'] = str(BASE / 'sysroot/usr/include') + ':' + env.get('CPATH', '')
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    options = {
        'CMAKE_BUILD_TYPE': 'Release',
        'CMAKE_CUDA_COMPILER': CUDA / 'bin/nvcc',
        'CMAKE_CUDA_ARCHITECTURES': '89',
        'CMAKE_EXPORT_COMPILE_COMMANDS': 'ON',
        'CMAKE_INSTALL_PREFIX': BASE / 'kit_install',
        'OVRUNTIME_TARGET_DEPS': DEPS,
        'OVRUNTIME_KIT_SDK_DIR': DEPS / 'kit_sdk_release',
        'OVRUNTIME_DEPS_DIR': SOURCE / 'omni/ovruntime/_build/target-deps/ovruntime_deps_release',
        'CARB_SDK_DIR': DEPS / 'carb_sdk_plugins',
        'USD_DIR': DEPS / 'usd',
        'USD_EXT_PHYSICS_DIR': DEPS / 'usd_ext_physics/release',
        'CUDA_DIR': CUDA,
        'PYTHON_DIR': DEPS / 'python',
        'PYBIND11_DIR': DEPS / 'pybind11',
        'OVRUNTIME_ENABLE_TESTS': 'OFF',
        'OVRUNTIME_ENABLE_PYTHON_BINDINGS': 'ON',
        'OVRUNTIME_DEV_PHYSX': 'ON',
        'PHYSX_ROOT_DIR': SOURCE / 'physx',
        'PX_OUTPUT_LIB_DIR': BUILD,
        'PX_OUTPUT_BIN_DIR': BUILD,
    }
    if args.action == 'configure':
        command = ['cmake', '-S', str(SOURCE / 'omni/ovruntime'), '-B', str(BUILD)]
        command += [f'-D{k}={v}' for k, v in options.items()]
    elif args.action in ('kernels', 'test-kernels'):
        runtime = SOURCE / 'omni/ovruntime'
        includes = [DEPS / 'carb_sdk_plugins/include', SOURCE / 'physx/include',
                    runtime / 'include', runtime / 'include/private',
                    runtime / 'source/common/include']
        command = [str(CUDA / 'bin/nvcc'), '-dc', '-std=c++17', '-O2', '-arch=sm_89',
                   '-DNDEBUG', '-DPX_PHYSX_STATIC_LIB', '-Xcompiler=-fPIC',
                   *['-I' + str(p) for p in includes],
                   str(runtime / 'source/omni.physx.tensors/plugins/gpu/CudaKernels.cu'),
                   '-o', str(out / 'CudaKernels.o')]
        if args.action == 'test-kernels':
            if not args.kernel_object or not args.kernel_object.is_file():
                parser.error('test-kernels requires --kernel-object to point to a compiled original object')
            command = [str(CUDA / 'bin/nvcc'), '-std=c++17', '-O2', '-arch=sm_89',
                       '--cudart=static', '-DNDEBUG', '-DPX_PHYSX_STATIC_LIB',
                       *['-I' + str(p) for p in includes],
                       '-I' + str(runtime / 'source/omni.physx.tensors/plugins/gpu'),
                       str(BASE / 'probe_tensor_kernels.cu'), str(args.kernel_object),
                       '-L' + str(CUDA / 'lib64'), '-lcuda',
                       '-Xlinker=-rpath,' + str(CUDA / 'lib64'), '-o', str(out / 'probe')]
            env.update(CUDA_VISIBLE_DEVICES=str(args.gpu), OMP_NUM_THREADS='2',
                       CUDA_CACHE_PATH=str(out / 'cuda_cache'),
                       LD_LIBRARY_PATH=str(CUDA / 'lib64') + ':' + env.get('LD_LIBRARY_PATH', ''))
    elif args.action == 'stage':
        command = ['stage_runtime', str(BUILD), str(out / 'exts')]
    else:
        command = ['cmake', '--build', str(BUILD), '--target', *args.target, '-j', '2']
    rep = {'command': command, 'source_commit': subprocess.check_output(
        ['git', '-C', str(SOURCE), 'rev-parse', 'HEAD'], text=True).strip(),
        'returncode': None, 'kit_runtime_verified': False, 'installed': False}
    print('Evidence directory:', out, flush=True)
    try:
        if args.action == 'configure':
            required = ['carb_sdk_plugins/include', 'usd/release/include',
                        'usd_ext_physics/release/include', 'kit_sdk_release/dev/include',
                        'python/include', 'pybind11/include',
                        'newton_prebundle/newton_usd_schemas/generatedSchema.usda']
            missing = [str(DEPS / p) for p in required if not (DEPS / p).exists()]
            if missing:
                raise RuntimeError('Missing build dependencies: ' + ', '.join(missing))
        (out / 'result.json').write_text(json.dumps(rep, ensure_ascii=False, indent=2) + '\n')
        if args.action == 'stage':
            stage_runtime(out, env, rep)
            rep['returncode'] = 0 if rep['link_audit_pass'] else 1
        else:
            rep['returncode'] = execute(command, out / 'stdout.log', env,
                                       300 if args.action == 'configure' else 3600)
        if args.action == 'test-kernels' and rep['returncode'] == 0:
            rep['runs'] = []
            rep['physical_gpu'] = args.gpu
            for label, path in [('kernel_object', args.kernel_object), ('binary', out / 'probe')]:
                with path.open('rb') as stream:
                    rep[label + '_sha256'] = hashlib.file_digest(stream, 'sha256').hexdigest()
            rep['dynamic_section'] = subprocess.check_output(['readelf', '-d', str(out / 'probe')], text=True)
            for trial in range(2):
                usage = subprocess.check_output([
                    'nvidia-smi', '-i', str(args.gpu), '--query-gpu=name,memory.used,utilization.gpu',
                    '--format=csv,noheader,nounits'], text=True, timeout=10).strip()
                name, used, util = [x.strip() for x in usage.split(',')]
                row = {'gpu_before': usage, 'strict_pass': False}
                rep['runs'].append(row)
                if name != 'ZW-M890P' or float(used) > 100 or float(util) != 0:
                    raise RuntimeError('GPU does not satisfy the low-load gate')
                log_path = out / f'run_{trial}.log'
                row['returncode'] = execute([str(out / 'probe')], log_path, env, 240)
                log = log_path.read_text()
                row['strict_pass'] = row['returncode'] == 0 and 'STRICT_PASS tensor_original_helpers cases=745' in log
                if not row['strict_pass']:
                    break
            rep['helpers_pass'] = len(rep['runs']) == 2 and all(r['strict_pass'] for r in rep['runs'])
    except Exception as exc:
        rep['error'] = f'{type(exc).__name__}: {exc}'
    finally:
        (out / 'result.json').write_text(json.dumps(rep, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(rep, ensure_ascii=False), flush=True)
    passed = rep['returncode'] == 0 and 'error' not in rep
    if args.action == 'test-kernels':
        passed = passed and rep.get('helpers_pass', False)
    return 0 if passed else 1


if __name__ == '__main__':
    raise SystemExit(main())
