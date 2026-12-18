#!/usr/bin/env python3
"""Build NuRec's six Slang modules and default collector using this build's slangc."""
import argparse
from importlib.machinery import EXTENSION_SUFFIXES
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import build_native as native
import setup_image as setup

SHADERS = {
    'libs/geometry/kernels/libquaternion_slang_cc': 'quaternion_kernels',
    'libs/geometry/kernels/libpose_kernels_slang_cc': 'pose_kernels',
    'libs/sensors/libcamera_slang_cc': 'kernels/cameras/camera_kernels',
    'libs/sensors/liblidar_slang_cc': 'kernels/lidars/lidar_kernels',
    'libs/sensors/libpose_calib_slang_cc': 'kernels/pose_calib/pose_calib',
    'models/post_processings/ppisp_legacy/slang/libppisp_legacy_cc': 'ppisp_legacy',
    'libs/slang_gaussians/libcollector_slang_cc': 'collector',
}


def guarded_prelude(text):
    start = '// This is a little bit of a hack. Fortunately CUDA has the definitions of the templated types in'
    end = 'SLANG_SURFACE_READ_HALF_CONVERT(surf3Dread, (int x, int y, int z), (x, y, z))'
    if text.count(start) != 1 or text.count(end) != 1 or text.index(start) >= text.index(end):
        raise ValueError('Slang surface prelude changed')
    return text.replace(start, '#ifndef SLANG_PPU_NO_HALF_SURFACE\n' + start).replace(
        end, end + '\n#endif // SLANG_PPU_NO_HALF_SURFACE')


def separate_prelude(cuda, prelude):
    # The source-built compiler embeds the header, including unused half/surface templates.
    if not prelude or not cuda.startswith(prelude):
        raise ValueError('Unexpected embedded Slang CUDA prelude')
    return cuda[len(prelude):]


def generate(compiler, tree, base, stem, folder):
    args = ['-I' + str(tree / 'libs'), '-I' + str(base), '-O3']
    inputs = [base / (stem + '.slang')]
    if stem == 'ppisp_legacy':
        constants = tree / 'models/post_processings/constants.py'
        args += subprocess.check_output([sys.executable, str(constants)], text=True).split()
        args += ['-I' + str(tree / 'libs/slang_utils')]
    if stem == 'collector':
        collector = base / 'collector'
        args += ['-I' + str(collector)]
        module = folder / 'collector.slang-module'
        subprocess.run([compiler, collector / 'collector.slang', *args, '-o', module], check=True)
        configs = sorted((collector / 'collector_prebuilt_configs').glob('*.json'))
        if not configs:
            raise RuntimeError('Missing NuRec collector configs')
        shader = folder / 'collector-default-configs.slang'
        subprocess.run([sys.executable, collector / 'codegen/codegen.py', '--input-json', *configs,
                        '--output-slang', shader, '--output-json', folder / 'collector-default-configs.json'], check=True)
        inputs = [shader, module]
    files = []
    for target, ext in [('cuda', '.cu'), ('torch-binding', '.cpp')]:
        out = folder / ('binding' + ext)
        subprocess.run([compiler, *inputs, *args, '-target', target, '-o', out], check=True)
        files.append(str(out))
    return files


def compile_all(work, components):
    from torch.utils.cpp_extension import load
    report = json.loads((components / 'component-build.json').read_text())
    slang = report['components']['slang']
    compiler = components / slang['compiler']
    src = components / 'sources'
    header = src / 'slang/prelude/slang-cuda-prelude.h'
    tree = src / 'nurec/nurec'
    if not (report['component_build_complete'] and slang['cuda_bf16_compiled']
            and report['source_lock_sha256'] == setup.sha(setup.LOCK_PATH)
            and report['builder_sha256'] == setup.sha(Path(native.__file__))
            and setup.sha(compiler) == slang['sha256']
            and setup.sha(header) == slang['ppu_bf16_vector_prelude']['after_sha256']):
        raise RuntimeError('Unverified Slang compiler or prelude')
    includes = work / 'include'
    includes.mkdir()
    (includes / header.name).write_text(guarded_prelude(header.read_text()))
    result = {}
    for key, stem in SHADERS.items():
        dest = work / 'install/nurec' / key
        dest.parent.mkdir(exist_ok=True, parents=True)
        folder = work / dest.name
        folder.mkdir()
        files = generate(compiler, tree, (tree / key).parent, stem, folder)
        cuda = separate_prelude(Path(files[0]).read_text(), header.read_text())
        Path(files[0]).write_text('#include "slang-cuda-prelude.h"\n' + cuda)
        flags = ['-O2', '-std=c++20', '--use_fast_math', '-U__CUDA_NO_HALF_OPERATORS__',
                 '-U__CUDA_NO_HALF_CONVERSIONS__']
        if stem == 'collector':
            if re.search(r'\b(?:surf\w*|tex\w*|cudaSurfaceObject_t|CUsurfObject)\b', cuda):
                raise RuntimeError('Collector needs unsupported surface or texture functions')
            flags += ['-DSLANG_CUDA_ENABLE_HALF=1', '-DSLANG_PPU_NO_HALF_SURFACE=1']
            for name in ('collector-default-configs.json', 'collector.slang-module'):
                target = dest.parent / ('collector' if name.endswith('-module') else '') / name
                target.parent.mkdir(exist_ok=True)
                shutil.copyfile(folder / name, target)
        else:
            if re.search(r'\b(?:half|__half\w*|float16_t)\b', cuda):
                raise RuntimeError(f'{stem} requires FP16 support')
            flags += ['-USLANG_CUDA_ENABLE_HALF']
        module = load(dest.name, sources=files, build_directory=str(folder), verbose=True,
                      extra_include_paths=[str(includes), str(header.parent)],
                      extra_cflags=['-O2', '-std=c++20'], extra_cuda_cflags=flags)
        binary = Path(module.__file__).resolve()
        if binary.parent != folder:
            raise RuntimeError('Unexpected cached Slang output')
        target = dest.with_name(dest.name + EXTENSION_SUFFIXES[0])
        shutil.copyfile(binary, target)
        result[str(target.relative_to(work / 'install'))] = setup.sha(target)
        print('Imported', dest.name, flush=True)
    (work / 'shader-build.json').write_text(json.dumps(dict(
        extensions=result, compiler_sha256=slang['sha256'], source_lock_sha256=report['source_lock_sha256'],
        component_build_complete=True, runtime_ready=False, device_execution_verified=False), indent=2) + '\n')


def build_toolchain(components, jobs):
    """Build the compiler from locked sources, using CMake and Ninja from the SDK."""
    components = native.checked_workspace(components)
    if not components.is_relative_to(setup.RECIPE / 'workspace'):
        raise ValueError('Toolchain must be under workspace')
    components.mkdir(parents=True)
    for name in ('sources', 'home', 'tmp', 'cache'):
        (components / name).mkdir()
    env = native.build_env(components, '8.9', jobs)
    log = components / 'build.log'
    lock = json.loads(setup.LOCK_PATH.read_text())
    sources = components / 'sources'
    repo = native.fetch_repo('nurec', lock['repos']['nurec'], sources, env, log)
    slang = native.build_slang(sources / 'nurec/deps/slang', components, env, log, jobs)
    report = dict(source_lock_sha256=setup.sha(setup.LOCK_PATH),
                  builder_sha256=setup.sha(Path(native.__file__)), repos={'nurec': repo},
                  components={'slang': slang}, component_build_complete=True,
                  compiled=False, runtime_ready=False, device_access=False)
    (components / 'component-build.json').write_text(json.dumps(report, indent=2) + '\n')


def build(work, components, jobs):
    work = native.checked_workspace(work)
    components = components.resolve()
    if not all(p.is_relative_to(setup.RECIPE / 'workspace') for p in (work, components)):
        raise ValueError('Build directories must be under workspace')
    work.mkdir(parents=True)
    for name in ('home', 'cache', 'tmp', 'guard'):
        (work / name).mkdir()
    (work / 'guard/sitecustomize.py').write_text(native.GUARD)
    env = native.build_env(work, '8.9', jobs)
    cuda = '/usr/local/PPU_SDK/CUDA_SDK'
    env.update(CUDA_HOME=cuda, PATH=cuda + '/bin:' + env['PATH'], TORCH_EXTENSIONS_DIR=str(work),
               PYTHONPATH=str(work / 'guard') + os.pathsep + str(Path(__file__).resolve().parent))
    native.execute([sys.executable, '-B', '-c',
                    'from build_shaders import compile_all, Path, sys; compile_all(*map(Path, sys.argv[1:]))',
                    work, components], env, work / 'build.log', work)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--components-dir', type=Path, required=True)
    parser.add_argument('--work-dir', type=Path, required=True)
    parser.add_argument('--build-toolchain', action='store_true')
    parser.add_argument('--jobs', type=int, choices=range(1, 9), default=2)
    args = parser.parse_args()
    if args.build_toolchain:
        build_toolchain(args.components_dir, args.jobs)
    build(args.work_dir, args.components_dir, args.jobs)
