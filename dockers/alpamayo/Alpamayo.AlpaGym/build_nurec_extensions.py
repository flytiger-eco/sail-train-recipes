#!/usr/bin/env python3
"""Compile the NuRec CUDA extensions under their actual Python import names."""
import argparse
from importlib.machinery import EXTENSION_SUFFIXES
import json
import os
from pathlib import Path
import shutil
import sys

import build_native as native
import setup_image as setup

# Relative destinations match the imports in upstream NuRec's Python modules.
KERNELS = {
    'libs/vren/libvren_cc': 'binding.cpp cameras.cu ensemble.cu intersection_timed.cu lidars.cu',
    'libs/packed_ops/libpacked_ops_cc': 'binding.cpp packed_operations.cu track_frame_slots.cu',
    'libs/gaussian_collective_payload_ops/libgaussian_collective_payload_ops_cc':
        'binding.cpp gradient_pack.cu payload_pack.cu payload_unpack.cu',
    'libs/pytorch3d_knn/libpytorch3d_knn_cc': 'binding.cpp knn_cpu.cpp knn.cu',
    'models/background_sampling_cuda/libbackground_sampling_cuda_cc': 'binding.cpp background_sampling_cuda.cu',
    'models/post_processings/bilateral_grid/cuda/libbilateral_grid_cuda_cc': 'binding.cpp bilateral_grid_cuda.cu',
    'libs/sensors/libpose_calib_cuda_cc': 'kernels/pose_calib/pose_calib_cuda.cu kernels/pose_calib/pose_calib_cuda_binding.cpp',
    'libs/slang_gaussians/libgsplat_strategy_cuda_cc': 'strategy/gsplat_cuda.cu strategy/gsplat_cuda_binding.cpp',
}


def compile_kernels(tree, work, report):
    import torch
    from torch.utils.cpp_extension import load
    if torch.version.cuda != '13.0' or torch.__version__.split('+')[0] != '2.10.0':
        raise RuntimeError('Expected the locked PPU SDK Torch and CUDA')
    for key, names in KERNELS.items():
        dest = tree / key
        build = work / dest.name
        build.mkdir()
        inputs = [dest.parent / name for name in names.split()]
        flags = ['-O2', '-std=c++20']
        includes = [tree / 'libs/kernel_utils/inc', dest.parent / 'include']
        module = load(dest.name, sources=list(map(str, inputs)), build_directory=str(build),
                      extra_include_paths=[str(p) for p in includes if p.is_dir()],
                      extra_cflags=flags, extra_cuda_cflags=flags, verbose=True)
        binary = Path(module.__file__).resolve()
        if binary.parent != build or not binary.stat().st_size:
            raise RuntimeError(f'Unexpected extension path: {binary}')
        target = dest.with_name(dest.name + EXTENSION_SUFFIXES[0])
        shutil.copyfile(binary, target)
        report['extensions'][str(target.relative_to(tree))] = setup.sha(target)
        print('Imported', dest.name, flush=True)


def build(work, jobs):
    work = native.checked_workspace(work)
    if not work.is_relative_to(setup.RECIPE / 'workspace'):
        raise ValueError('Use a fresh directory below workspace')
    work.mkdir(parents=True)
    for name in ('home', 'cache', 'tmp', 'guard'):
        (work / name).mkdir()
    log = work / 'build.log'
    env = native.build_env(work, '8.9', jobs)
    cuda = '/usr/local/PPU_SDK/CUDA_SDK'
    env.update(CUDA_HOME=cuda, PATH=cuda + '/bin:' + env['PATH'], TORCH_EXTENSIONS_DIR=str(work))
    report = dict(extensions={}, component_build_complete=False, runtime_ready=False,
                  device_execution_verified=False, source_lock_sha256=setup.sha(setup.LOCK_PATH),
                  builder_sha256=setup.sha(Path(__file__)))
    try:
        lock = json.loads(setup.LOCK_PATH.read_text())
        report['source'] = native.fetch_repo('source', lock['repos']['nurec'], work, env, log)
        (work / 'guard/sitecustomize.py').write_text(native.GUARD)
        env.update(PYTHONPATH=str(work / 'guard') + os.pathsep + str(Path(__file__).resolve().parent))
        native.execute([sys.executable, '-B', '-c',
            'import build_nurec_extensions as b, json, sys; w=b.Path(sys.argv[1]); '
            'r={"extensions":{}}; b.compile_kernels(w/"source/nurec", w, r); '
            '(w/"extensions.json").write_text(json.dumps(r["extensions"]))', work], env, log, work)
        report['extensions'] = json.loads((work / 'extensions.json').read_text())
        if len(report['extensions']) != len(KERNELS):
            raise RuntimeError('Missing NuRec extension')
        report['component_build_complete'] = True
    except Exception as error:
        report['error'] = str(error)
        raise
    finally:
        (work / 'kernel-build.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-dir', required=True, type=Path)
    parser.add_argument('--jobs', type=int, choices=range(1, 9), default=2)
    args = parser.parse_args()
    build(args.work_dir, args.jobs)
