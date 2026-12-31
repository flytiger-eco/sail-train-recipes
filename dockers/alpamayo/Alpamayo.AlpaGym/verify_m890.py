"""Check assembly of the M890 libraries without starting the renderer."""
import ctypes
from importlib.machinery import EXTENSION_SUFFIXES
import json

from build_m890 import PATCHES, TCNN
from build_nurec_extensions import KERNELS
from build_shaders import SHADERS
import setup_image as setup


def verify(work):
    import torch
    lock = json.loads(setup.LOCK_PATH.read_text())
    lock_digest = setup.sha(setup.LOCK_PATH)
    suffix = EXTENSION_SUFFIXES[0]
    roots = {'gsplat': work / 'gsplat/install', 'tinycudann': work / 'tinycudann/install',
             'kernels': work / 'sources/nurec/nurec', 'shaders': work / 'sources/nurec'}
    expected = {'kernels': {x + suffix for x in KERNELS},
                'shaders': {'nurec/' + x + suffix for x in SHADERS},
                'gsplat': {'gsplat/csrc' + suffix, 'gsplat/lib/libgsplat_core.so'},
                'tinycudann': {'tinycudann_bindings/_89_C' + suffix}}
    reports = {'kernels': 'kernel-build.json', 'shaders': 'shader-build.json',
               'gsplat': 'm890-build.json', 'tinycudann': 'm890-build.json'}
    loaded = []
    for name, report in reports.items():
        row = json.loads((work / name / report).read_text())
        if (row['component_build_complete'] is not True or row['runtime_ready'] is not False
                or row['source_lock_sha256'] != lock_digest):
            raise ValueError(f'Incomplete or mismatched report: {name}')
        if name in PATCHES and row['patch_sha256'] != PATCHES[name]:
            raise ValueError(f'Unexpected adaptation: {name}')
        if name == 'tinycudann' and (row['revision'] != TCNN or row['official_pin_reproduced'] is not False
                or row['required_revision'] != lock['native_source_requirements']['tiny-cuda-nn']):
            raise ValueError('Incorrect tiny-cuda-nn provenance')
        if name == 'gsplat' and row['revision'] != lock['native_source_requirements']['gsplat']:
            raise ValueError('Incorrect gsplat revision')
        files = row['libraries' if name in PATCHES else 'extensions']
        if not expected[name].issubset(files):
            raise ValueError(f'Missing libraries: {expected[name] - files.keys()}')
        for relative, digest in files.items():
            path = (roots[name] / relative).resolve()
            if not path.is_relative_to(roots[name]) or setup.sha(path) != digest:
                raise ValueError(f'Unexpected library: {relative}')
            loaded.append(ctypes.CDLL(str(path)))
    if torch.cuda.is_initialized():
        raise RuntimeError('Unexpected device initialization')
    print(f'{len(loaded)} M890 libraries loaded. Device rendering and training remain unverified.')


if __name__ == '__main__':
    verify(setup.RECIPE / 'workspace')
