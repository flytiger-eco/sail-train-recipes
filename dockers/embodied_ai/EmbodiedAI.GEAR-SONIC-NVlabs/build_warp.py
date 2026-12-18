#!/usr/bin/env python3
"""Build Warp 1.5.0 with dynamic PPU CUDA libraries and MathDx disabled."""
from pathlib import Path
import runpy
import sys
import urllib.request


def no_mathdx_download(*args, **kwargs):
    raise RuntimeError('MathDx acquisition disabled for this PPU build')


if __name__ == '__main__':
    if not (Path.cwd() / 'build_lib.py').is_file():
        raise RuntimeError('Run from the freshly patched Warp source root')
    urllib.request.urlretrieve = no_mathdx_download
    sys.path.insert(0, str(Path.cwd()))
    sys.argv = ['build_lib.py', '--cuda_path', '/usr/local/PPU_SDK/CUDA_SDK', '--no_standalone', '--quick']
    runpy.run_path('build_lib.py', run_name='__main__')
