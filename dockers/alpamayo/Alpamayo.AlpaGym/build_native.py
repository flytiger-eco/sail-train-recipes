#!/usr/bin/env python3
"""Build selected native components from fresh upstream checkouts, without device access."""
import os
import subprocess

import setup_image as setup

SLANG_SOURCE = {'url': 'https://github.com/shader-slang/slang.git',
                'tag': 'v2026.4', 'commit': 'ed9e7700c9c2e2de7568acd7bddba4f5ed85130d'}
SLANG_SUBMODULES = {
    'external/unordered_dense': '73f3cbb237e84d483afafc743f1f14ec53e12314',
    'external/miniz': '6ef6c68f4fcbb8287aa8edf9c6670804932f41c6',
    'external/lua': '3fe7be956f23385aa1950dc31e2f25127ccfc0ea',
    'external/lz4': '7f71be01f2c6f6b2c3cddb67eef8c38eab12ffd4',
    'external/vulkan': '39f924b810e561fd86b2558b6711ca68d4363f68',
    'external/spirv-headers': 'f88a2d766840fc825af1fc065977953ba1fa4a91',
}
SLANG_DISABLED = ('PREBUILT_BINARIES', 'DXIL', 'GFX', 'SLANGD', 'SLANGI', 'SLANGRT',
                  'SLANG_GLSLANG', 'TESTS', 'EXAMPLES', 'REPLAYER', 'SLANG_RHI',
                  'CUDA', 'OPTIX', 'NVAPI', 'XLIB', 'AFTERMATH')
GUARD = '''import torch

def forbidden(*args, **kwargs):
    raise RuntimeError("Device initialization is forbidden during source compilation")

torch.cuda._lazy_init = forbidden
torch.cuda.init = forbidden
torch.cuda.is_available = lambda: False
torch.cuda.device_count = lambda: 0
'''


def checked_workspace(path):
    path = path.absolute()
    if path.exists() or path.is_symlink():
        raise FileExistsError(f'Refusing to reuse any existing workspace: {path}')
    if path.resolve() != path:
        raise RuntimeError(f'Workspace parent contains a symlink: {path}')
    return path


def build_env(work, arch, jobs):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(('GIT_', 'PIP_', 'A15_', 'ALPAGYM_', 'CONDA_', 'VIRTUAL_ENV'))
           and k not in {'PYTHONPATH', 'PYTHONHOME', 'CARGO_HOME', 'RUSTUP_HOME', 'CPATH',
                         'CPLUS_INCLUDE_PATH', 'C_INCLUDE_PATH', 'LIBRARY_PATH'}}
    env.update(GIT_CONFIG_NOSYSTEM='1', GIT_CONFIG_GLOBAL=os.devnull,
               GIT_TERMINAL_PROMPT='0', GIT_LFS_SKIP_SMUDGE='1',
               PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1',
               CUDA_VISIBLE_DEVICES='', NVIDIA_VISIBLE_DEVICES='void',
               TORCH_CUDA_ARCH_LIST=arch, MAX_JOBS=str(jobs),
               PIP_NO_INPUT='1', PIP_NO_CACHE_DIR='1', PIP_CONFIG_FILE=os.devnull,
               PIP_DISABLE_PIP_VERSION_CHECK='1', PIP_DEFAULT_TIMEOUT='180', PIP_RETRIES='3',
               HOME=str(work / 'home'),
               XDG_CACHE_HOME=str(work / 'cache'), TMPDIR=str(work / 'tmp'),
               CARGO_HOME=str(work / 'cargo'), RUSTUP_HOME=str(work / 'rustup'))
    return env


def execute(command, env, log, cwd=None):
    with log.open('ab') as output:
        subprocess.run(list(map(str, command)), check=True, env=env, cwd=cwd,
                       stdout=output, stderr=subprocess.STDOUT, timeout=7200)


def fetch_repo(name, row, sources, env, log):
    dst = sources / name
    dst.mkdir()
    for command in (
        ['git', '-c', 'init.templateDir=', '-C', dst, 'init'],
        ['git', '-C', dst, 'remote', 'add', 'origin', row['url']],
        ['git', '-C', dst, 'fetch', '--depth', '1', 'origin', row['commit']],
        ['git', '-C', dst, 'checkout', '--detach', 'FETCH_HEAD'],
    ):
        execute(command, env, log)
    actual = subprocess.check_output(['git', '-C', str(dst), 'rev-parse', 'HEAD'],
                                     text=True, env=env).strip()
    if actual != row['commit']:
        raise RuntimeError(f'Upstream revision differs from source lock: {name}')
    tree = subprocess.check_output(['git', '-C', str(dst), 'ls-tree', '-r', 'HEAD'],
                                   text=True, env=env)
    if any(line.startswith('160000 ') for line in tree.splitlines()):
        raise RuntimeError(f'Unmaterialized submodules in component source: {name}')
    return {'url': row['url'], 'commit': actual, 'submodules': []}


def adapt_slang_bf16_prelude(source):
    """Keep BF16 vector constructors independent of unsupported FP16 surface templates."""
    prelude = source / 'prelude/slang-cuda-prelude.h'
    original = '#if SLANG_CUDA_RTC || SLANG_CUDA_ENABLE_HALF\n#define SLANG_MAKE_VECTOR(T)'
    replacement = ('#if SLANG_CUDA_RTC || SLANG_CUDA_ENABLE_HALF || SLANG_CUDA_ENABLE_BF16\n'
                   '#define SLANG_MAKE_VECTOR(T)')
    text = prelude.read_text()
    if text.count(original) != 1:
        raise RuntimeError('Unexpected Slang BF16 vector-constructor guard')
    before = setup.sha(prelude)
    prelude.write_text(text.replace(original, replacement, 1))
    return {'before_sha256': before, 'after_sha256': setup.sha(prelude)}


def compile_bf16_probe(source, probe, env, log):
    """Compile native BF16 only; this probe does not accept FP16 surface support."""
    if 'kBFloat16' not in (probe / 'bf16.cpp').read_text():
        raise RuntimeError('Slang torch binding did not preserve BFloat16')
    if '__nv_bfloat16' not in (probe / 'bf16.cu').read_text():
        raise RuntimeError('Slang CUDA output did not preserve the native BF16 type')
    checked = probe / 'bf16_checked.cu'
    checked.write_text('#include "bf16.cu"\n'
                       'static_assert(sizeof(__nv_bfloat16) == 2, "BF16 must remain 16-bit");\n'
                       'static_assert(sizeof(__nv_bfloat162) == 4, "BF16 pair must remain 32-bit");\n')
    execute(['nvcc', '-c', checked, '-o', probe / 'bf16.o', '-std=c++17',
             '-arch=sm_80', '-USLANG_CUDA_ENABLE_HALF', '-DSLANG_CUDA_ENABLE_BF16=1',
             '-I' + str(source / 'prelude')], env, log)
    if not (probe / 'bf16.o').is_file() or not (probe / 'bf16.o').stat().st_size:
        raise RuntimeError('PPU compiler did not compile emitted bf16 CUDA code')


def build_slang(patches, work, env, log, jobs):
    """Build only the CUDA/torch code generator; never fetch a compiler binary."""
    source = work / 'sources/slang'
    source.mkdir()
    for command in (
        ['git', '-c', 'init.templateDir=', '-C', source, 'init'],
        ['git', '-C', source, 'remote', 'add', 'origin', SLANG_SOURCE['url']],
        ['git', '-C', source, 'fetch', '--depth', '1', 'origin', 'refs/tags/' + SLANG_SOURCE['tag']],
        ['git', '-C', source, 'checkout', '--detach', 'FETCH_HEAD'],
    ):
        execute(command, env, log)
    actual = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True, env=env).strip()
    if actual != SLANG_SOURCE['commit']:
        raise RuntimeError('Slang release tag does not resolve to the required commit')
    for relative, expected in SLANG_SUBMODULES.items():
        tree = subprocess.check_output(['git', '-C', str(source), 'ls-tree', 'HEAD', relative], text=True, env=env).strip()
        if not tree.startswith('160000 commit ' + expected + '\t'):
            raise RuntimeError(f'Slang source gitlink differs: {relative}')
    execute(['git', '-C', source, 'submodule', 'update', '--init', '--depth', '1', '--', *SLANG_SUBMODULES], env, log)
    for relative, expected in SLANG_SUBMODULES.items():
        actual = subprocess.check_output(['git', '-C', str(source / relative), 'rev-parse', 'HEAD'], text=True, env=env).strip()
        if actual != expected:
            raise RuntimeError(f'Slang submodule revision differs: {relative}')
    if (source / 'external/slang-binaries/.git').exists():
        raise RuntimeError('Slang prebuilt-binary submodule must remain uninitialized')
    patch_hashes = {}
    for name in ('pr11040-emit-bfloat16.patch', 'prelude-bfloat16.patch'):
        patch = patches / name
        patch_hashes[name] = setup.sha(patch)
        execute(['git', '-C', source, 'apply', '--check', patch], env, log)
        execute(['git', '-C', source, 'apply', patch], env, log)
    ppu_prelude = adapt_slang_bf16_prelude(source)
    output = work / 'slang-build'
    options = ['-DSLANG_SLANG_LLVM_FLAVOR=DISABLE']
    options += [f'-DSLANG_ENABLE_{name}=OFF' for name in SLANG_DISABLED]
    execute(['cmake', '-S', source, '-B', output, '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release',
             '-DSLANG_ENABLE_SLANGC=ON', *options], env, log)
    execute(['cmake', '--build', output, '--target', 'slangc', '--parallel', str(jobs)], env, log)
    binaries = list(output.glob('**/bin/slangc'))
    if len(binaries) != 1 or not binaries[0].is_file():
        raise RuntimeError('Expected one newly compiled Slang compiler')
    compiler = binaries[0]
    execute([compiler, '-version'], env, log)
    probe = work / 'slang-probe'
    probe.mkdir()
    shader = probe / 'bf16.slang'
    shader.write_text('[AutoPyBindCUDA]\n[CudaKernel]\n'
                      'void bf16_copy(TensorView<BFloat16> input, TensorView<BFloat16> output)\n'
                      '{\n    uint index = cudaThreadIdx().x;\n'
                      '    output.store(index, input.load(index));\n}\n')
    for target, filename in (('cuda', 'bf16.cu'), ('torch-binding', 'bf16.cpp')):
        execute([compiler, shader, '-target', target, '-o', probe / filename], env, log)
        if not (probe / filename).is_file() or not (probe / filename).stat().st_size:
            raise RuntimeError(f'Slang did not emit {target}')
    compile_bf16_probe(source, probe, env, log)
    return {'source': SLANG_SOURCE, 'submodules': SLANG_SUBMODULES, 'patches': patch_hashes,
            'built': True, 'compiler': str(compiler.relative_to(work)), 'sha256': setup.sha(compiler),
            'cuda_bf16_compiled': True, 'torch_binding_bf16_verified': True,
            'ppu_bf16_vector_prelude': ppu_prelude, 'cuda_half_surfaces_verified': False,
            'prebuilt_binaries_used': False, 'llvm_enabled': False, 'device_execution_verified': False}
