#!/usr/bin/env python3
"""Build the pinned PhysX omni plugins against the Isaac Sim 4.5 USD host."""
import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess

from setup_runtime import SDK, digest, exclusive_json, one, real_directory, run

USD_LIBS = ('arch ar gf js kind ndr pcp plug sdf sdr tf trace vt work '
            'usd usdGeom usdHydra usdLux usdMedia usdPhysics usdProc usdRender '
            'usdRi usdShade usdSkel usdUI usdUtils usdVol').split()
TARGETS = ['omni.convexdecomposition.plugin', 'omni.convexdecomposition.python',
           'omni.physx.plugin', 'omni.physx.python', 'omni.physx.fabric.plugin',
           'omni.physx.fabric.python', 'omni.usdphysics.plugin',
           'omni.physics.tensors.plugin', 'omni.physics.tensors.python',
           'omni.physx.tensors.plugin', 'omni.usd.schema.physx',
           'omni.physx.stageupdate', 'omni.physx.stageupdate.python']


def link(path, target):
    if path.is_symlink():
        path.unlink()
    elif path.exists():
        raise RuntimeError(f'Refusing a non-symlink dependency replacement: {path}')
    if not target.exists():
        raise RuntimeError(f'Missing dependency target: {target}')
    path.symlink_to(target, target_is_directory=target.is_dir())


def edit(path, old, new, count=1):
    text = path.read_text()
    if text.count(old) != count:
        raise RuntimeError(f'Unexpected source pattern in {path}: expected {count} matches')
    path.write_text(text.replace(old, new))


def patch_premake(lua):
    # The pinned file has two separate USD link lists. Both use the headless host.
    edit(lua, 'BOOST_LIB = "boost_python311"', 'BOOST_LIB = "boost_python310"')
    edit(lua, '"work", "pxOsd",', '"work",', count=2)
    edit(lua, '"hdx", "hd", "usdImaging",  "usdLux"', '"usdLux"', count=2)
    text = lua.read_text()
    if 'PYTHON_LIB = "python3.10"' not in text or '"3.11"' in text:
        raise RuntimeError('PhysX patch did not select cp310 bindings')
    lua.write_text(text.replace('CARB_HEXVERSION(1, 4)', 'CARB_HEXVERSION(1, 1)'))


def usd_cmake_inputs(python_root, hostusd, original_usd):
    # USD 22.11 uses FindPythonLibs and requests versioned Boost and TBB components.
    include = original_usd / 'include'
    pyinclude = python_root / 'include/python3.10'
    pylib = python_root / 'lib/libpython3.10.so'
    boost = hostusd / 'libboost_python310.so'
    tbb = original_usd / 'lib/libtbb.so'
    for path in (pyinclude / 'Python.h', pylib, boost, tbb, include / 'boost/version.hpp',
                 include / 'tbb/tbb_stddef.h'):
        if not path.is_file():
            raise RuntimeError(f'Missing pinned OpenUSD build input: {path}')
    return [f'-DPYTHON_INCLUDE_DIR={pyinclude}', f'-DPYTHON_LIBRARY={pylib}',
            f'-DBoost_INCLUDE_DIR={include}', f'-DBoost_PYTHON310_LIBRARY_RELEASE={boost}',
            f'-DTBB_INCLUDE_DIRS={include}', f'-DTBB_tbb_LIBRARY_RELEASE={tbb}']


def stage_host_usd_core(usd, core):
    # Premake searches the staged USD lib directory before Kit extensions.
    # Leave the extension destination free for the official registry install.
    link(usd / 'lib/libomni.usd.so', core)


def stage_usd_version(usd):
    # Supply the version field consumed by Kit from the generated header.
    # The fallback in the pinned Premake extension calls an undefined Lua function.
    header = (usd / 'include/pxr/pxr.h').read_text()
    parts = []
    for field in ('MAJOR_VERSION', 'MINOR_VERSION', 'PATCH_VERSION', 'VERSION'):
        matches = re.findall(rf'^#define[ \t]+PXR_{field}[ \t]+([0-9]+)[ \t]*$', header, re.M)
        if len(matches) != 1:
            raise RuntimeError(f'Unexpected PXR_{field} definition')
        parts.append(int(matches[0]))
    if parts != [0, 22, 11, 2211]:
        raise RuntimeError(f'Unexpected USD component versions: {parts}')
    info = usd / 'BUILD_INFO'
    info.mkdir()
    exclusive_json(info / 'build_info.json', {'usd_ver': '.'.join(map(str, parts[:3]))})


def stage_tbb(source, dest):
    shutil.copytree(source, dest)
    # GCC 13 rejects the unqualified type next to task_prefix::task().
    # Match the adjacent tbb::task declarations in the staged header only.
    edit(dest / 'task.h', '        task* next_offloaded;', '        tbb::task* next_offloaded;')


def build_usd_headers(build):
    # Isaac Sim supplies the linked USD libraries. Only stage the matching headers here.
    run('cmake', '--build', build, '--target', 'usdPhysics_headerfiles', '-j', os.environ.get('J', '16'))
    for relative in ('pxr/pxr.h', 'pxr/usd/usdPhysics/scene.h', 'pxr/usd/usdPhysics/rigidBodyAPI.h'):
        header = build / 'include' / relative
        if not header.is_file() or not header.stat().st_size:
            raise RuntimeError(f'Missing USD header: {relative}')


def patch_literal_interface(path, symbol, old, new):
    # Cached Kit headers may already request the host version. Ignore examples
    # in comments but keep the original text offsets for the one allowed edit.
    text = path.read_bytes().decode()
    code = re.sub(r'"(?:\\.|[^"\\\n])*"|//[^\n]*|/\*[\s\S]*?\*/',
                  lambda m: m[0] if m[0].startswith('"') else re.sub(r'[^\n]', ' ', m[0]), text)
    prefix = rf'\bCARB_PLUGIN_INTERFACE\s*\(\s*"{re.escape(symbol)}"'
    match = re.search(rf'^[ \t]*{prefix}\s*,\s*(\d+,\s*\d+)\s*\)[ \t]*;?[ \t]*\r?$', code, re.M)
    if not match or len(re.findall(prefix, code)) != 1:
        raise RuntimeError(f'Expected one declaration of {symbol} in {path}')
    version = re.sub(r',\s*', ', ', match[1])
    if version == new:
        return 0
    if version != old:
        raise RuntimeError(f'Unknown interface version for {symbol} in {path}: {version}')
    path.write_bytes((text[:match.start(1)] + new + text[match.end(1):]).encode())
    return 1


def patch_interfaces(include):
    # These lower requested interface versions, not layouts. Runtime verification
    # is mandatory; this is not a general cross-generation ABI compatibility claim.
    rules = {
        'carb/assert/IAssert.h': ('carb_assert_IAssert', (1, 1), (1, 0)),
        'carb/eventdispatcher/IEventDispatcher.h': ('carb_eventdispatcher_IEventDispatcher', (1, 4), (1, 1)),
        'carb/eventdispatcher/IMessageQueue.h': ('carb_eventdispatcher_IMessageQueueFactory', (1, 1), (1, 0)),
        'carb/events/IEventsAdapter.h': ('carb_events_IEventsAdapter', (1, 1), (1, 0)),
        'carb/logging/ILogging.h': ('carb_logging_ILogging', (1, 5), (1, 2)),
        'carb/tokens/ITokens.h': ('carb_tokens_ITokens', (1, 1), (1, 0)),
        'omni/kit/IApp.h': ('omni_kit_IApp', (1, 5), (1, 3))}
    report = {}
    for rel, (symbol, old, new) in rules.items():
        path = include / rel
        text = path.read_text()
        old_macro = f'CARB_HEXVERSION({old[0]}, {old[1]})'
        new_macro = f'CARB_HEXVERSION({new[0]}, {new[1]})'
        pattern = rf'({symbol}(?:_latest)?\s+){re.escape(old_macro)}'
        text, n = re.subn(pattern, lambda m: m[1] + new_macro, text)
        if n == 0 and not re.search(rf'{symbol}(?:_latest)?\s+{re.escape(new_macro)}', text):
            raise RuntimeError(f'Unknown interface version: {path}')
        path.write_text(text)
        report[rel] = {'changes': n, 'sha256': digest(path)}
    literals = {
        'omni/graph/core/bundle/IBundle1.h': ('omni::graph::core::IBundle', '1, 7', '1, 6'),
        'omni/graph/core/iComputeGraph.h': ('omni::graph::core::IGraphContext', '3, 9', '3, 8'),
        'omni/graph/core/unstable/ICompoundNodeType.h': ('omni::graph::core::unstable::ICompoundNodeType', '0, 2', '0, 1')}
    for rel, (symbol, old, new) in literals.items():
        path = include / rel
        changes = patch_literal_interface(path, symbol, old, new)
        report[rel] = {'changes': changes, 'sha256': digest(path)}
    return report


def build_schema_tools(source, include, hostusd, out, python_include, boost_include):
    # The pinned host implements UsdGeomPlane. Compile the original helper.
    cpp = source / 'UsdTools.cpp'
    if not (include / 'pxr/usd/usdGeom/plane.h').is_file():
        raise RuntimeError('Missing native UsdGeomPlane header')
    out.parent.mkdir(parents=True, exist_ok=True)
    run('g++', '-std=c++17', '-O2', '-fPIC', '-shared', '-D_GLIBCXX_USE_CXX11_ABI=0',
        '-DPHYSICSSCHEMATOOLS_EXPORTS', '-DPXR_PYTHON_ENABLED=1',
        '-I' + str(include), '-I' + str(python_include), '-I' + str(boost_include),
        source / 'moduleDeps.cpp', cpp, source / 'physicsSchemaTokens.cpp',
        '-L' + str(hostusd), '-Wl,-rpath,' + str(hostusd),
        *['-l' + name for name in ('arch', 'tf', 'vt', 'sdf', 'usd', 'usdGeom', 'gf', 'usdPhysics')],
        '-lboost_python310', '-Wl,-soname,libphysicsSchemaTools.so', '-o', out)
    symbols = subprocess.check_output(['nm', '-D', '-C', str(out)], text=True)
    if 'pxrInternal_v0_22' not in symbols or 'pxrInternal_v0_24' in symbols:
        raise RuntimeError('physicsSchemaTools USD namespace mismatch')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--work', required=True)
    args = parser.parse_args()
    work = real_directory(args.work)
    build = work / 'build'
    physx = build / 'PhysX'
    omni = physx / 'omni'
    site = work / 'venv310/lib/python3.10/site-packages'
    host = site / 'isaacsim'
    hostusd = one((host / 'extscache').glob('omni.usd.libs-*/bin'), 'host USD')
    for name in USD_LIBS + ['boost_python310']:
        if not (hostusd / f'lib{name}.so').is_file():
            raise RuntimeError(f'Isaac Sim host is missing lib{name}.so')
    package = build / 'sdk_pkg'
    package.mkdir()
    shutil.copytree(physx / 'physx/include', package / 'include')
    shutil.copytree(physx / 'physx/pvdruntime/include', package / 'pvdruntime/include')
    for config in ('release', 'checked'):
        dest = package / 'bin/linux.x86_64' / config
        dest.mkdir(parents=True)
        for name in ('PhysX', 'PhysXCharacterKinematic', 'PhysXCommon', 'PhysXCooking',
                     'PhysXExtensions', 'PhysXFoundation', 'PhysXPvdSDK', 'PhysXVehicle2'):
            shutil.copyfile(build / f'out/lib/bin/linux.x86_64/release/lib{name}_static.a', dest / f'lib{name}_static_64.a')
        for name in ('PhysXGpu', 'PVDRuntime'):
            shutil.copyfile(build / f'out/lib/bin/linux.x86_64/release/lib{name}.so', dest / f'lib{name}_64.so')
    run('bash', './repo.sh', 'build', '--fetch-only', cwd=omni)
    target = omni / '_build/target-deps'
    original_usd = (target / 'usd/release').resolve(strict=True)
    usd = build / 'usd/release'
    (usd / 'lib').mkdir(parents=True)
    for name in USD_LIBS:
        link(usd / f'lib/libusd_{name}.so', hostusd / f'lib{name}.so')
    for lib in original_usd.glob('lib/libboost*'):
        link(usd / 'lib' / lib.name, lib.resolve())
    # boost_python310 must resolve to the same host used by Kit, not cp311 USD.
    link(usd / 'lib/libboost_python310.so', hostusd / 'libboost_python310.so')
    for lib in original_usd.glob('lib/libtbb*'):
        link(usd / 'lib' / lib.name, lib.resolve())
    python_root = (work / 'python310').resolve(strict=True)
    sourceusd = work / 'sources/OpenUSD'
    usd_build = build / 'usd-headers'
    run('cmake', '-S', sourceusd, '-B', usd_build, '-DCMAKE_BUILD_TYPE=Release',
        '-DCMAKE_CXX_FLAGS=-D_GLIBCXX_USE_CXX11_ABI=0',
        '-DPXR_BUILD_IMAGING=OFF', '-DPXR_BUILD_TESTS=OFF', '-DPXR_BUILD_EXAMPLES=OFF',
        '-DPXR_BUILD_TUTORIALS=OFF', '-DPXR_BUILD_USD_TOOLS=OFF', '-DPXR_BUILD_USDVIEW=OFF',
        '-DPXR_ENABLE_PYTHON_SUPPORT=ON', '-DBoost_NO_BOOST_CMAKE=ON',
        '-DPYTHON_EXECUTABLE=' + str(work / 'venv310/bin/python'),
        *usd_cmake_inputs(python_root, hostusd, original_usd))
    build_usd_headers(usd_build)
    include = usd / 'include'
    shutil.copytree(sourceusd / 'pxr', include / 'pxr', ignore=shutil.ignore_patterns('*.cpp', '*.py', '*.usda', '*.usd'))
    shutil.copytree(usd_build / 'include', include, dirs_exist_ok=True)
    shutil.copytree(original_usd / 'include/boost', include / 'boost')
    stage_tbb(original_usd / 'include/tbb', include / 'tbb')
    if 'pxrInternal_v0_22' not in (include / 'pxr/pxr.h').read_text():
        raise RuntimeError('Generated USD headers have the wrong namespace')
    stage_usd_version(usd)
    link(target / 'physx', package)
    link(target / 'cuda', SDK)
    link(target / 'python', python_root)
    link(target / 'usd/release', usd)
    original_schema = (target / 'usd_ext_physics/release').resolve(strict=True)
    schema = build / 'schema/release'
    shutil.copytree(original_schema, schema)
    link(target / 'usd_ext_physics/release', schema)
    host_schema = host / 'extsPhysics/omni.usd.schema.physx'
    build_schema_tools(omni / 'schema/source/physicsSchemaTools', include, hostusd,
                        schema / 'lib/libphysicsSchemaTools.so', python_root / 'include/python3.10', original_usd / 'include')
    shutil.copyfile(host_schema / 'bin/libphysxSchema.so', schema / 'lib/libphysxSchema.so')
    usdcore = one((host / 'extscache').glob('omni.usd.core-*/bin/libomni.usd.so'), 'host omni.usd.core')
    stage_host_usd_core(usd, usdcore)
    interfaces = patch_interfaces(target / 'kit_sdk_release/dev/include')
    exclusive_json(work / 'interface-patches.json', interfaces)
    patch_premake(omni / 'premake5-public.lua')
    scripts = one((work / 'packman/chk/repo_build').glob('*/lua'), 'repo_build Lua directory')
    run(omni / '_build/host-deps/premake/bin/premake5', '--file=' + str(omni / 'premake5.lua'),
        'gmake2', '--platform-host=linux-x86_64', '--scripts=' + str(scripts),
        '--linux-x86_64-cxx11-abi=False', '--os=linux', cwd=omni)
    # Generate static files first so postbuild never races missing extension configs.
    from assemble_runtime import stage_bootstrap, stage_generated
    stage_bootstrap(omni)
    stage_generated(omni)
    run('bash', './repo.sh', 'precache_exts', '-c', 'release', cwd=omni)
    make = ['make', '--directory=' + str(omni / '_compiler/gmake2'), 'config=release_x86_64']
    # This utility invokes postcacheforbuild.kit for kvdb and localcache.
    # The final runtime still takes its foundation from the Isaac Sim host.
    run(*make, 'omni.physx.foundation', cwd=omni)
    cache = omni / '_build/linux-x86_64/release/exts'
    for name in ('omni.kvdb', 'omni.localcache'):
        folder = one([cache / name, *cache.glob(name + '-107.3*')], name + ' official postcache')
        if not (folder / 'config/extension.toml').is_file():
            raise RuntimeError(f'Missing postcache manifest: {folder}')
    run(*make, '-j', os.environ.get('J', '16'), *TARGETS, cwd=omni)
    exclusive_json(work / 'omni-build.json', {'targets': TARGETS,
        'schema_library': digest(schema / 'lib/libphysicsSchemaTools.so'),
        'host_schema_library': digest(schema / 'lib/libphysxSchema.so'),
        'scope': 'Build receipt only; mixed-generation host ABI needs runtime verification'})


if __name__ == '__main__':
    main()
