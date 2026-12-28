#!/usr/bin/env python3
"""Assemble twelve extensions from fresh builds and official downloaded host packages."""
import argparse
from pathlib import Path
import re
import shutil
from string import Template

try:
    import tomllib as toml
except ModuleNotFoundError:
    import toml  # Python 3.10 runtime dependency, pinned in the inventory.

from setup_runtime import digest, exclusive_json, one, real_directory

EXTENSIONS = {'omni.physx': '107.3.0-oss.0', 'omni.physx.tensors': '107.3.0-oss.0',
    'omni.physics.tensors': '107.3.0-oss.0', 'omni.physx.fabric': '107.3.0-oss.0',
    'omni.convexdecomposition': '107.3.0-oss.0', 'omni.localcache': '107.3.0-oss.0',
    'omni.kvdb': '107.3.0-oss.0', 'omni.physx.foundation': '107.3.0-oss.1',
    'omni.physx.cooking': '107.3.0-oss.1', 'omni.usd.schema.physx': '107.3.0-oss.0',
    'omni.usdphysics': '107.3.0-oss.0', 'omni.physx.stageupdate': '107.3.0-oss.0'}
BUILT = set(EXTENSIONS) - {'omni.localcache', 'omni.kvdb', 'omni.physx.foundation', 'omni.physx.cooking'}


def stage_bootstrap(omni):
    """Materialize the pinned root prebuild rules needed by precache_exts."""
    mapping = {'platform': 'linux-x86_64', 'config': 'release'}
    data = toml.loads((omni / 'prebuild.toml').read_text())
    base = omni / '_build/linux-x86_64/release'
    for section in (data, data.get('linux-x86_64', {})):
        for operation in ('copy', 'link'):
            for source, destination in section.get(operation, []):
                src = omni / Template(source).substitute(mapping)
                dst = omni / Template(destination).substitute(mapping)
                if not src.exists() or not dst.is_relative_to(base):
                    raise RuntimeError(f'Invalid bootstrap rule: {src} -> {dst}')
                if destination.endswith('/'):
                    dst = dst / src.name
                dst.parent.mkdir(parents=True, exist_ok=True)
                if dst.exists() or dst.is_symlink():
                    raise RuntimeError(f'Unexpected existing bootstrap destination: {dst}')
                if operation == 'link':
                    dst.symlink_to(src, target_is_directory=src.is_dir())
                else:
                    shutil.copyfile(src, dst)
    if not (base / 'kit/kit').is_file():
        raise RuntimeError('Kit executable was not staged for official precache')


def stage_generated(omni):
    generated = omni / '_build/generated/prebuild.toml'
    mapping = {'root': str(omni), 'platform': 'linux-x86_64', 'platform_host': 'linux-x86_64', 'config': 'release'}
    staged = []
    for block in toml.loads(generated.read_text()).get('root', []):
        for operation in ('copy', 'link'):
            for source, destination in block.get(operation, []):
                dst = Path(Template(destination).substitute(mapping))
                if not dst.is_absolute():
                    dst = omni / dst
                base = omni / '_build/linux-x86_64/release'
                if dst.is_relative_to(base / 'extsPhysics'):
                    rel = dst.relative_to(base / 'extsPhysics')
                    if not rel.parts or rel.parts[0] not in BUILT:
                        continue
                elif not dst.is_relative_to(base / 'apps'):
                    continue
                # Unrelated test app sources can contain unresolved tokens such as $shell_ext.
                src = Path(Template(source).substitute(mapping))
                if not src.is_absolute():
                    src = omni / src
                if '**' in str(src) or '*' in str(src):
                    raise RuntimeError(f'Unhandled selected staging glob: {src}')
                if not src.exists():
                    raise RuntimeError(f'Missing selected prebuild input: {src}')
                if not dst.is_relative_to(base):
                    raise RuntimeError('Prebuild destination escapes build tree')
                dst.parent.mkdir(parents=True, exist_ok=True)
                if src.is_dir():
                    if not dst.exists():
                        shutil.copytree(src, dst)
                else:
                    if dst.is_dir() or destination.endswith('/') or (not dst.suffix and src.suffix):
                        dst.mkdir(parents=True, exist_ok=True)
                        dst = dst / src.name
                    if not dst.exists():
                        shutil.copyfile(src, dst)
                staged.append(str(dst.relative_to(base)))
    if not staged:
        raise RuntimeError('No selected extension files staged')
    return staged


def copy_extension(src, dst, omit_python=False, omit_pxr=False):
    # Do not ship cp311 generated metadata or stale bytecode. Copied native files
    # still require an identity audit; removing metadata is not an ABI conversion.
    def ignore(directory, names):
        return [n for n in names if n in ('extension.gen.toml', '__pycache__')
                or (omit_pxr and Path(directory) == src and n == 'pxr')
                or (omit_python and ('cpython-311' in n or 'cp311' in n))]
    shutil.copytree(src, dst, ignore=ignore)


def relabel(path, name):
    before = path.read_text()
    data = toml.loads(before)
    old = data['package']['version']
    text, n = re.subn(r'(?m)^version\s*=\s*"' + re.escape(old) + r'"\s*$',
                      'version = "' + EXTENSIONS[name] + '"', before, count=1)
    if n != 1:
        raise RuntimeError(f'Cannot relabel package version: {path}')
    for dep, version in EXTENSIONS.items():
        text = re.sub(r'(?m)^("' + re.escape(dep) + r'"\s*=\s*\{\s*version\s*=\s*")[^"]+("[^\n]*\})',
                      lambda m: m[1] + version + m[2], text)
    toml.loads(text)
    path.write_text(text)
    return {'upstream_version': old, 'local_version': EXTENSIONS[name], 'original_toml_sha256': digest_bytes(before)}


def digest_bytes(value):
    import hashlib
    return hashlib.sha256(value.encode()).hexdigest()


def remove_modules(path, names):
    text = path.read_text()
    def keep(match):
        found = re.search(r'(?m)^\s*name\s*=\s*"([^"\n]+)"', match[0])
        return '' if found and found[1] in names else match[0]
    text = re.sub(r'(?ms)^\[\[python.module\]\]\s*\n.*?(?=^\[|\Z)', keep, text)
    path.write_text(text)


def gravity_patch(path):
    text = path.read_text()
    old_set = '        return self._backend.set_gravity(gravity)\n'
    new_set = '''        # Use the host USD scene rather than a cross-generation Float3 caster.
        import omni.usd
        from pxr import UsdPhysics, Gf
        stage = omni.usd.get_context().get_stage()
        if stage is None:
            return False
        vec = Gf.Vec3f(float(gravity[0]), float(gravity[1]), float(gravity[2]))
        mag = vec.GetLength()
        direction = vec / mag if mag > 0.0 else Gf.Vec3f(0.0, 0.0, -1.0)
        found = False
        for prim in stage.Traverse():
            if prim.IsA(UsdPhysics.Scene):
                scene = UsdPhysics.Scene(prim)
                scene.CreateGravityDirectionAttr().Set(Gf.Vec3f(direction))
                scene.CreateGravityMagnitudeAttr().Set(mag)
                found = True
        return found
'''
    old_get = '''        gravity = carb.Float3()
        res = self._backend.get_gravity(gravity)
        if res:
            return gravity
        else:
            return None\x20
'''
    new_get = '''        # Keep the newly built tensor binding paired with its plugin.
        import omni.usd
        from pxr import UsdPhysics
        stage = omni.usd.get_context().get_stage()
        if stage is None:
            return None
        for prim in stage.Traverse():
            if prim.IsA(UsdPhysics.Scene):
                scene = UsdPhysics.Scene(prim)
                direction = scene.GetGravityDirectionAttr().Get()
                magnitude = scene.GetGravityMagnitudeAttr().Get()
                if direction is None or magnitude is None:
                    return None
                return carb.Float3(*(v * magnitude for v in direction))
        return None
'''
    if text.count(old_set) != 1 or text.count(old_get) != 1 or '_max_spatial_tendons_override' not in text:
        raise RuntimeError('Tensor source/patch generation mismatch')
    patched = text.replace(old_set, new_set).replace(old_get, new_get)
    compile(patched, str(path), 'exec')
    path.write_text(patched)


def headless_urdf(path):
    before = path.read_text()
    if '.scripts.extension' not in before or '.scripts.commands' not in before:
        raise RuntimeError('Unknown URDF initializer; refusing a blind headless rewrite')
    after = ('# Keep URDF commands and native bindings without UI startup.\n'
             'from .scripts.commands import *\n')
    compile(after, str(path), 'exec')
    path.write_text(after)
    return {'before_sha256': digest_bytes(before), 'after_sha256': digest(path)}


URDF_PACKAGE = 'isaacsim.asset.importer.urdf-2.3.10+106.4.0.lx64.r.cp310'


def headless_manifest(path):
    """Keep the native importer and commands without loading the GUI import workflow."""
    before = path.read_text()
    source = toml.loads(before)
    if (source['package']['version'] != '2.3.10'
            or 'omni.kit.tool.asset_importer' not in source['dependencies']
            or source['native']['plugin'] != [{'path': 'bin/*.plugin', 'recursive': False}]
            or source['python']['module'][0]['name'] != 'isaacsim.asset.importer.urdf'
            or before.count('[dependencies]') != 1):
        raise RuntimeError('Unexpected Isaac Sim 4.5 URDF extension manifest')
    # The URDF plugin needs libomniverse_asset_converter.so. Loading the full
    # converter extension during headless PPO caused a post-close SIGSEGV.
    after = before.split('[dependencies]')[0] + '''[dependencies]
"omni.kit.uiapp" = {}
"omni.kit.viewport.utility" = {}
"omni.kit.commands" = {}
"omni.usd.schema.physx" = {}
"omni.usd.libs" = {}
"omni.client" = {}

[[python.module]]
name = "isaacsim.asset.importer.urdf"

[[native.plugin]]
path = "bin/*.plugin"
recursive = false

'''
    if toml.loads(after)['package'] != source['package']:
        raise RuntimeError('URDF package metadata changed')
    path.write_text(after)
    return {'before_sha256': digest_bytes(before), 'after_sha256': digest(path)}


def stage_urdf(host, urdf):
    importer = host / 'extscache' / URDF_PACKAGE
    dest = urdf / URDF_PACKAGE
    for filename in ('bin/libisaacsim.asset.importer.urdf.plugin.so',
                     'isaacsim/asset/importer/urdf/_urdf.cpython-310-x86_64-linux-gnu.so'):
        if not (importer / filename).is_file():
            raise RuntimeError(f'Missing Isaac Sim 4.5 URDF binary: {filename}')
    copy_extension(importer, dest)
    return {'package': URDF_PACKAGE,
            'manifest': headless_manifest(dest / 'config/extension.toml'),
            'initializer': headless_urdf(dest / 'isaacsim/asset/importer/urdf/__init__.py')}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--work', required=True)
    args = parser.parse_args()
    work = real_directory(args.work)
    omni = work / 'build/PhysX/omni'
    build = omni / '_build/linux-x86_64/release'
    host = work / 'venv310/lib/python3.10/site-packages/isaacsim'
    staging = work / 'staging'
    staging.mkdir()
    provenance = {}
    for name in sorted(EXTENSIONS):
        if name in {'omni.physx.foundation', 'omni.physx.cooking'}:
            src = host / 'extsPhysics' / name
            origin = 'Official Isaac Sim 4.5 wheel; host-compatible foundation/cooking'
        elif name in {'omni.localcache', 'omni.kvdb'}:
            src = one([build / 'exts' / name, * (build / 'exts').glob(name + '-107.3*')], name + ' official precache')
            origin = 'Official Kit registry precache; native-only, cp311 Python modules omitted'
        else:
            src = build / 'extsPhysics' / name
            origin = 'Pinned PhysX source build'
        dst = staging / name
        copy_extension(src, dst, omit_python=name in {'omni.localcache', 'omni.kvdb'},
                               omit_pxr=name == 'omni.usd.schema.physx')
        provenance[name] = {'origin': origin, **relabel(dst / 'config/extension.toml', name)}
    for name in ('omni.localcache', 'omni.kvdb'):
        remove_modules(staging / name / 'config/extension.toml', {name})
    shutil.copyfile(work / 'build/sdk_pkg/bin/linux.x86_64/release/libPhysXGpu_64.so',
                    staging / 'omni.physx.foundation/bin/libPhysXGpu_64.so')
    schema = staging / 'omni.usd.schema.physx'
    # Host cp310 schema bindings are an explicitly disclosed official component.
    # Tensor bindings are never replaced by host bindings.
    if (schema / 'pxr').exists():
        raise RuntimeError('Schema target unexpectedly includes cp311 bindings; exclude them before assembly')
    copy_extension(host / 'extsPhysics/omni.usd.schema.physx/pxr', schema / 'pxr')
    gravity_patch(staging / 'omni.physics.tensors/omni/physics/tensors/impl/api.py')
    urdf = work / 'urdf'
    urdf.mkdir()
    urdf_patch = stage_urdf(host, urdf)
    # Kit may resolve its bundled Warp before the venv. Replace only this fresh
    # official installation with the newly compiled Warp, retaining provenance.
    bundled_warp = one([*(host / 'extscache').glob('omni.warp.core-1.5.0*/warp/bin/warp.so'),
                        host / 'exts/omni.warp.core/warp/bin/warp.so'], 'official bundled Warp 1.5.0')
    warp_before = digest(bundled_warp)
    shutil.copyfile(work / 'build/warp/warp/bin/warp.so', bundled_warp)
    required = ['omni.physx/bin/libomni.physx.plugin.so',
        'omni.physx.tensors/bin/libomni.physx.tensors.plugin.so',
        'omni.physics.tensors/bin/libomni.physics.tensors.plugin.so',
        'omni.physx.foundation/bin/libomni.physx.foundation.plugin.so',
        'omni.physx.foundation/bin/libPhysXGpu_64.so',
        'omni.usd.schema.physx/bin/libphysicsSchemaTools.so',
        'omni.usd.schema.physx/bin/libphysxSchema.so',
        'omni.physx.stageupdate/bin/libomni.physx.stageupdate.plugin.so']
    for rel in required:
        if not (staging / rel).is_file():
            raise RuntimeError(f'Missing runtime deliverable: {rel}')
    for name in ('omni.physx', 'omni.physics.tensors', 'omni.convexdecomposition'):
        if not list((staging / name).rglob('*.cpython-310-*.so')):
            raise RuntimeError(f'Missing freshly compiled cp310 binding: {name}')
    for path in staging.rglob('*'):
        if path.is_symlink() or path.name == 'extension.gen.toml' or 'cpython-311' in path.name:
            raise RuntimeError(f'Unexpected runtime link or cp311 metadata: {path}')
    exclusive_json(work / 'assembly.json', {'extensions': provenance,
        'native_sha256': {str(p.relative_to(staging)): digest(p) for p in staging.rglob('*.so')},
        'urdf_original_toml_sha256': urdf_patch['manifest']['before_sha256'],
        'headless_urdf_patch': urdf_patch, 'uses_native_asset_converter': True,
        'bundled_warp': {'path': str(bundled_warp), 'before_sha256': warp_before,
                         'after_sha256': digest(bundled_warp)}, 'runtime_load_verified': False})


if __name__ == '__main__':
    main()
