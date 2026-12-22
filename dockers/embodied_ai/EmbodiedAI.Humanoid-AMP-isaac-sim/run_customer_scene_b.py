#!/usr/bin/env python3
"""AMP validation: isolated directories, independent host control, and two real three-network update runs."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import types
from datetime import datetime, timezone


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


VENDOR_LIBRARIES = {'libprotobuf.so.26.0.0', 'libprotoc.so.26.0.0', 'libgrpc++.so.1.64.3',
                    'libomni.datastore.ext.plugin.so', 'libcarb.datastore.plugin.so'}


def capture_vendor_libraries(out):
    """Record control libraries loaded by this process without changing the frozen probe or raw logs."""
    target = out / 'loaded_libraries.json'
    rows = json.loads(target.read_text())
    recorded = {row['path'] for row in rows}
    for line in Path('/proc/self/maps').read_text().splitlines():
        fields = line.split()
        if fields and fields[-1].startswith('/'):
            path = Path(fields[-1])
            if path.name in VENDOR_LIBRARIES and str(path) not in recorded:
                with path.open('rb') as stream:
                    sha = hashlib.file_digest(stream, 'sha256').hexdigest()
                rows.append({'path': str(path), 'bytes': path.stat().st_size, 'sha256': sha,
                             'audit_adapter': 'Current-process maps audit; no dependency on historical host results'})
                recorded.add(str(path))
    save(target, rows)


def populate_dependency_view(view, pulls, amp):
    """Create this run's links to actual cache targets, retaining official package-id links."""
    cache = (amp / 'kit_registry_cache').resolve()
    for row in pulls:
        src = Path(row['path']).resolve()
        assert src.is_relative_to(amp.resolve()) and (src / 'config/extension.toml').is_file(), 'Extension source is outside the workspace or lacks configuration'
        if src.is_relative_to(cache):
            name = re.sub(r'-[0-9a-f]{16}-', '-', row['package_id'], count=1)
            assert name and Path(name).name == name and name not in ('.', '..'), 'Invalid extension package ID'
            link = view / name
            if not link.exists():
                link.symlink_to(src, target_is_directory=True)
            assert link.resolve() == src, 'Conflicting extension symlink target'
    assert list(view.glob('omni.usd.libs-*')), 'Dependency closure is missing omni.usd.libs'


def normalize_kit_paths(argv, amp, out):
    """Use declared-version links for explicit loop paths rather than cache hashes as extension IDs."""
    import tomllib
    cache = amp / 'kit_registry_cache/v2'
    view = out / 'registry_view'
    view.mkdir(exist_ok=True)
    result = []
    changes = []
    index = 0
    while index < len(argv):
        option = argv[index]
        if option in ('--ext-folder', '--ext-path') and index + 1 < len(argv):
            path = Path(argv[index + 1])
            if option == '--ext-folder' and path == cache:
                changes.append({'option': option, 'from': str(path), 'to': str(view)})
                result.extend((option, str(view)))
                index += 2
                continue
            if option == '--ext-path' and path.parent == cache:
                metadata = tomllib.loads((path / 'config/extension.toml').read_text())
                version = metadata['package']['version']
                name = re.sub(r'-[0-9a-f]{16}$', '', path.name)
                assert name == 'omni.kit.loop-default' and re.fullmatch(r'\d+\.\d+\.\d+(?:[-+][\w.]+)?', version)
                link = view / f'{name}-{version}'
                if not link.exists():
                    link.symlink_to(path, target_is_directory=True)
                assert link.resolve() == path.resolve(), 'Conflicting loop symlink target'
                changes.append({'option': option, 'from': str(path), 'to': str(view),
                                'collection_link': str(link)})
                result.extend(('--ext-folder', str(view)))
                index += 2
                continue
        result.append(option)
        index += 1
    save(out / 'kit_path_adapter.json', {'changes': changes, 'argv': result,
         'boundary': 'Do not rename/rewrite download caches or change extension declarations or solver results'})
    return result


def attach_kit_shutdown(app, out):
    """Release Kit telemetry Python hooks before framework unload, retaining native shutdown."""
    original_shutdown = app.shutdown

    def ordered_shutdown():
        import gc
        import weakref
        telemetry = sys.modules.get('omni.kit.app._impl.telemetry_helpers')
        audit = {'adapter': 'Release telemetry hooks before the original KitApp.shutdown',
                 'module_loaded': telemetry is not None, 'hooks_before': [],
                 'live_hooks_after_release': 0, 'original_shutdown_called': False}
        refs = []
        if telemetry is not None:
            hooks = telemetry._telemetry_hook
            if hooks is not None:
                assert isinstance(hooks, tuple), 'Kit telemetry hook type differs from the audited version'
                audit['hooks_before'] = [type(h).__name__ for h in hooks]
                refs = [weakref.ref(h) for h in hooks]
            hooks = None
            telemetry._telemetry_hook = None
            telemetry._telemetry_module = None
            telemetry._initialize_telemetry.cache_clear()
            gc.collect()
            audit['live_hooks_after_release'] = sum(ref() is not None for ref in refs)
            assert audit['live_hooks_after_release'] == 0, 'Telemetry hooks remain referenced; refusing framework unload'
        save(out / 'kit_shutdown_order.json', audit)
        audit['original_shutdown_called'] = True
        save(out / 'kit_shutdown_order.json', audit)
        code = original_shutdown()
        audit['shutdown_code'] = code
        audit['hook_recreated_during_shutdown'] = telemetry is not None and telemetry._telemetry_hook is not None
        save(out / 'kit_shutdown_order.json', audit)
        assert not audit['hook_recreated_during_shutdown'], 'Telemetry hook was recreated during Kit shutdown'
        return code

    app.shutdown = ordered_shutdown
    return app


def check_device(args):
    """Match the container index to the host-confirmed UUID and reject busy cards; no default exclusions."""
    assert args.gpu is not None and args.gpu >= 0, 'Explicitly specify the container PPU index'
    pattern = r'(?:GPU|PPU)-[0-9a-fA-F-]+'
    assert args.gpu_uuid and re.fullmatch(pattern, args.gpu_uuid), 'Provide the host-confirmed target UUID'
    if args.reserved_gpu_uuid is not None:
        assert re.fullmatch(pattern, args.reserved_gpu_uuid), 'Invalid explicitly reserved card UUID'
        assert args.gpu_uuid != args.reserved_gpu_uuid, 'Target matches an explicitly caller-reserved card; refusing use'
    row = subprocess.check_output(['ppu-smi', '-i', str(args.gpu),
        '--query-ppu=uuid,pci.bus_id,memory.used,utilization.ppu',
        '--format=csv,noheader,nounits'], text=True).strip()
    uuid, pci, used, util = [value.strip() for value in row.split(',')]
    assert uuid == args.gpu_uuid, f'Container index does not match the host target UUID: {uuid}'
    apps = subprocess.check_output(['ppu-smi', '-i', str(args.gpu),
        '--query-compute-apps=pid', '--format=csv,noheader,nounits'], text=True).strip()
    assert int(util) == 0 and not apps, f'Card is busy; refusing to preempt it: {row}; {apps}'
    return {'container_index': args.gpu, 'uuid': uuid, 'pci': pci,
            'memory_used_mib': int(used), 'utilization': int(util), 'compute_apps': apps,
            'reserved_host_gpu_uuid': args.reserved_gpu_uuid}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    # PPU is the public entry; retain gpu attributes/aliases for frozen-probe compatibility.
    parser.add_argument('--ppu', '--gpu', dest='gpu', type=int)
    parser.add_argument('--ppu-uuid', '--gpu-uuid', dest='gpu_uuid', help='Host-confirmed target card UUID')
    parser.add_argument('--reserved-ppu-uuid', '--reserved-gpu-uuid', dest='reserved_gpu_uuid', help='Optional caller-reserved UUID; no card is excluded by default')
    parser.add_argument('--child-mode', choices=['deps', 'hostdeps', 'amp'])
    parser.add_argument('--out', type=Path)
    parser.add_argument('--native-backtrace', action='store_true', help='Record the native exit stack with gdb; normal exit is still required')
    args = parser.parse_args()
    root = Path(os.environ['ROOT']).resolve()
    amp = root / 'ppu_work/physx_amp_20261120'
    envfile = amp / 'customer/env.sh'
    config = dict(line.split('=', 1) for line in envfile.read_text().splitlines() if '=' in line and not line.startswith('#'))
    frozen = amp / 'probe_kit_gpu.py'
    if args.child_mode:
        # Leave the frozen file unchanged; map only the checkpoint directory to this run.
        source = frozen.read_text()
        old = "Path('/cpfs/models/humanoid_amp_gate')"
        assert source.count(old) == 1
        source = source.replace(old, "(Path(os.environ['MODEL_ROOT']) / out.parent.name)")
        ast.parse(source)
        mod = types.ModuleType('customer_amp_runtime')
        mod.__file__ = str(frozen)
        exec(compile(source, str(frozen), 'exec'), mod.__dict__)
        original_loaded_libraries = mod.loaded_libraries

        def audited_loaded_libraries(out):
            original_loaded_libraries(out)
            capture_vendor_libraries(out)

        mod.loaded_libraries = audited_loaded_libraries
        original_start = mod.start_isolated_kit

        def ordered_start(ns, rep):
            sys.path.insert(0, str(ns.kit_root.resolve()))
            import kit_app
            original_startup = kit_app.KitApp.startup

            def canonical_startup(app, argv):
                return original_startup(app, normalize_kit_paths(argv, amp, ns.out))

            kit_app.KitApp.startup = canonical_startup
            try:
                app = original_start(ns, rep)
            finally:
                kit_app.KitApp.startup = original_startup
            return attach_kit_shutdown(app, ns.out)

        mod.start_isolated_kit = ordered_start
        ns = argparse.Namespace(mode=args.child_mode, amp_check='train', drive_compat='angular',
                                sim_device='cuda:0', precision_steps=32, precision_ref=None,
                                kit_root=Path(config['KIT']), extension_root=Path(config['EXT']),
                                dependency_root=Path(config['DEP']) if config.get('DEP') and args.child_mode != 'deps' else None,
                                gpu=args.gpu, native_backtrace=False, out=args.out, child=True)
        return mod.child(ns)
    if os.environ.get('OMNI_KIT_ACCEPT_EULA', '').lower() not in ('y', 'yes', '1'):
        raise RuntimeError('The caller must explicitly accept the Kit EULA for this run')
    import fcntl
    lock = (amp / 'customer/verify.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    model_root = Path(os.environ.get('MODEL_ROOT', '/cpfs/models/EmbodiedAI.Humanoid-AMP-isaac-sim/' + root.name)).resolve()
    assert model_root.is_relative_to('/cpfs/models'), 'Local model weights must be stored under /cpfs/models'
    os.environ['MODEL_ROOT'] = str(model_root)
    assert not sys.flags.optimize, 'Python -O is not allowed'
    device = check_device(args)
    out = args.out or amp / 'customer/runs' / datetime.now(timezone.utc).strftime('verify_%Y%m%dT%H%M%S%fZ')
    out = out.resolve()
    assert out.is_relative_to(root), 'Output must be inside the isolated ROOT'
    out.mkdir(parents=True, exist_ok=False)
    report = {'schema': 'customer_amp_verify_v1', 'gpu_before': device, 'compute_apps_before': device['compute_apps'],
              'frozen_probe_sha256': hashlib.sha256(frozen.read_bytes()).hexdigest(),
              'runtime_adapter': 'Checkpoint path mapping; maps library audit; telemetry hook release; canonical cache paths; frozen file unchanged',
              'runtime_adapter_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'model_root': str(model_root),
              'training_runs': [], 'training_gate_pass': False, 'effect_verified': False,
              'boundary': 'Two-environment 32-step updates do not prove walking, convergence, cross-card accuracy, or throughput'}
    save(out / 'summary.json', report)

    def run(mode, label):
        check_device(args)
        target = out / label
        target.mkdir()
        env = os.environ.copy()
        for key in ('PYTHONPATH', 'ISAAC_PATH', 'CARB_APP_PATH'):
            env.pop(key, None)
        for key, folder in {'HOME': 'home', 'XDG_CACHE_HOME': 'cache', 'XDG_CONFIG_HOME': 'config', 'XDG_DATA_HOME': 'data', 'TMPDIR': 'tmp'}.items():
            (target / folder).mkdir()
            env[key] = str(target / folder)
        env.update(CUDA_VISIBLE_DEVICES=str(args.gpu), OMNI_KIT_ALLOW_ROOT='1', OMP_NUM_THREADS='2',
                   OPENBLAS_NUM_THREADS='2', PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1',
                   PYTHONFAULTHANDLER='1', ROOT=str(root), CARB_APP_PATH=config['KIT'])
        env['LD_LIBRARY_PATH'] = ':'.join((config['KIT'], config['HOSTLIB'], '/usr/local/PPU_SDK/CUDA_SDK/lib64'))
        text = '[package]\ntitle = "Isolated AMP validation"\nversion = "0.1.0"\n[dependencies]\n"omni.kit.loop" = {}\n'
        if mode == 'deps':
            text += ('\n[settings.exts."omni.kit.registry.nucleus"]\n'
                     f'cachePath = "{amp}/kit_registry_cache"\ncachePrune.enabled = false\ntryBothHttpAndHttps = false\n'
                     '\n[settings.exts."omni.kit.registry.nucleus".registries]\n'
                     "'++' = [{ name = \"isaacsim/prod/6.0\", url = \"https://ovextensionsprod.blob.core.windows.net/exts/isaacsim/prod/6.0/shared\" }]\n")
        (target / 'probe.kit').write_text(text)
        command = ['/usr/local/bin/python3', str(Path(__file__).resolve()), '--ppu', str(args.gpu),
                   '--child-mode', mode, '--out', str(target)]
        if args.native_backtrace:
            command = ['gdb', '--batch', '--return-child-result', '-ex', 'set pagination off',
                       '-ex', 'set print thread-events off', '-ex', 'set disable-randomization off',
                       '-ex', 'run', '-ex', 'python gdb.execute("bt 40") if gdb.selected_thread() else None',
                       '--args'] + command
        start = time.monotonic()
        with (target / 'stdout.log').open('w') as log:
            proc = subprocess.Popen(command, env=env, cwd=target, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                proc.wait(timeout=900 if mode == 'deps' else 240)
            except subprocess.TimeoutExpired:
                import signal
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
        child = json.loads((target / 'child.json').read_text()) if (target / 'child.json').exists() else {}
        result = {'command': command, 'returncode': proc.returncode, 'elapsed_s': time.monotonic() - start, 'child': child}
        save(target / 'result.json', result)
        print(label, proc.returncode, child.get('phase'), child.get('error'), flush=True)
        return target, result

    dep_run, deps = run('deps', 'deps')
    child = deps['child']
    assert deps['returncode'] == 0 and child.get('shutdown_code') == 0 and 'shutdown_error' not in child, deps
    assert child.get('solve_success') and child.get('functional_pass'), deps
    assert child.get('pulls') and all(p['success'] for p in child['pulls']), deps
    view = dep_run / 'data/ov/data/Kit/probe/0.1/exts/3'
    view.mkdir(parents=True, exist_ok=True)
    populate_dependency_view(view, child['pulls'], amp)
    config['DEP'] = str(view)
    # This is a generated machine-readable environment artifact; no source is modified.
    envfile.write_text(''.join(f'{k}={v}\n' for k, v in config.items()))
    baseline, host = run('hostdeps', 'hostdeps')
    hc = host['child']
    assert host['returncode'] == 0 and hc.get('functional_pass') and hc.get('shutdown_code') == 0, host
    assert hc.get('torch_imported') is False and hc.get('physx_enabled') is False, host
    pattern = r'^E0000\s+\S+\s+\d+ descriptor_database\.cc:633\] File already exists in database: grpc/health/v1/health\.proto$'
    names = VENDOR_LIBRARIES

    def errors(path):
        return [line for line in (path / 'stdout.log').read_text(errors='replace').splitlines()
                if '[Error]' in line or '[Fatal]' in line or 'Traceback' in line or re.match(r'^[EF]\d{4}\s', line)]

    def identity(path):
        selected = [r for r in json.loads((path / 'loaded_libraries.json').read_text()) if Path(r['path']).name in names]
        result = {Path(r['path']).name: r['sha256'] for r in selected}
        assert len(selected) == len(result), 'Do not overwrite distinct same-name host libraries in the identity dictionary'
        return result

    baseline_errors = errors(baseline)
    assert len(baseline_errors) <= 1 and all(re.fullmatch(pattern, e) for e in baseline_errors), baseline_errors
    for n in (1, 2):
        target, result = run('amp', f'train_{n}')
        c = result['child']
        es = errors(target)
        known = [e for e in es if re.fullmatch(pattern, e)]
        same = identity(target) == identity(baseline) and len(identity(baseline)) == len(names)
        qualified = (result['returncode'] == 0 and c.get('functional_pass') is True
                     and c.get('completed_steps') == 388 and c.get('shutdown_code') == 0
                     and 'shutdown_error' not in c and c.get('all_joint_drives_verified') is True
                     and c.get('training_update_verified') is True
                     and (not es or (same and len(baseline_errors) == 1 and len(known) == 1 and es == known)))
        row = {'path': str(target), 'qualified_pass': qualified, 'strict_pass': qualified and not es,
               'error_lines': es, 'vendor_library_identity_matches': same, 'elapsed_s': result['elapsed_s'],
               'training_audit': c.get('training_audit')}
        report['training_runs'].append(row)
        save(out / 'summary.json', report)
        assert qualified, row
    report['training_gate_pass'] = True
    save(out / 'summary.json', report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
