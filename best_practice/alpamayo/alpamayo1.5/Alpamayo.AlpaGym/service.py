#!/usr/bin/env python3
"""Six isolated services using frozen compatibility bridges; never take over shared services."""
import argparse
import logging
import os
from pathlib import Path
import runpy
import sys

BP = Path('/opt/alpagym/sources/runtime')
sys.path.insert(0, str(BP))
PORTS = {'physics': 17002, 'renderer': 18080, 'bridge': 18081,
         'controller': 16005, 'driver': 16789, 'runtime': 50157}
SCENES = '/assets/scenes/*/*.usdz'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('kind', choices=set(PORTS) - {'renderer'})
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    if not root.is_relative_to(BP / 'recipe_runs'):
        raise RuntimeError("Service artifacts must stay within this recipe's output mount")
    root.mkdir(parents=True, exist_ok=True)
    kind = args.kind
    if kind == 'physics':
        from _run_runtime import _patch_rig, _patch_traffic
        _patch_rig()
        _patch_traffic()
        from alpasim_physics.server import main as physics_main
        physics_main(['--artifact-glob', SCENES, '--host', 'localhost', '--port', str(PORTS[kind]),
                      '--use-ground-mesh', '1', '--log-level', 'INFO'])
    elif kind == 'bridge':
        import grpc
        import _sensorsim_bridge as bridge
        bridge._backend_channel.close()
        bridge.LISTEN_HOST, bridge.LISTEN_PORT = '127.0.0.1', PORTS[kind]
        bridge.BACKEND = f'127.0.0.1:{PORTS["renderer"]}'
        bridge._backend_channel = grpc.insecure_channel(bridge.BACKEND)
        bridge.serve()
    elif kind == 'controller':
        from _run_controller import _StubFinder
        sys.meta_path.insert(0, _StubFinder())
        (root / 'controller_out').mkdir(exist_ok=True)
        sys.argv = ['alpasim_controller.server', f'--port={PORTS[kind]}',
                    f'--log_dir={root / "controller_out"}', '--log-level=INFO',
                    f'--config={BP / "alpasim_gen/controller-config.yaml"}']
        runpy.run_module('alpasim_controller.server', run_name='__main__')
    elif kind == 'driver':
        from _run_manual_driver import _StubFinder
        sys.meta_path.insert(0, _StubFinder())
        os.environ.update(SDL_VIDEODRIVER='dummy', SDL_AUDIODRIVER='dummy', PYGAME_HIDE_SUPPORT_PROMPT='1')
        from omegaconf import OmegaConf
        from alpasim_driver.main import DriverConfig, serve
        cfg = OmegaConf.merge(OmegaConf.structured(DriverConfig),
                              OmegaConf.load(BP / 'alpasim_gen/driver-config.yaml'),
                              {'host': '127.0.0.1', 'port': PORTS[kind], 'output_dir': str(root / 'driver_out')})
        Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)
        logging.basicConfig(level=logging.INFO)
        serve(cfg)
    else:
        from _run_runtime import _patch_rig, _patch_traffic, _patch_physics, _patch_sensorsim_scene_url
        from _a15_gt_window import install_runtime_terminal_patch
        for fn in (_patch_rig, _patch_traffic, _patch_physics, _patch_sensorsim_scene_url,
                   install_runtime_terminal_patch):
            fn()
        sys.argv = ['alpasim_runtime.simulate', f'--user-config={root / "user-config.yaml"}',
                    f'--network-config={root / "network-config.yaml"}', f'--log-dir={root / "runtime_out"}',
                    '--log-level=INFO', f'--eval-config={BP / "alpagym_gen/eval-config.yaml"}',
                    '--serve', f'--listen-address=[::]:{PORTS[kind]}']
        print('recipe runtime: n_sim_steps=57 valid_steps=40; GT v2 terminal-state submission enabled', flush=True)
        runpy.run_module('alpasim_runtime.simulate', run_name='__main__')


if __name__ == '__main__':
    main()
