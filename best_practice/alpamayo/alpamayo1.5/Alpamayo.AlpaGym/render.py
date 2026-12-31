"""Serve the freshly built M890 NuRec renderer on the container loopback interface."""
import sys
from pathlib import Path

from nurec.grpc import serve

if __name__ == '__main__':
    source = Path('/opt/alpamayo-alpagym/workspace/sources/nurec')
    if not Path(serve.__file__).resolve().is_relative_to(source):
        raise RuntimeError('NuRec was imported outside the source build')
    print('SOURCE_RENDERER', serve.__file__, flush=True)
    sys.argv[1:] = ['--host', '127.0.0.1', '--port', '18080', '--renderer', 'gsplat',
                    '--max-workers', '4', '--enable-editing-actors',
                    '--artifact-glob', '/assets/scenes/*/*.usdz']
    serve.serve_grpc()
