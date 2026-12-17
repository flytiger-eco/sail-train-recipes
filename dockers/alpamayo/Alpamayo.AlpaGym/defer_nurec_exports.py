"""M890 gRPC only: load the optional reconstruction and video dependencies on use."""
import hashlib
from pathlib import Path


def defer(path, digest, statement, anchor):
    p = Path(path)
    if hashlib.sha256(p.read_bytes()).hexdigest() != digest:
        raise ValueError(f'Unexpected NuRec source: {p}')
    code = p.read_text()
    if code.count(statement) != 1 or code.count(anchor) != 1:
        raise ValueError(f'Unexpected optional import layout: {p}')
    code = code.replace(statement + '\n', '', 1)
    code = code.replace(anchor, '    ' + statement + '\n\n' + anchor, 1)
    code = '# Modified for M890: defer optional export imports until requested.\n' + code
    compile(code, str(p), 'exec')
    p.write_text(code)


if __name__ == '__main__':
    defer('nurec/utils/io/mesh.py',
          '02b81da99f6b4815027e5f58eac9293edb75d8c80f11015bfc6db98e2f738c98',
          'from poisson_recon import reconstruct_surface', '    logger.info("Estimating normal vectors")')
    defer('nurec/utils/io/export/render.py',
          '3950364233e2c8f696dcb4c0c3cf29c125de482b851a6cd51637288b382075df',
          'from imageio_ffmpeg import get_codec_config', '    image_files = sorted(image_dir.glob("*." + image_extension))')
