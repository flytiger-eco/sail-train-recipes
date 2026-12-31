"""Apply the AOT half-surface guard to SlangTorch's runtime collector as well."""
from pathlib import Path
import build_shaders
import setup_image as setup

TARGET = Path('/opt/nurec-python/slangtorch/slangtorch.py')
SHA = 'ec42123b56e5cd0961196edce9ab706d7a3b3b9ab9ea126971d1e99b230721b6'
ANCHOR = '    deps = parseDepfile(depFile)'
HOOK = r'''    # Modified for M890: guard unused CUDA surface overloads for NuRec collector JIT.
    if targetMode == 'cuda' and os.path.basename(outputFile).startswith('collector_'):
        from pathlib import Path as _Path
        import re as _re
        _file = _Path(outputFile)
        _src = _file.read_text()
        _header = _Path('/opt/alpamayo-alpagym/workspace/nurec-components/sources/slang/prelude/slang-cuda-prelude.h').read_text()
        if not _src.startswith(_header):
            raise RuntimeError('Unexpected collector JIT prelude')
        _body = _src[len(_header):]
        if _re.search(r'\b(?:surf\w*|tex\w*|cudaSurfaceObject_t|CUsurfObject)\b', _body):
            raise RuntimeError('Collector JIT requires unsupported surfaces')
        _file.write_text('#define SLANG_PPU_NO_HALF_SURFACE 1\n#include "/opt/nurec-python/collector-prelude.h"\n' + _body)
'''


if __name__ == '__main__':
    text = TARGET.read_text()
    if setup.sha(TARGET) != SHA or text.count(ANCHOR) != 1:
        raise ValueError('Unexpected SlangTorch source')
    header = setup.RECIPE/'workspace/nurec-components/sources/slang/prelude/slang-cuda-prelude.h'
    (TARGET.parent.parent/'collector-prelude.h').write_text(build_shaders.guarded_prelude(header.read_text()))
    text = text.replace(ANCHOR, HOOK+ANCHOR)
    compile(text, str(TARGET), 'exec')
    TARGET.write_text(text)
