"""Prepare the M890 point-cloud-utils source tree using NuRec's change record."""
from pathlib import Path
import re
import subprocess
import sys

REV = '47b99b66b0efaba5052b1bd347b1e350d0dbd707'
# NuRec pins libigl. Other moving upstream references were resolved for M890.
PINS = {
    '6868413': '68684132e5defbb68d03914e8f243da8eeff95c5',
    'master': '2c21a967e6a48e73fc31b545f3937770a6e3f41a',
    '2.4': '2e5f2681bdeeae1c4a90f541ce2ab7eab60288a6',
    # v2.0.0rc13 has the root tiny_obj_loader.h used by point-cloud-utils.
    'release': '2945a967c5303b2c8c14174117c45f3302591150',
    'v4.3.3': '5730b150471602d6dc02d9b7d8a4a6ce9ceffe16',
    'main': '4b005bbe89777740a4e2756ffd0aa5bb0e187bb4',
}


def prepare(root):
    record = Path('deps/custom_wheels/point-cloud-utils/NUREC_CHANGES.txt').read_text()
    if REV not in record or PINS['6868413'] not in record:
        raise ValueError('Unexpected NuRec point-cloud-utils revisions')
    root.mkdir()
    git = ['git', '-C', str(root)]
    subprocess.run(git+['init', '-q'], check=True)
    subprocess.run(git+['fetch', '--depth=1', 'https://github.com/fwilliams/point-cloud-utils.git', REV], check=True)
    subprocess.run(git+['checkout', '--detach', 'FETCH_HEAD'], check=True)
    if subprocess.check_output(git+['rev-parse', 'HEAD'], text=True).strip() != REV:
        raise ValueError('Wrong point-cloud-utils revision')
    cmake = root/'CMakeLists.txt'
    text = cmake.read_text()
    tags = re.findall(r'GIT_TAG\s+(\S+)', text)
    if len(tags) != 8 or any(tags.count(k)!=1 for k in PINS):
        raise ValueError('Unexpected CMake dependency set')
    for ref in tags:
        pin = PINS.get(ref, ref)
        if not re.fullmatch('[0-9a-f]{40}', pin):
            raise ValueError(ref)
        text = re.sub(r'GIT_TAG\s+'+re.escape(ref)+r'(?=\s)', 'GIT_TAG '+pin, text)
    cmake.write_text(text)
    count = 0
    old = 'PyErr_CheckSignals() != 0'
    for cpp in (root/'src').rglob('*.cpp'):
        code = cpp.read_text()
        if old in code:
            count += code.count(old)
            cpp.write_text(code.replace(old, 'PyGILState_GetThisThreadState() != nullptr && '+old))
    if count != 26:
        raise ValueError(f'Unexpected signal-check count: {count}')
    setup = root/'setup.py'
    contents = setup.read_text()
    if contents.count('version="0.34.0"') != 1:
        raise ValueError('Unexpected version')
    setup.write_text(contents.replace('version="0.34.0"', 'version="0.34.0+nre1.m890"'))
    print('Prepared 26 signal guards and 8 direct CMake revisions')


if __name__ == '__main__':
    prepare(Path(sys.argv[1]))
