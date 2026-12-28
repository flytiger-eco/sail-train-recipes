#!/bin/bash
set -eu
cd "$b/5.3/scripts/addons_core/cycles/source"
mkdir -p /tmp/include/util
# The PPU compiler already supplies the four float/int bit casts.
python3 - <<'PY'
from pathlib import Path
p=Path('util/math_base.h')
s=p.read_text()
key='#  ifndef __HIP__\nccl_device_inline int __float_as_int'
assert s.count(key)==1
Path('/tmp/include/util/math_base.h').write_text(s.replace(key,'#  if 0\nccl_device_inline int __float_as_int'))
PY
nvcc -std=c++17 -arch=sm_89 --cubin --use_fast_math -I/tmp/include -I. kernel/device/cuda/kernel.cu -o /out/ppu.cubin
python3 - <<'PY'
from pathlib import Path
import ctypes as c
z=c.CDLL('libzstd.so.1')
s=Path('/out/ppu.cubin').read_bytes()
buf=c.create_string_buffer(z.ZSTD_compressBound(len(s)))
n=z.ZSTD_compress(buf,len(buf),s,len(s),3)
assert n>0 and not z.ZSTD_isError(n)
Path('/out/ppu.cubin.zst').write_bytes(buf.raw[:n])
PY
