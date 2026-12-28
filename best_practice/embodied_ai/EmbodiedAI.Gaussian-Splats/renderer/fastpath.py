import warp as wp
from ordering import key


@wp.kernel
def reduce_rgb(src: wp.array2d(dtype=wp.vec3), dst: wp.array2d(dtype=wp.vec3), rank: int, parts: int):
    y, x = wp.tid()
    j = 2 * (y * parts + rank)
    i = 2 * x
    dst[y, x] = (src[j, i] + src[j, i + 1] + src[j + 1, i] + src[j + 1, i + 1]) * 0.25


@wp.kernel
def candidates(
    orig: wp.array(dtype=wp.vec3),
    dirs: wp.array(dtype=wp.vec3),
    weights: wp.array(dtype=float),
    bounds: wp.array(dtype=float),
    low: wp.vec3,
    high: wp.vec3,
    center: wp.vec3,
    keys: wp.array(dtype=int),
    ids: wp.array(dtype=int),
    counter: wp.array(dtype=int),
    rgb: wp.array(dtype=wp.vec3),
    tr: wp.array(dtype=float),
    mode: int,
):
    i = wp.tid()
    if weights[i] <= 0.0:
        return
    rgb[i] = wp.vec3(0.0)
    tr[i] = 1.0
    q = orig[i]
    d = dirs[i]
    near = float(0.0)
    far = bounds[i]
    for axis in range(3):
        if wp.abs(d[axis]) > 1.0e-10:
            a = (low[axis] - q[axis]) / d[axis]
            b = (high[axis] - q[axis]) / d[axis]
            near = wp.max(near, wp.min(a, b))
            far = wp.min(far, wp.max(a, b))
    if far < near:
        return
    j = wp.atomic_add(counter, 0, 1)
    o = q - center
    p = o - wp.min(0.0, wp.dot(o, d)) * d
    x = int(wp.clamp(p[0] * 32.0 + 512.0, 0.0, 1023.0))
    y = int(wp.clamp(p[1] * 32.0 + 512.0, 0.0, 1023.0))
    z = int(wp.clamp(p[2] * 32.0 + 512.0, 0.0, 1023.0))
    keys[j] = x * 1048576 + y * 1024 + z
    if mode > 0:
        keys[j] = key(p, d, mode)
    ids[j] = i
