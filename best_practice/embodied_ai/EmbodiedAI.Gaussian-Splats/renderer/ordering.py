import warp as wp


@wp.func
def spread(v: int):
    x = (v | (v << 16)) & 0x030000FF
    x = (x | (x << 8)) & 0x0300F00F
    x = (x | (x << 4)) & 0x030C30C3
    return (x | (x << 2)) & 0x09249249


@wp.func
def morton(p: wp.vec3):
    x = int(wp.clamp(512.0 + p[0] * 256.0, 0.0, 1023.0))
    y = int(wp.clamp(512.0 + p[1] * 256.0, 0.0, 1023.0))
    z = int(wp.clamp(512.0 + p[2] * 256.0, 0.0, 1023.0))
    return (spread(x) << 2) | (spread(y) << 1) | spread(z)


@wp.func
def key(p: wp.vec3, d: wp.vec3, mode: int):
    pos = morton(p)
    if mode == 1:
        return pos
    dr = morton(d * 1.99)
    if mode == 2:
        return ((pos >> 15) << 15) | (dr >> 15)
    if mode == 3:
        return ((dr >> 21) << 21) | (pos >> 9)
    if mode == 4:
        return ((pos >> 21) << 21) | ((dr >> 21) << 12) | ((pos >> 9) & 4095)
    return ((pos >> 12) << 12) | (dr >> 18)
