import warp as wp
from newton import Gaussian
from split_kernel import Scene, hit, walk, field, power, diffuse, environment

wp.set_module_options({"max_unroll": 2})


@wp.kernel
def group(
    orig: wp.array(dtype=wp.vec3),
    dirs: wp.array(dtype=wp.vec3),
    center: wp.vec3,
    keys: wp.array(dtype=int),
    ids: wp.array(dtype=int),
):
    i = wp.tid()
    d = dirs[i]
    o = orig[i] - center
    closest = o - wp.min(0.0, wp.dot(o, d)) * d
    x = int(wp.clamp(closest[0] * 32.0 + 512.0, 0.0, 1023.0))
    y = int(wp.clamp(closest[1] * 32.0 + 512.0, 0.0, 1023.0))
    z = int(wp.clamp(closest[2] * 32.0 + 512.0, 0.0, 1023.0))
    keys[i] = x * 1048576 + y * 1024 + z
    ids[i] = i


@wp.kernel
def lookup(
    sc: Scene,
    orig: wp.array(dtype=wp.vec3),
    dirs: wp.array(dtype=wp.vec3),
    weights: wp.array(dtype=float),
    bounds: wp.array(dtype=float),
    kinds: wp.array(dtype=int),
    normals: wp.array(dtype=wp.vec3),
):
    i = wp.tid()
    if weights[i] > 0.0:
        kind, t, n = hit(sc, orig[i], dirs[i])
        bounds[i] = t
        kinds[i] = kind
        normals[i] = n


@wp.kernel
def ordered_field(
    data: Gaussian.Data,
    orig: wp.array(dtype=wp.vec3),
    dirs: wp.array(dtype=wp.vec3),
    weights: wp.array(dtype=float),
    bounds: wp.array(dtype=float),
    ids: wp.array(dtype=int),
    sorted_rays: int,
    rgb: wp.array(dtype=wp.vec3),
    tr: wp.array(dtype=float),
):
    j = wp.tid()
    i = j
    if sorted_rays != 0:
        i = ids[j]
    if weights[i] > 0.0:
        c, a = field(data, orig[i], dirs[i], bounds[i])
        rgb[i] = c
        tr[i] = a


@wp.kernel
def finish(
    sc: Scene,
    data: Gaussian.Data,
    pixels: wp.array(dtype=int),
    orig: wp.array(dtype=wp.vec3),
    dirs: wp.array(dtype=wp.vec3),
    weights: wp.array(dtype=float),
    samples: wp.array3d(dtype=wp.vec3),
    bounds: wp.array(dtype=float),
    kinds: wp.array(dtype=int),
    normals: wp.array(dtype=wp.vec3),
    rgb: wp.array(dtype=wp.vec3),
    tr: wp.array(dtype=float),
):
    i = wp.tid()
    pixel = pixels[i // 4]
    y = pixel // samples.shape[2]
    x = pixel % samples.shape[2]
    result = wp.vec3(0.0)
    if weights[i] > 0.0:
        kind = kinds[i]
        value = power(rgb[i], 2.2)
        trans = wp.pow(tr[i], 2.2)
        if trans >= 0.0001:
            if kind == 0:
                value = value + trans * power(environment(sc.tex, dirs[i], sc.yaw), 2.2)
            elif kind == 3 or (kind == 1 and sc.ior == 0.0):
                value = value + trans * power(
                    diffuse(sc, orig[i] + dirs[i] * bounds[i], normals[i], kind), 2.2
                )
            else:
                v, k, z = walk(sc, data, orig[i], dirs[i], False, pixel, i % 4, 6)
                value = v
        result = weights[i] * value
    samples[i % 4, y, x] = result
