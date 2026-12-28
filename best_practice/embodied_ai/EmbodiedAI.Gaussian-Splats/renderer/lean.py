import warp as wp
from newton import Gaussian
from split_kernel import Scene, walk, power, diffuse, environment

wp.set_module_options({"max_unroll": 2})

from split_kernel import radiance, ray_gsplat_hit_response


@wp.func
def lean(data: Gaussian.Data, o: wp.vec3, d: wp.vec3, bound: float):
    # Inverse of this scene's splat transform (180 degrees about X).
    eye = wp.vec3(o[0], 0.58 - o[1], -o[2])
    ray = wp.vec3(d[0], -d[1], -d[2])
    front = ray
    hits = wp.vector(length=48, dtype=wp.float32)
    ids = wp.vector(length=48, dtype=wp.int32)
    count = int(0)
    idx = int(0)
    limit = float(bound)
    query = wp.bvh_query_ray(data.bvh_id, eye, ray)
    while wp.bvh_query_next(query, idx, limit):
        a, t = ray_gsplat_hit_response(
            data.transforms[idx],
            data.scales[idx],
            data.opacities[idx],
            data.min_response,
            data.sorting_mode,
            eye,
            ray,
            front,
            limit,
        )
        if t > 0.0:
            j = wp.min(count, 47)
            while j > 0:
                if hits[j - 1] <= t:
                    break
                hits[j] = hits[j - 1]
                ids[j] = ids[j - 1]
                j = j - 1
            hits[j] = t
            ids[j] = idx
            count = wp.min(count + 1, 48)
            if count == 48:
                limit = hits[47]
    rgb = wp.vec3(0.0)
    trans = float(1.0)
    for k in range(count):
        i = ids[k]
        opacity, dist = ray_gsplat_hit_response(
            data.transforms[i],
            data.scales[i],
            data.opacities[i],
            data.min_response,
            data.sorting_mode,
            eye,
            ray,
            front,
            bound,
        )
        c = radiance(data.sh_coeffs, i, ray)
        rgb = rgb + wp.max(c, wp.vec3(0.0)) * (trans * opacity)
        trans = trans * (1.0 - opacity)
        if trans < 0.001:
            break
    return rgb, trans


@wp.kernel
def query_lean(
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
        c, a = lean(data, orig[i], dirs[i], bounds[i])
        rgb[i] = c
        tr[i] = a


@wp.kernel
def simple(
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
    ids: wp.array(dtype=int),
    num: wp.array(dtype=int),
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
                j = wp.atomic_add(num, 0, 1)
                ids[j] = i
                return
        result = weights[i] * value
    samples[i % 4, y, x] = result


@wp.kernel
def bounced(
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
    ids: wp.array(dtype=int),
    num: wp.array(dtype=int),
):
    i = ids[wp.tid()]
    pixel = pixels[i // 4]
    y = pixel // samples.shape[2]
    x = pixel % samples.shape[2]
    v, k, z = walk(sc, data, orig[i], dirs[i], False, pixel, i % 4, 6)
    samples[i % 4, y, x] = weights[i] * v
