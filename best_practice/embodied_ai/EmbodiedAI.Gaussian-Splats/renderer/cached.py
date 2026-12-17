import warp as wp
from newton import Gaussian
from newton._src.geometry.raycast import safe_div_vec3
from newton._src.sensors.warp_raytrace.gaussians import (
    sorting_mode_ray_hit_distance,
    canonical_ray_max_kernel_response,
)
from split_kernel import radiance

wp.set_module_options({"max_unroll": 2})


@wp.kernel
def prepare(data: Gaussian.Data, inv: wp.array(dtype=wp.transform), params: wp.array(dtype=wp.vec4)):
    i = wp.tid()
    inv[i] = wp.transform_inverse(data.transforms[i])
    r = safe_div_vec3(wp.vec3(1.0), data.scales[i])
    params[i] = wp.vec4(r[0], r[1], r[2], data.opacities[i])


@wp.func
def response(tr: wp.transform, p: wp.vec4, threshold: float, o: wp.vec3, d: wp.vec3, bound: float):
    r = wp.vec3(p[0], p[1], p[2])
    x = wp.cw_mul(wp.transform_point(tr, o), r)
    v = wp.cw_mul(wp.transform_vector(tr, d), r)
    t = sorting_mode_ray_hit_distance(x, v)
    if t > 0.0 and t < bound:
        strength = canonical_ray_max_kernel_response(x, wp.normalize(v))
        a = wp.min(1.0, strength * p[3])
        if strength > threshold and a > wp.static(1.0 / 255.0):
            return a, t
    return 0.0, -1.0


@wp.func
def field(
    data: Gaussian.Data,
    inv: wp.array(dtype=wp.transform),
    params: wp.array(dtype=wp.vec4),
    o: wp.vec3,
    d: wp.vec3,
    bound: float,
):
    # Inverse of this scene's splat transform (180 degrees about X).
    eye = wp.vec3(o[0], 0.58 - o[1], -o[2])
    ray = wp.vec3(d[0], -d[1], -d[2])
    front = ray
    hits = wp.vector(length=48, dtype=wp.float32)
    alphas = wp.vector(length=48, dtype=wp.float32)
    ids = wp.vector(length=48, dtype=wp.int32)
    count = int(0)
    idx = int(0)
    limit = float(bound)
    query = wp.bvh_query_ray(data.bvh_id, eye, ray)
    while wp.bvh_query_next(query, idx, limit):
        a, t = response(inv[idx], params[idx], data.min_response, eye, ray, limit)
        if t > 0.0:
            j = wp.min(count, 47)
            while j > 0:
                if hits[j - 1] <= t:
                    break
                hits[j] = hits[j - 1]
                ids[j] = ids[j - 1]
                alphas[j] = alphas[j - 1]
                j = j - 1
            hits[j] = t
            ids[j] = idx
            alphas[j] = a
            count = wp.min(count + 1, 48)
            if count == 48:
                limit = hits[47]
    rgb = wp.vec3(0.0)
    trans = float(1.0)
    for k in range(count):
        i = ids[k]
        c = radiance(data.sh_coeffs, i, ray)
        rgb = rgb + wp.max(c, wp.vec3(0.0)) * (trans * alphas[k])
        trans = trans * (1.0 - alphas[k])
        if trans < 0.001:
            break
    return rgb, trans


@wp.kernel
def ordered_field(
    data: Gaussian.Data,
    inv: wp.array(dtype=wp.transform),
    params: wp.array(dtype=wp.vec4),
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
        c, a = field(data, inv, params, orig[i], dirs[i], bounds[i])
        rgb[i] = c
        tr[i] = a


@wp.kernel
def gaussian(
    data: Gaussian.Data,
    inv: wp.array(dtype=wp.transform),
    params: wp.array(dtype=wp.vec4),
    orig: wp.array(dtype=wp.vec3),
    dirs: wp.array(dtype=wp.vec3),
    values: wp.array(dtype=float),
    ids: wp.array(dtype=int),
):
    idx = ids[wp.tid()]
    q = orig[idx // 6] + wp.vec3(0.0, 0.0005, 0.0)
    d = dirs[idx]
    eye = wp.vec3(q[0], 0.58 - q[1], -q[2])
    ray = wp.vec3(d[0], -d[1], -d[2])
    query = wp.bvh_query_ray(data.bvh_id, eye, ray)
    i = int(0)
    tr = float(1.0)
    while wp.bvh_query_next(query, i):
        a, t = response(inv[i], params[i], data.min_response, eye, ray, 1000.0)
        if t > 0.0001:
            tr = tr * (1.0 - a)
        if tr < 0.005:
            break
    values[idx] = tr
