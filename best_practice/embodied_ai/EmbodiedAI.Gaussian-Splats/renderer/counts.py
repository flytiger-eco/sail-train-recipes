import warp as wp
from newton import Gaussian
from cached import response

wp.set_module_options({"max_unroll": 2})


@wp.kernel
def reflect(
    data: Gaussian.Data,
    inv: wp.array(dtype=wp.transform),
    params: wp.array(dtype=wp.vec4),
    orig: wp.array(dtype=wp.vec3),
    dirs: wp.array(dtype=wp.vec3),
    bounds: wp.array(dtype=float),
    order: wp.array(dtype=int),
    out: wp.array2d(dtype=int),
):
    j0 = wp.tid()
    i0 = order[j0]
    o = orig[i0]
    d = dirs[i0]
    bound = bounds[i0]
    visits = int(0)
    accepted = int(0)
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
        visits += 1
        a, t = response(
            wp.transform_inverse(data.transforms[idx]), params[idx], data.min_response, eye, ray, limit
        )
        if t > 0.0:
            accepted += 1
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
    out[j0, 0] = visits
    out[j0, 1] = accepted
    out[j0, 2] = count


@wp.kernel
def gaussian(
    data: Gaussian.Data,
    inv: wp.array(dtype=wp.transform),
    params: wp.array(dtype=wp.vec4),
    orig: wp.array(dtype=wp.vec3),
    dirs: wp.array(dtype=wp.vec3),
    ids: wp.array(dtype=int),
    out: wp.array2d(dtype=int),
):
    visits = int(0)
    accepted = int(0)
    idx = ids[wp.tid()]
    q = orig[idx // 6] + wp.vec3(0.0, 0.0005, 0.0)
    d = dirs[idx]
    eye = wp.vec3(q[0], 0.58 - q[1], -q[2])
    ray = wp.vec3(d[0], -d[1], -d[2])
    query = wp.bvh_query_ray(data.bvh_id, eye, ray)
    i = int(0)
    tr = float(1.0)
    while wp.bvh_query_next(query, i):
        visits += 1
        a, t = response(
            wp.transform_inverse(data.transforms[i]), params[i], data.min_response, eye, ray, 1000.0
        )
        if t > 0.0001:
            accepted += 1
            tr = tr * (1.0 - a)
        if tr < 0.005:
            break
    out[wp.tid(), 0] = visits
    out[wp.tid(), 1] = accepted
