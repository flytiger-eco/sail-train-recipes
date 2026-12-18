import warp as wp
from newton import Gaussian
from split_kernel import Scene, hit, sample_metal, field, ray_gsplat_hit_response, walk

wp.set_module_options({"max_unroll": 2})


@wp.kernel
def collect(
    audit: wp.array2d(dtype=wp.vec3),
    pixels: wp.array(dtype=int),
    num: wp.array(dtype=int),
    rank: int,
    parts: int,
):
    row, x = wp.tid()
    y = (row // 2 * parts + rank) * 2 + row % 2
    if audit[y, x][1] == 2.0:
        k = wp.atomic_add(num, 0, 1)
        pixels[k] = y * audit.shape[1] + x


@wp.kernel
def emit(
    sc: Scene,
    eye: wp.vec3,
    right: wp.vec3,
    up: wp.vec3,
    front: wp.vec3,
    focal: float,
    width: int,
    pixels: wp.array(dtype=int),
    orig: wp.array(dtype=wp.vec3),
    dirs: wp.array(dtype=wp.vec3),
    weights: wp.array(dtype=float),
    height: int,
):
    i = wp.tid()
    pixel = pixels[i // 4]
    y = pixel // width
    x = pixel % width
    d = wp.normalize(
        front * focal
        + right * (float(x) + 0.5 - 0.5 * float(width))
        + up * (0.5 * float(height) - float(y) - 0.5)
    )
    kind, t, n = hit(sc, eye, d)
    q = eye + d * t
    rd, weight = sample_metal(sc, d, n, pixel, i % 4)
    orig[i] = q + 0.0005 * rd
    dirs[i] = rd
    weights[i] = weight


@wp.kernel
def mesh_query(
    sc: Scene,
    orig: wp.array(dtype=wp.vec3),
    dirs: wp.array(dtype=wp.vec3),
    weights: wp.array(dtype=float),
    bounds: wp.array(dtype=float),
):
    i = wp.tid()
    if weights[i] > 0.0:
        kind, t, n = hit(sc, orig[i], dirs[i])
        bounds[i] = t


@wp.func
def query_cost(data: Gaussian.Data, o: wp.vec3, d: wp.vec3, bound: float):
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
                alphas[j] = alphas[j - 1]
                j = j - 1
            hits[j] = t
            ids[j] = idx
            alphas[j] = a
            count = wp.min(count + 1, 48)
            if count == 48:
                limit = hits[47]
    checksum = float(0.0)
    for k in range(count):
        checksum = checksum + alphas[k] * hits[k] + float(ids[k])
    return wp.vec3(checksum, float(count), limit)


@wp.kernel
def ordered(
    data: Gaussian.Data,
    orig: wp.array(dtype=wp.vec3),
    dirs: wp.array(dtype=wp.vec3),
    weights: wp.array(dtype=float),
    bounds: wp.array(dtype=float),
    out: wp.array(dtype=wp.vec3),
):
    i = wp.tid()
    if weights[i] > 0.0:
        out[i] = query_cost(data, orig[i], dirs[i], bounds[i])


@wp.kernel
def bvh_only(
    data: Gaussian.Data,
    orig: wp.array(dtype=wp.vec3),
    dirs: wp.array(dtype=wp.vec3),
    weights: wp.array(dtype=float),
    bounds: wp.array(dtype=float),
    out: wp.array(dtype=wp.vec3),
):
    i = wp.tid()
    if weights[i] <= 0.0:
        return
    o = orig[i]
    d = dirs[i]
    eye = wp.vec3(o[0], 0.58 - o[1], -o[2])
    ray = wp.vec3(d[0], -d[1], -d[2])
    idx = int(0)
    n = int(0)
    query = wp.bvh_query_ray(data.bvh_id, eye, ray)
    while wp.bvh_query_next(query, idx, bounds[i]):
        n = n + 1
    out[i] = wp.vec3(float(n), 0.0, 0.0)


@wp.kernel
def shaded(
    data: Gaussian.Data,
    orig: wp.array(dtype=wp.vec3),
    dirs: wp.array(dtype=wp.vec3),
    weights: wp.array(dtype=float),
    bounds: wp.array(dtype=float),
    out: wp.array(dtype=wp.vec3),
):
    i = wp.tid()
    if weights[i] > 0.0:
        rgb, tr = field(data, orig[i], dirs[i], bounds[i])
        out[i] = rgb * tr


@wp.kernel
def trace(
    sc: Scene,
    data: Gaussian.Data,
    pixels: wp.array(dtype=int),
    orig: wp.array(dtype=wp.vec3),
    dirs: wp.array(dtype=wp.vec3),
    weights: wp.array(dtype=float),
    samples: wp.array3d(dtype=wp.vec3),
):
    i = wp.tid()
    pixel = pixels[i // 4]
    y = pixel // samples.shape[2]
    x = pixel % samples.shape[2]
    result = wp.vec3(0.0)
    if weights[i] > 0.0:
        v, k, z = walk(sc, data, orig[i], dirs[i], False, pixel, i % 4, 6)
        result = weights[i] * v
    samples[i % 4, y, x] = result
