import warp as wp
from ordering import key
from newton import Gaussian
from split_kernel import Scene, diffuse, ray_gsplat_hit_response

wp.set_module_options({"max_unroll": 2})


@wp.kernel
def collect(
    audit: wp.array2d(dtype=wp.vec3),
    pixels: wp.array(dtype=int),
    count: wp.array(dtype=int),
    rank: int,
    parts: int,
):
    row, x = wp.tid()
    y = (row // 2 * parts + rank) * 2 + row % 2
    if audit[y, x][1] == 3.0:
        j = wp.atomic_add(count, 0, 1)
        pixels[j] = y * audit.shape[1] + x


@wp.kernel
def generate(
    eye: wp.vec3,
    right: wp.vec3,
    up: wp.vec3,
    front: wp.vec3,
    focal: float,
    audit: wp.array2d(dtype=wp.vec3),
    pixels: wp.array(dtype=int),
    orig: wp.array(dtype=wp.vec3),
    dirs: wp.array(dtype=wp.vec3),
):
    i = wp.tid()
    pixel = pixels[i]
    w = audit.shape[1]
    y = pixel // w
    x = pixel % w
    ray = wp.normalize(
        front * focal
        + right * (float(x) + 0.5 - 0.5 * float(w))
        + up * (0.5 * float(audit.shape[0]) - float(y) - 0.5)
    )
    q = eye + ray * audit[y, x][2]
    orig[i] = q
    seed = wp.rand_init(341, pixel)
    phase = wp.randf(seed)
    for j in range(6):
        u = wp.sqrt((float(j) + wp.randf(seed)) / 6.0)
        phi = 6.2831853 * (phase + float(j) * 0.61803399)
        dirs[6 * i + j] = wp.normalize(
            wp.vec3(-0.13 + 0.42 * u * wp.cos(phi), 1.0, -0.38 + 0.55 * u * wp.sin(phi))
        )


@wp.kernel
def classify(
    mesh: wp.uint64,
    orig: wp.array(dtype=wp.vec3),
    dirs: wp.array(dtype=wp.vec3),
    low: wp.vec3,
    high: wp.vec3,
    values: wp.array(dtype=float),
    count: wp.array(dtype=int),
    ids: wp.array(dtype=int),
    keys: wp.array(dtype=int),
    group: int,
):
    i = wp.tid()
    q = orig[i // 6] + wp.vec3(0.0, 0.0005, 0.0)
    d = dirs[i]
    block = wp.mesh_query_ray(mesh, q, d, 1000.0)
    if block.result:
        values[i] = 0.0
        return
    values[i] = 1.0
    near = float(0.0)
    far = float(1000.0)
    for axis in range(3):
        if wp.abs(d[axis]) > 1.0e-10:
            a = (low[axis] - q[axis]) / d[axis]
            b = (high[axis] - q[axis]) / d[axis]
            near = wp.max(near, wp.min(a, b))
            far = wp.min(far, wp.max(a, b))
    if far < near:
        return
    j = wp.atomic_add(count, 0, 1)
    ids[j] = i
    if group != 0:
        mid = q + d * ((near + far) * 0.5)
        x = int(wp.clamp(512.0 + mid[0] * 64.0, 0.0, 1023.0))
        z = int(wp.clamp(512.0 + mid[2] * 64.0, 0.0, 1023.0))
        keys[j] = x * 1024 + z
        if group > 1:
            keys[j] = key(mid - (low + high) * 0.5, d, group - 1)


@wp.kernel
def gaussian(
    data: Gaussian.Data,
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
        a, t = ray_gsplat_hit_response(
            data.transforms[i],
            data.scales[i],
            data.opacities[i],
            data.min_response,
            data.sorting_mode,
            eye,
            ray,
            ray,
            1000.0,
        )
        if t > 0.0001:
            tr = tr * (1.0 - a)
        if tr < 0.005:
            break
    values[idx] = tr


@wp.kernel
def combine(
    sc: Scene,
    img: wp.array2d(dtype=wp.vec3),
    audit: wp.array2d(dtype=wp.vec3),
    pixels: wp.array(dtype=int),
    orig: wp.array(dtype=wp.vec3),
    values: wp.array(dtype=float),
):
    i = wp.tid()
    pixel = pixels[i]
    y = pixel // img.shape[1]
    x = pixel % img.shape[1]
    visible = float(0.0)
    for j in range(6):
        visible = visible + values[6 * i + j]
    rgb = diffuse(sc, orig[i], wp.vec3(0.0, 1.0, 0.0), 3) * wp.sqrt(0.3 + 0.7 * visible / 6.0)
    img[y, x] = img[y, x] + audit[y, x][0] * rgb
