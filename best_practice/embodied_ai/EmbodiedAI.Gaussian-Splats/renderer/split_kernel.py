"""Run in gaussian-splats. World units are meters, Y up. One uniform-scale Gaussian asset."""

import warp as wp
from newton import Gaussian
from primary import ray_gsplat_hit_response, field as ordered_field

wp.set_module_options({"max_unroll": 2})


@wp.func
def radiance(sh: wp.array2d(dtype=float), i: int, d: wp.vec3):
    x, y, z = d[0], d[1], d[2]
    xx, yy, zz = x * x, y * y, z * z
    c = wp.vec3(0.5)
    c = c + wp.vec3(sh[i, 0], sh[i, 1], sh[i, 2]) * (0.28209479177)
    c = c + wp.vec3(sh[i, 3], sh[i, 4], sh[i, 5]) * (-0.488602512 * y)
    c = c + wp.vec3(sh[i, 6], sh[i, 7], sh[i, 8]) * (0.488602512 * z)
    c = c + wp.vec3(sh[i, 9], sh[i, 10], sh[i, 11]) * (-0.488602512 * x)
    c = c + wp.vec3(sh[i, 12], sh[i, 13], sh[i, 14]) * (1.09254843 * x * y)
    c = c + wp.vec3(sh[i, 15], sh[i, 16], sh[i, 17]) * (-1.09254843 * y * z)
    c = c + wp.vec3(sh[i, 18], sh[i, 19], sh[i, 20]) * (0.315391565 * (2.0 * zz - xx - yy))
    c = c + wp.vec3(sh[i, 21], sh[i, 22], sh[i, 23]) * (-1.09254843 * x * z)
    c = c + wp.vec3(sh[i, 24], sh[i, 25], sh[i, 26]) * (0.546274215 * (xx - yy))
    c = c + wp.vec3(sh[i, 27], sh[i, 28], sh[i, 29]) * (-0.59004359 * y * (3.0 * xx - yy))
    c = c + wp.vec3(sh[i, 30], sh[i, 31], sh[i, 32]) * (2.89061144 * x * y * z)
    c = c + wp.vec3(sh[i, 33], sh[i, 34], sh[i, 35]) * (-0.4570458 * y * (4.0 * zz - xx - yy))
    c = c + wp.vec3(sh[i, 36], sh[i, 37], sh[i, 38]) * (
        0.37317633 * z * (2.0 * zz - 3.0 * xx - 3.0 * yy)
    )
    c = c + wp.vec3(sh[i, 39], sh[i, 40], sh[i, 41]) * (-0.4570458 * x * (4.0 * zz - xx - yy))
    c = c + wp.vec3(sh[i, 42], sh[i, 43], sh[i, 44]) * (1.44530572 * z * (xx - yy))
    c = c + wp.vec3(sh[i, 45], sh[i, 46], sh[i, 47]) * (-0.59004359 * x * (xx - 3.0 * yy))
    return c


@wp.func
def field(data: Gaussian.Data, o: wp.vec3, d: wp.vec3, bound: float):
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


@wp.func
def environment(tex: wp.array2d(dtype=wp.vec3), d: wp.vec3, angle: float):
    # Inverse USD Y rotation, then change the environment frame.
    local_x = wp.cos(angle) * d[0] - wp.sin(angle) * d[2]
    local_z = wp.sin(angle) * d[0] + wp.cos(angle) * d[2]
    u = wp.atan2(-d[1], local_x) * 0.159154943
    x = (u - wp.floor(u)) * float(tex.shape[1]) - 0.5
    y = wp.clamp(
        wp.acos(wp.clamp(local_z, -1.0, 1.0)) * 0.318309886 * float(tex.shape[0]) - 0.5,
        0.0,
        float(tex.shape[0] - 2),
    )
    i = (int(wp.floor(x)) + tex.shape[1]) % tex.shape[1]
    j = int(y)
    ii = (i + 1) % tex.shape[1]
    f = x - wp.floor(x)
    v = wp.lerp(
        wp.lerp(tex[j, i], tex[j, ii], f), wp.lerp(tex[j + 1, i], tex[j + 1, ii], f), y - float(j)
    )
    return wp.vec3(
        wp.pow(wp.max(v[0], 0.0), 0.454545),
        wp.pow(wp.max(v[1], 0.0), 0.454545),
        wp.pow(wp.max(v[2], 0.0), 0.454545),
    )


@wp.func
def bend(d: wp.vec3, n: wp.vec3, eta: float):
    co = wp.clamp(-wp.dot(d, n), 0.0, 1.0)
    k = 1.0 - eta * eta * (1.0 - co * co)
    if k <= 0.0:
        return wp.normalize(d + 2.0 * co * n), 1.0
    ct = wp.sqrt(k)
    rs = (eta * co - ct) / (eta * co + ct)
    rp = (co - eta * ct) / (co + eta * ct)
    return wp.normalize(eta * d + (eta * co - ct) * n), 0.5 * (rs * rs + rp * rp)


@wp.func
def power(c: wp.vec3, e: float):
    return wp.vec3(
        wp.pow(wp.max(c[0], 0.0), e), wp.pow(wp.max(c[1], 0.0), e), wp.pow(wp.max(c[2], 0.0), e)
    )


@wp.func
def smith(c: float, a: float):
    return 2.0 * c / (c + wp.sqrt(a * a + (1.0 - a * a) * c * c))


@wp.struct
class Scene:
    floor_tex: wp.array2d(dtype=wp.vec3)
    mesh: wp.uint64
    materials: wp.array(dtype=int)
    normals: wp.array(dtype=wp.vec3)
    grey: wp.vec3
    chrome: wp.vec3
    radius: float
    ior: float
    rough: float
    f0: float
    yaw: float
    tex: wp.array2d(dtype=wp.vec3)


@wp.func
def hit(sc: Scene, o: wp.vec3, d: wp.vec3):
    z = wp.mesh_query_ray(sc.mesh, o, d, 1000.0)
    if z.result:
        i = 3 * z.face
        n = wp.normalize(
            sc.normals[i] * z.u + sc.normals[i + 1] * z.v + sc.normals[i + 2] * (1.0 - z.u - z.v)
        )
        if wp.dot(n, d) > 0.0:
            n = -n
        return sc.materials[z.face], z.t, n
    return int(0), 1000.0, wp.vec3(0.0)


@wp.func
def visibility(data: Gaussian.Data, q: wp.vec3, d: wp.vec3, sc: Scene):
    block = wp.mesh_query_ray(sc.mesh, q, d, 1000.0)
    if block.result:
        return 0.0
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
    return tr


@wp.func
def illuminated(data: Gaussian.Data, q: wp.vec3, sc: Scene, pixel: int):
    seed = wp.rand_init(341, pixel)
    # Broad key from camera right, plus diffuse fill. Sample a finite emitter.
    visible = float(0.0)
    phase = wp.randf(seed)
    for j in range(6):
        u = wp.sqrt((float(j) + wp.randf(seed)) / 6.0)
        phi = 6.2831853 * (phase + float(j) * 0.61803399)
        d = wp.normalize(wp.vec3(-0.13 + 0.42 * u * wp.cos(phi), 1.0, -0.38 + 0.55 * u * wp.sin(phi)))
        visible = visible + visibility(data, q + wp.vec3(0.0, 0.0005, 0.0), d, sc)
    return wp.sqrt(0.3 + 0.7 * visible / 6.0)


@wp.func
def diffuse(sc: Scene, q: wp.vec3, n: wp.vec3, kind: int):
    if kind == 3:
        # Ground UVs from this USD quad: (-10,-10) -> (0,1), (+10,+10) -> (1,0).
        fx = wp.clamp(
            (q[0] + 10.0) * float(sc.floor_tex.shape[1]) / 20.0 - 0.5,
            0.0,
            float(sc.floor_tex.shape[1] - 2),
        )
        fy = wp.clamp(
            (q[2] + 10.0) * float(sc.floor_tex.shape[0]) / 20.0 - 0.5,
            0.0,
            float(sc.floor_tex.shape[0] - 2),
        )
        i = int(fx)
        j = int(fy)
        wx = fx - float(i)
        base = wp.lerp(
            wp.lerp(sc.floor_tex[j, i], sc.floor_tex[j, i + 1], wx),
            wp.lerp(sc.floor_tex[j + 1, i], sc.floor_tex[j + 1, i + 1], wx),
            fy - float(j),
        )
        occlusion = 1.0 - 0.76 * wp.exp(
            -1.8
            * wp.min(
                wp.length_sq(q - sc.grey) - sc.radius * sc.radius,
                wp.length_sq(q - sc.chrome) - sc.radius * sc.radius,
            )
        )
        return base * occlusion
    light = wp.normalize(wp.vec3(0.3, 1.0, 0.6))
    return wp.vec3(0.19 + 0.24 * wp.max(0.0, wp.dot(n, light)))


@wp.func
def sample_metal(sc: Scene, d: wp.vec3, n: wp.vec3, pixel: int, j: int):
    v = -d
    nv = wp.max(wp.dot(n, v), 0.0001)
    alpha = wp.max(sc.rough * sc.rough, 0.001)
    a = wp.vec3(0.0, 1.0, 0.0)
    if wp.abs(n[1]) > 0.95:
        a = wp.vec3(0.0, 0.0, 1.0)
    tangent = wp.normalize(wp.cross(a, n))
    bitangent = wp.cross(n, tangent)
    seed = wp.rand_init(113, pixel)
    phase = wp.randf(seed)
    u = (float(j) + wp.randf(seed)) / 4.0
    phi = 6.2831853 * (phase + float(j) * 0.61803399)
    radius = alpha * wp.sqrt(u / wp.max(0.0000001, 1.0 - u))
    half = wp.normalize(n + radius * (wp.cos(phi) * tangent + wp.sin(phi) * bitangent))
    vh = wp.clamp(wp.dot(v, half), 0.0, 1.0)
    light = 2.0 * vh * half - v
    nl = wp.dot(n, light)
    weight = float(0.0)
    if nl > 0.0 and vh > 0.0:
        fresnel = sc.f0 + (1.0 - sc.f0) * wp.pow(1.0 - vh, 5.0)
        weight = (
            fresnel * smith(nv, alpha) * smith(nl, alpha) * vh / (nv * wp.max(wp.dot(n, half), 0.00001))
        )
    return light, weight


@wp.func
def walk(
    sc: Scene,
    data: Gaussian.Data,
    start: wp.vec3,
    initial: wp.vec3,
    internal: bool,
    pixel: int,
    sample: int,
    depth: int,
):
    # Follow specular chains. Split both branches at primary glass in render.
    # Later glass interactions use unbiased Fresnel branch selection.
    o = start
    d = initial
    medium = internal
    total = wp.vec3(0.0)
    throughput = float(1.0)
    events = int(0)
    tir = int(0)
    seed = wp.rand_init(771, pixel * 4 + sample)
    for b in range(depth):
        kind, t, n = hit(sc, o, d)
        c, tr = field(data, o, d, t)
        total = total + throughput * power(c, 2.2)
        throughput = throughput * wp.pow(tr, 2.2)
        if throughput < 0.0001:
            break
        if kind == 0:
            total = total + throughput * power(environment(sc.tex, d, sc.yaw), 2.2)
            break
        q = o + d * t
        if kind == 3 or (kind == 1 and sc.ior == 0.0):
            total = total + throughput * power(diffuse(sc, q, n, kind), 2.2)
            break
        events = events + 1
        if kind == 2:
            rd, wt = sample_metal(sc, d, n, pixel + b * 139, sample)
            d = rd
            throughput = throughput * wt
        else:
            ratio = 1.0 / sc.ior
            if medium:
                ratio = sc.ior
            td, f = bend(d, n, ratio)
            if f >= 1.0:
                tir = tir + 1
            if wp.randf(seed) < f:
                d = wp.normalize(d - 2.0 * wp.dot(n, d) * n)
            else:
                d = td
                medium = not medium
        o = q + 0.0005 * d
    return total, events, tir


@wp.func
def internal_path(
    sc: Scene, data: Gaussian.Data, start: wp.vec3, inside: wp.vec3, pixel: int, depth: int
):
    # Isolated solid glass, no other objects inside. Follow internal reflection and sum transmitted branches.
    point = start
    direction = inside
    result = wp.vec3(0.0)
    weight = float(1.0)
    events = int(0)
    tir = int(0)
    for j in range(depth):
        kind, t, n = hit(sc, point, direction)
        if kind != 1:
            break
        q = point + t * direction
        td, f = bend(direction, n, sc.ior)
        events = wp.max(events, j + 1)
        if f < 1.0:
            ext, ext_events, ext_tir = walk(
                sc, data, q + 0.0005 * td, td, False, pixel, 1, depth - j - 1
            )
            result = result + weight * (1.0 - f) * ext
            events = wp.max(events, j + 1 + ext_events)
            tir = tir + ext_tir
        else:
            tir = tir + 1
        weight = weight * f
        if weight < 0.001:
            break
        direction = wp.normalize(direction - 2.0 * wp.dot(n, direction) * n)
        point = q + direction * 0.0005
    return result, events, tir


@wp.kernel
def render(
    sc: Scene,
    data: Gaussian.Data,
    eye: wp.vec3,
    right: wp.vec3,
    up: wp.vec3,
    front: wp.vec3,
    focal: float,
    depth: int,
    img: wp.array2d(dtype=wp.vec3),
    audit: wp.array2d(dtype=wp.vec3),
):
    y, x = wp.tid()
    pixel = y * img.shape[1] + x
    d = wp.normalize(
        front * focal
        + right * (float(x) + 0.5 - 0.5 * float(img.shape[1]))
        + up * (0.5 * float(img.shape[0]) - float(y) - 0.5)
    )
    kind, t, n = hit(sc, eye, d)
    primary, tr, num = ordered_field(
        data,
        wp.vec3(eye[0], 0.58 - eye[1], -eye[2]),
        wp.vec3(d[0], -d[1], -d[2]),
        t,
        wp.vec3(front[0], -front[1], -front[2]),
        1,
    )
    q = eye + d * t
    rgb = wp.vec3(0.0)
    count = int(0)
    tir = int(0)
    if kind == 0:
        rgb = environment(sc.tex, d, sc.yaw)
    elif kind == 3 or (kind == 1 and sc.ior == 0.0):
        rgb = diffuse(sc, q, n, kind)
        if kind == 3:
            rgb = rgb * illuminated(data, q, sc, pixel)
    elif kind == 2:
        total = wp.vec3(0.0)
        for j in range(4):
            rd, weight = sample_metal(sc, d, n, pixel, j)
            if weight > 0.0:
                v, k, z = walk(sc, data, q + 0.0005 * rd, rd, False, pixel, j, depth)
                total = total + weight * v
                count = wp.max(count, k)
                tir = tir + z
        rgb = power(total / 4.0, 1.0 / 2.2)
    else:
        inside, f = bend(d, n, 1.0 / sc.ior)
        reflected = wp.normalize(d - 2.0 * wp.dot(n, d) * n)
        a, ka, za = walk(sc, data, q + 0.0005 * reflected, reflected, False, pixel, 0, depth)
        bcol, kb, zb = internal_path(sc, data, q + 0.0005 * inside, inside, pixel, depth)
        count = wp.max(ka, kb)
        tir = za + zb
        rgb = power(f * a + (1.0 - f) * bcol, 1.0 / 2.2)
    img[y, x] = primary + tr * rgb
    audit[y, x] = wp.vec3(float(kind), float(count), float(tir))
