from split_kernel import (
    Scene,
    hit,
    environment,
    diffuse,
    illuminated,
    sample_metal,
    walk,
    power,
)
import warp as wp
from newton import Gaussian

wp.set_module_options({"max_unroll": 2})


@wp.kernel
def surfaces(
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
    rank: int,
    parts: int,
):
    row, x = wp.tid()
    y = (row // 2 * parts + rank) * 2 + row % 2
    pixel = y * img.shape[1] + x
    d = wp.normalize(
        front * focal
        + right * (float(x) + 0.5 - 0.5 * float(img.shape[1]))
        + up * (0.5 * float(img.shape[0]) - float(y) - 0.5)
    )
    kind, t, n = hit(sc, eye, d)
    rgb = wp.vec3(0.0)
    if kind == 0:
        rgb = environment(sc.tex, d, sc.yaw)
    if kind == 1:
        rgb = diffuse(sc, eye + d * t, n, kind)
    if kind != 2 and kind != 3:
        img[y, x] = img[y, x] + audit[y, x][0] * rgb
    audit[y, x] = wp.vec3(audit[y, x][0], float(kind), t)


@wp.kernel
def shadows(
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
    if audit[y, x][1] != 3.0:
        return
    t = audit[y, x][2]
    q = eye + d * t
    rgb = diffuse(sc, q, wp.vec3(0.0, 1.0, 0.0), 3)
    rgb = rgb * illuminated(data, q, sc, pixel)
    img[y, x] = img[y, x] + audit[y, x][0] * rgb


@wp.kernel
def parallel_reflection(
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
    samples: wp.array3d(dtype=wp.vec3),
):
    j, y, x = wp.tid()
    pixel = y * img.shape[1] + x
    d = wp.normalize(
        front * focal
        + right * (float(x) + 0.5 - 0.5 * float(img.shape[1]))
        + up * (0.5 * float(img.shape[0]) - float(y) - 0.5)
    )
    if audit[y, x][1] != 2.0:
        return
    kind, t, n = hit(sc, eye, d)
    q = eye + d * t
    rd, weight = sample_metal(sc, d, n, pixel, j)
    result = wp.vec3(0.0)
    if weight > 0.0:
        v, k, z = walk(sc, data, q + 0.0005 * rd, rd, False, pixel, j, depth)
        result = weight * v
    samples[j, y, x] = result


@wp.kernel
def resolve(
    img: wp.array2d(dtype=wp.vec3),
    audit: wp.array2d(dtype=wp.vec3),
    samples: wp.array3d(dtype=wp.vec3),
    rank: int,
    parts: int,
):
    row, x = wp.tid()
    y = (row // 2 * parts + rank) * 2 + row % 2
    if audit[y, x][1] != 2.0:
        return
    total = wp.vec3(0.0)
    for j in range(4):
        total = total + samples[j, y, x]
    img[y, x] = img[y, x] + audit[y, x][0] * power(total / 4.0, 1.0 / 2.2)
