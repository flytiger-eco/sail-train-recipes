import numpy as np
import warp as wp
from newton import Gaussian
from primary import radiance, ray_gsplat_hit_response

wp.set_module_options({"max_unroll": 2})


@wp.kernel
def make_keys(data: Gaussian.Data, eye: wp.vec3, front: wp.vec3, z: wp.array(dtype=float)):
    i = wp.tid()
    z[i] = wp.dot(wp.transform_get_translation(data.transforms[i]) - eye, front)


def build(data, T, f, w, h, size):
    # Project conservative camera-aligned bounds for all Gaussian supports.
    tr = data.transforms.numpy().astype(float)
    scales = data.scales.numpy().astype(float)
    op = data.opacities.numpy().astype(float)
    norm = np.linalg.norm(T[2, :3])
    basis = T[:3, :3].copy() / norm
    basis[1:] *= -1
    center = (tr[:, :3] - T[3, :3]) @ basis.T
    x, y, z, r = tr[:, 3:].T
    rotation = np.stack(
        [
            1 - 2 * (y * y + z * z),
            2 * (x * y - r * z),
            2 * (x * z + r * y),
            2 * (x * y + r * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - r * x),
            2 * (x * z - r * y),
            2 * (y * z + r * x),
            1 - 2 * (x * x + y * y),
        ],
        axis=1,
    ).reshape(-1, 3, 3)
    factor = np.sqrt(-2 * np.log(np.clip(float(data.min_response) / np.maximum(op, 1e-6), 1e-6, 0.97)))
    ext = (
        np.linalg.norm(np.einsum("ij,njk->nik", basis, rotation) * scales[:, None, :], axis=2)
        * factor[:, None]
        + 1e-5
    )
    near = center[:, 2] - ext[:, 2]
    far = center[:, 2] + ext[:, 2]
    if np.any(near <= 0):
        raise ValueError("Static tile path requires all supports in front of camera")
    lo = center[:, :2] - ext[:, :2]
    hi = center[:, :2] + ext[:, :2]
    low = np.minimum(lo / near[:, None], lo / far[:, None]) * f + [w / 2, h / 2]
    high = np.maximum(hi / near[:, None], hi / far[:, None]) * f + [w / 2, h / 2]
    dims = (np.array([w, h]) + size - 1) // size
    low = np.clip(np.floor(low / size).astype(int), 0, dims)
    high = np.clip(np.floor(high / size).astype(int) + 1, 0, dims)
    zkeys = wp.empty(len(tr), dtype=float)
    wp.launch(make_keys, dim=len(tr), inputs=[data, wp.vec3(*T[3, :3]), wp.vec3(*(-T[2, :3])), zkeys])
    order = np.argsort(zkeys.numpy(), kind="stable")
    shape = high - low
    n = shape.prod(1)[order]
    ids = np.repeat(order, n)
    j = np.arange(len(ids)) - np.repeat(n.cumsum() - n, n)
    tiles = low[ids, 0] + j % shape[ids, 0] + dims[0] * (low[ids, 1] + j // shape[ids, 0])
    starts = np.r_[0, np.bincount(tiles, minlength=dims.prod()).cumsum()]
    indices = ids[np.argsort(tiles, kind="stable")]
    print("TILE_ENTRIES", size, len(ids), np.diff(starts).max())
    return [
        size,
        int(dims[0]),
        wp.array(starts.astype("i"), dtype=int),
        wp.array(indices.astype("i"), dtype=int),
    ]


@wp.kernel
def direct(
    data: Gaussian.Data,
    eye: wp.vec3,
    right: wp.vec3,
    up: wp.vec3,
    front: wp.vec3,
    focal: float,
    img: wp.array2d(dtype=wp.vec3),
    audit: wp.array2d(dtype=wp.vec3),
    scmesh: wp.uint64,
    size: int,
    cols: int,
    starts: wp.array(dtype=int),
    indices: wp.array(dtype=int),
    rank: int,
    parts: int,
):
    row, x = wp.tid()
    y = (row // 2 * parts + rank) * 2 + row % 2
    tile = (y // (2 * size)) * cols + x // (2 * size)
    rgb = wp.vec3(0.0)
    tr = float(1.0)
    if starts[tile] != starts[tile + 1]:
        d = wp.normalize(
            front * focal
            + right * (float(x) + 0.5 - 0.5 * float(img.shape[1]))
            + up * (0.5 * float(img.shape[0]) - float(y) - 0.5)
        )
        hit = wp.mesh_query_ray(scmesh, eye, d, 1000.0)
        limit = float(1000.0)
        if hit.result:
            limit = hit.t
        o = wp.vec3(eye[0], 0.58 - eye[1], -eye[2])
        ray = wp.vec3(d[0], -d[1], -d[2])
        for j in range(starts[tile], starts[tile + 1]):
            i = indices[j]
            a, t = ray_gsplat_hit_response(
                data.transforms[i],
                data.scales[i],
                data.opacities[i],
                data.min_response,
                data.sorting_mode,
                o,
                ray,
                ray,
                limit,
            )
            if t > 0.0:
                rgb = rgb + wp.max(radiance(data.sh_coeffs, i, ray), wp.vec3(0.0)) * (tr * a)
                tr = tr * (1.0 - a)
                if tr < 0.001:
                    break
    img[y, x] = rgb
    audit[y, x] = wp.vec3(tr, 0.0, 0.0)


@wp.kernel
def tiled_depth(
    data: Gaussian.Data,
    mesh: wp.uint64,
    eye: wp.vec3,
    corner: wp.vec3,
    dx: wp.vec3,
    dy: wp.vec3,
    cam: wp.vec3,
    cam_norm: float,
    out: wp.array3d(dtype=float),
    size: int,
    cols: int,
    starts: wp.array(dtype=int),
    indices: wp.array(dtype=int),
    rank: int,
    parts: int,
):
    row, x = wp.tid()
    y = row * parts + rank
    ray = wp.normalize(corner + dx * (float(x) + 0.5) + dy * (float(y) + 0.5))
    hit = wp.mesh_query_ray(mesh, eye, ray, 1.0e6)
    bound = float(1.0e6)
    if hit.result:
        bound = hit.t
    tile = (y // size) * cols + x // size
    tr = float(1.0)
    acc = float(0.0)
    count = int(0)
    for j in range(starts[tile], starts[tile + 1]):
        i = indices[j]
        a, t = ray_gsplat_hit_response(
            data.transforms[i],
            data.scales[i],
            data.opacities[i],
            data.min_response,
            data.sorting_mode,
            eye,
            ray,
            cam,
            bound,
        )
        if t > 0.0:
            if tr > 0.05:
                key = wp.dot(wp.transform_get_translation(data.transforms[i]) - eye, cam)
                weight = tr * a
                acc = acc + weight * (key / cam_norm)
                tr = tr - weight
            count += 1
            if count == 48:
                break
    if hit.result:
        out[row, x, 0] = bound
    out[row, x, 5] = acc / wp.max(1.0 - tr, 1.0e-8)
    out[row, x, 6] = 1.0 - tr
    out[row, x, 7] = float(count)


@wp.kernel
def local_direct(
    data: Gaussian.Data,
    eye: wp.vec3,
    right: wp.vec3,
    up: wp.vec3,
    front: wp.vec3,
    focal: float,
    img: wp.array2d(dtype=wp.vec3),
    audit: wp.array2d(dtype=wp.vec3),
    scmesh: wp.uint64,
    size: int,
    cols: int,
    starts: wp.array(dtype=int),
    indices: wp.array(dtype=int),
    rank: int,
    parts: int,
):
    j = wp.tid()
    w = img.shape[1]
    row = (j // (w * 8)) * 8 + (j // 8) % 8
    x = (j // 64) % (w // 8) * 8 + j % 8
    y = (row // 2 * parts + rank) * 2 + row % 2
    tile = (y // (2 * size)) * cols + x // (2 * size)
    rgb = wp.vec3(0.0)
    tr = float(1.0)
    if starts[tile] != starts[tile + 1]:
        d = wp.normalize(
            front * focal
            + right * (float(x) + 0.5 - 0.5 * float(img.shape[1]))
            + up * (0.5 * float(img.shape[0]) - float(y) - 0.5)
        )
        hit = wp.mesh_query_ray(scmesh, eye, d, 1000.0)
        limit = float(1000.0)
        if hit.result:
            limit = hit.t
        o = wp.vec3(eye[0], 0.58 - eye[1], -eye[2])
        ray = wp.vec3(d[0], -d[1], -d[2])
        for j in range(starts[tile], starts[tile + 1]):
            i = indices[j]
            a, t = ray_gsplat_hit_response(
                data.transforms[i],
                data.scales[i],
                data.opacities[i],
                data.min_response,
                data.sorting_mode,
                o,
                ray,
                ray,
                limit,
            )
            if t > 0.0:
                rgb = rgb + wp.max(radiance(data.sh_coeffs, i, ray), wp.vec3(0.0)) * (tr * a)
                tr = tr * (1.0 - a)
                if tr < 0.001:
                    break
    img[y, x] = rgb
    audit[y, x] = wp.vec3(tr, 0.0, 0.0)


@wp.kernel
def local_depth(
    data: Gaussian.Data,
    mesh: wp.uint64,
    eye: wp.vec3,
    corner: wp.vec3,
    dx: wp.vec3,
    dy: wp.vec3,
    cam: wp.vec3,
    cam_norm: float,
    out: wp.array3d(dtype=float),
    size: int,
    cols: int,
    starts: wp.array(dtype=int),
    indices: wp.array(dtype=int),
    rank: int,
    parts: int,
):
    j = wp.tid()
    w = out.shape[1]
    row = (j // (w * 4)) * 4 + (j // 4) % 4
    x = (j // 16) % (w // 4) * 4 + j % 4
    y = row * parts + rank
    ray = wp.normalize(corner + dx * (float(x) + 0.5) + dy * (float(y) + 0.5))
    hit = wp.mesh_query_ray(mesh, eye, ray, 1.0e6)
    bound = float(1.0e6)
    if hit.result:
        bound = hit.t
    tile = (y // size) * cols + x // size
    tr = float(1.0)
    acc = float(0.0)
    count = int(0)
    for j in range(starts[tile], starts[tile + 1]):
        i = indices[j]
        a, t = ray_gsplat_hit_response(
            data.transforms[i],
            data.scales[i],
            data.opacities[i],
            data.min_response,
            data.sorting_mode,
            eye,
            ray,
            cam,
            bound,
        )
        if t > 0.0:
            if tr > 0.05:
                key = wp.dot(wp.transform_get_translation(data.transforms[i]) - eye, cam)
                weight = tr * a
                acc = acc + weight * (key / cam_norm)
                tr = tr - weight
            count += 1
            if count == 48:
                break
    if hit.result:
        out[row, x, 0] = bound
    out[row, x, 5] = acc / wp.max(1.0 - tr, 1.0e-8)
    out[row, x, 6] = 1.0 - tr
    out[row, x, 7] = float(count)
