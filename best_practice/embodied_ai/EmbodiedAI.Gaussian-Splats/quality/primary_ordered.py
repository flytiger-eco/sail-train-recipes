"""Run in gaussian-splats. World units are meters, Y up. One uniform-scale Gaussian asset."""

import warp as wp
from newton import Gaussian

try:
    from newton._src.sensors.warp_raytrace.gaussians import ray_gsplat_hit_response
except ModuleNotFoundError:
    from newton._src.render.gaussians import ray_gsplat_hit_response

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
def field(data: Gaussian.Data, o: wp.vec3, d: wp.vec3, bound: float, cam: wp.vec3, by_z: int):
    eye = o
    ray = d
    front = ray
    hits = wp.vector(length=96, dtype=wp.float32)
    alphas = wp.vector(length=96, dtype=wp.float32)
    ids = wp.vector(length=96, dtype=wp.int32)
    rgb = wp.vec3(0.0)
    trans = float(1.0)
    previous = float(-1.0e30)
    last_id = int(-1)
    total = int(0)
    while trans >= 0.001:
        count = int(0)
        idx = int(0)
        query = wp.bvh_query_ray(data.bvh_id, eye, ray)
        while wp.bvh_query_next(query, idx, bound):
            a, t = ray_gsplat_hit_response(
                data.transforms[idx],
                data.scales[idx],
                data.opacities[idx],
                data.min_response,
                data.sorting_mode,
                eye,
                ray,
                front,
                bound,
            )
            if t <= 0.0:
                continue
            if by_z == 1:
                t = wp.dot(wp.transform_get_translation(data.transforms[idx]) - eye, cam)
            if t > previous or (t == previous and idx > last_id):
                if count == 96 and (t > hits[95] or (t == hits[95] and idx >= ids[95])):
                    continue
                j = wp.min(count, 95)
                while j > 0:
                    if hits[j - 1] < t or (hits[j - 1] == t and ids[j - 1] <= idx):
                        break
                    hits[j] = hits[j - 1]
                    ids[j] = ids[j - 1]
                    alphas[j] = alphas[j - 1]
                    j = j - 1
                hits[j] = t
                ids[j] = idx
                alphas[j] = a
                count = wp.min(count + 1, 96)
        for k in range(count):
            i = ids[k]
            c = radiance(data.sh_coeffs, i, ray)
            rgb = rgb + wp.max(c, wp.vec3(0.0)) * (trans * alphas[k])
            trans = trans * (1.0 - alphas[k])
            if trans < 0.001:
                break
        total = total + count
        if count < 96:
            break
        previous = hits[95]
        last_id = ids[95]
    return rgb, trans, total


@wp.kernel
def compose(
    data: Gaussian.Data,
    mesh: wp.uint64,
    eye: wp.vec3,
    center: wp.vec3,
    dx: wp.vec3,
    dy: wp.vec3,
    background: wp.array2d(dtype=wp.vec3),
    img: wp.array2d(dtype=wp.vec3),
    audit: wp.array2d(dtype=int),
    cam: wp.vec3,
    by_z: int,
):
    y, x = wp.tid()
    d = wp.normalize(center + dx * (float(x) + 0.5) + dy * (float(y) + 0.5))
    hit = wp.mesh_query_ray(mesh, eye, d, 1.0e8)
    limit = float(1.0e8)
    if hit.result:
        limit = hit.t
    rgb, tr, n = field(data, eye, d, limit, cam, by_z)
    img[y, x] = rgb + tr * background[y // 2, x // 2]
    audit[y, x] = n


if __name__ == "__main__":
    from pxr import Usd, UsdGeom
    import numpy as np, os, sys, time
    from PIL import Image

    start = time.perf_counter()
    wp.init()
    wp.set_device("cuda:0")
    print("PRIMARY_DEVICE", wp.get_device().name)
    stage = Usd.Stage.Open(sys.argv[1])
    cache = UsdGeom.XformCache()
    products = [
        p
        for p in stage.Traverse()
        if p.GetTypeName() == "RenderProduct" and p.GetRelationship("camera").GetTargets()
    ]
    prod = products[int(os.getenv("PRODUCT_INDEX", "0"))]
    cam = stage.GetPrimAtPath(prod.GetRelationship("camera").GetTargets()[0])
    w, h = prod.GetAttribute("resolution").Get()
    fields = [p for p in stage.Traverse() if p.GetTypeName() == "ParticleField3DGaussianSplat"]
    if len(fields) != 1:
        raise ValueError("Expected one Gaussian prim")
    obj = fields[0]
    inv = np.linalg.inv(np.asarray(cache.GetLocalToWorldTransform(obj)))
    T = np.asarray(cache.GetLocalToWorldTransform(cam)) @ inv
    asset = Gaussian.create_from_usd(obj, min_response=1 / 255)
    if asset.sh_coeffs.shape[1] != 48:
        raise ValueError("SH3 required")
    data = asset.finalize(device="cuda:0")
    verts = []
    idx = []
    for p in stage.Traverse():
        if not p.IsA(UsdGeom.Mesh) or UsdGeom.Imageable(p).ComputeVisibility() == "invisible":
            continue
        m = UsdGeom.Mesh(p)
        M = np.asarray(cache.GetLocalToWorldTransform(p)) @ inv
        pts = np.asarray(m.GetPointsAttr().Get()) @ M[:3, :3] + M[3, :3]
        ix = np.asarray(m.GetFaceVertexIndicesAttr().Get()) + len(verts)
        verts.extend(pts)
        i = 0
        for n in m.GetFaceVertexCountsAttr().Get():
            for j in range(1, n - 1):
                idx.extend([ix[i], ix[i + j], ix[i + j + 1]])
            i += n
    mesh = wp.Mesh(
        points=wp.array(np.asarray(verts, dtype="f"), dtype=wp.vec3),
        indices=wp.array(np.asarray(idx, dtype="i"), dtype=int),
    )
    camera = UsdGeom.Camera(cam)
    assert camera.GetProjectionAttr().Get() == "perspective"
    assert (
        camera.GetHorizontalApertureOffsetAttr().Get()
        == camera.GetVerticalApertureOffsetAttr().Get()
        == 0
    )
    W, H = w * 2, h * 2
    f = W * camera.GetFocalLengthAttr().Get() / camera.GetHorizontalApertureAttr().Get()
    right, up, back = T[:3, :3]
    corner = -back * f - W * 0.5 * right + H * 0.5 * up
    bg = np.asarray(Image.open("/out/secondary.png").convert("RGB"), dtype="f") / 255
    assert bg.shape == (h, w, 3)
    buf = wp.empty((H, W), dtype=wp.vec3)
    count = wp.empty((H, W), dtype=int)
    args = [
        data,
        mesh.id,
        wp.vec3(*T[3, :3]),
        wp.vec3(*corner),
        wp.vec3(*right),
        wp.vec3(*(-up)),
        wp.array(bg, dtype=wp.vec3),
        buf,
        count,
    ]
    mode = os.environ.get("GS_ORDER", "original")
    if mode not in ("original", "cameraZ"):
        raise ValueError(mode)
    print("ORDER", mode)
    args.extend([wp.vec3(*(-back)), int(mode == "cameraZ")])
    wp.launch(compose, dim=(H, W), inputs=args)
    wp.synchronize()
    rgb = buf.numpy().reshape(h, 2, w, 2, 3).mean(axis=(1, 3))
    assert np.isfinite(rgb).all()
    print(
        "HIT_CAP_FRACTION",
        np.mean(count.numpy() >= 96),
        "EXTRA_BATCH",
        np.mean(count.numpy() > 96),
        "MAX_LOADED",
        count.numpy().max(),
    )
    Image.fromarray(np.clip(np.rint(rgb * 255), 0, 255).astype("uint8")).save("/out/hybrid.png")
    print("PRIMARY_DONE", time.perf_counter() - start)
