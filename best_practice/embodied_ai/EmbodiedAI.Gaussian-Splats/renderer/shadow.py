from split_kernel import Scene
import OpenEXR
from sample import offset
import warp as wp
from newton import Gaussian
import json
from time import perf_counter as clock

if __name__ == "__main__":
    from pxr import Usd, UsdGeom
    import numpy as np, os, time
    from PIL import Image

    start = time.perf_counter()
    wp.init()
    if wp.get_cuda_device_count() != 1:
        raise RuntimeError("Expected one visible device per worker")
    wp.set_device("cuda:0")
    print("PRIMARY_DEVICE", wp.get_device().name)
    stage = Usd.Stage.Open(os.environ["SCENE"])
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
    names = ["background"]
    ids = [0]
    for p in stage.Traverse():
        if not p.IsA(UsdGeom.Mesh) or UsdGeom.Imageable(p).ComputeVisibility() == "invisible":
            continue
        m = UsdGeom.Mesh(p)
        names.append(str(p.GetPath()))
        M = np.asarray(cache.GetLocalToWorldTransform(p)) @ inv
        pts = np.asarray(m.GetPointsAttr().Get()) @ M[:3, :3] + M[3, :3]
        ix = np.asarray(m.GetFaceVertexIndicesAttr().Get()) + len(verts)
        verts.extend(pts)
        i = 0
        for n in m.GetFaceVertexCountsAttr().Get():
            for j in range(1, n - 1):
                idx.extend([ix[i], ix[i + j], ix[i + j + 1]])
            ids.extend([len(names) - 1] * (n - 2))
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
    if (w, h) != (768, 512):
        raise ValueError("Expected 768 by 512")
    W, H = w, h
    rank = int(os.environ["PPU_ID"])
    parts = int(os.environ["PARTS"])
    assert H % parts == 0 and 0 <= rank < parts
    stripe = [rank, parts]
    rows = H // parts
    f = W * camera.GetFocalLengthAttr().Get() / camera.GetHorizontalApertureAttr().Get()
    right, up, back = T[:3, :3]
    corner = -back * f - W * 0.5 * right + H * 0.5 * up
    assert np.allclose(T[:3, :3] @ T[:3, :3].T, np.eye(3) * np.linalg.norm(back) ** 2)
    scale = UsdGeom.GetStageMetersPerUnit(stage) / np.linalg.norm(back)
    y, x = np.mgrid[:H, :W]
    slopes = np.stack(((x + 0.5 - W / 2) / f, (H / 2 - y - 0.5) / f, np.ones_like(x)), axis=-1)
    buf = wp.empty((H * 2, W * 2), dtype=wp.vec3)
    count = wp.empty((H * 2, W * 2), dtype=int)
    dep = wp.empty((rows, W, 8), dtype=float)

    assert os.environ["SCENE"] == "gaussian_splats_local.usda"
    s = stage
    world_cam = np.asarray(cache.GetLocalToWorldTransform(cam))
    eye = wp.vec3(*(world_cam[3, :3] / 100))
    assert np.allclose(
        np.asarray(cache.GetLocalToWorldTransform(obj)),
        [[100, 0, 0, 0], [0, -100, 0, 0], [0, 0, -100, 0], [0, 58, 0, 1]],
        atol=1e-5,
    )

    def geometry(glass):
        verts = []
        tri = []
        normals = []
        mats = []
        centers = []
        for kind, path in enumerate(
            ["/World/sphere/Sphere", "/World/sphere/Sphere_01", "/World/Ground/ground"], 1
        ):
            prim = s.GetPrimAtPath(path)
            m = UsdGeom.Mesh(prim)
            T = np.asarray(cache.GetLocalToWorldTransform(prim))
            a = np.asarray(m.GetPointsAttr().Get())
            v = (a @ T[:3, :3] + T[3, :3]) / 100
            center = (v.min(0) + v.max(0)) / 2
            if glass and kind == 1:
                delta = np.array([3.0, 1.45, 0.0]) - center
                center = center + delta
                v = v + delta
            centers.append(wp.vec3(*center))
            if kind == 1:
                rad = float(np.median(np.linalg.norm(v - center, axis=1)))
            ix = np.asarray(m.GetFaceVertexIndicesAttr().Get())
            ns = m.GetNormalsAttr().Get()
            mode = m.GetNormalsInterpolation()
            if ns is not None:
                ns = np.asarray(ns) @ np.linalg.inv(T[:3, :3]).T
                ns = ns / np.maximum(np.linalg.norm(ns, axis=1, keepdims=True), 1e-10)
            offset = len(verts)
            verts.extend(v)
            start = 0
            for face, size in enumerate(m.GetFaceVertexCountsAttr().Get()):
                for j in range(1, size - 1):
                    corners = np.array([start, start + j, start + j + 1])
                    idx = ix[corners]
                    tri.extend(idx + offset)
                    mats.append(kind)
                    if ns is None:
                        normal = np.cross(v[idx[1]] - v[idx[0]], v[idx[2]] - v[idx[0]])
                        normals.extend([normal / np.linalg.norm(normal)] * 3)
                    elif mode == "faceVarying":
                        normals.extend(ns[corners])
                    elif mode in ("vertex", "varying"):
                        normals.extend(ns[idx])
                    else:
                        normals.extend([ns[face if mode == "uniform" else 0]] * 3)
                start += size
            print(path, len(v), mats.count(kind), mode, len(ns) if ns is not None else 0)
        mesh = wp.Mesh(
            points=wp.array(np.asarray(verts, dtype="f"), dtype=wp.vec3),
            indices=wp.array(np.array(tri, dtype="i"), dtype=int),
        )
        sc = Scene()
        sc.floor_tex = ground_tex
        sc.mesh = mesh.id
        sc.materials = wp.array(mats, dtype=int)
        sc.normals = wp.array(np.array(normals, dtype="f"), dtype=wp.vec3)
        sc.grey, sc.chrome = centers[:2]
        sc.radius = rad
        sc.ior = 1.5 if glass else 0.0
        sc.tex = tex
        sc.yaw = angle
        sc.f0 = f0
        sc.rough = rough
        return mesh, sc

    dome = s.GetPrimAtPath("/World/Dome")
    env = dome.GetAttribute("inputs:texture:file").Get().resolvedPath
    hdr = np.asarray(OpenEXR.File(env).channels()["RGB"].pixels, dtype=np.float32)
    tex = wp.array(hdr, dtype=wp.vec3)
    angle = float(np.deg2rad(dome.GetAttribute("xformOp:rotateXYZ").Get()[1]))
    print("hdr", hdr.shape, np.percentile(hdr, [10, 50, 90, 99, 100]))
    report = {}
    shader = s.GetPrimAtPath("/World/Looks/chrome/Shader")
    rough = float(shader.GetAttribute("inputs:reflection_roughness_constant").Get())
    f0 = float(shader.GetAttribute("inputs:diffuse_color_constant").Get()[0])

    texture = (
        s.GetPrimAtPath("/World/Ground/Looks/ground_srf/Shader")
        .GetAttribute("inputs:diffuse_texture")
        .Get()
        .resolvedPath
    )
    with Image.open(texture) as tile:
        print("floor", texture, tile.size)
        mip = tile.convert("RGB").resize((2048, 2048), Image.Resampling.BOX)
    ground_tex = wp.array(np.asarray(mip, dtype="f") / 255.0, dtype=wp.vec3)
    world_mesh, sc = geometry(False)
    audit = wp.empty_like(buf)
    args = [
        sc,
        data,
        eye,
        wp.vec3(*world_cam[0, :3]),
        wp.vec3(*world_cam[1, :3]),
        wp.vec3(*(-world_cam[2, :3])),
        f * 2,
        6,
        buf,
        audit,
    ]
    mode = os.environ["TEST"]
    frames = int(os.environ["FRAMES"])
    from tiles import direct, tiled_depth, build
    from parallel_kernel import surfaces, parallel_reflection, resolve

    samples = wp.empty((4, H * 2, W * 2), dtype=wp.vec3)
    assert sc.ior == 0.0
    tb = clock()
    grid = build(data, T, f, W, H, int(mode))
    wp.synchronize()
    print("GRID_INIT", clock() - tb)
    tb = clock()
    grid = build(data, T, f, W, H, int(mode))
    wp.synchronize()
    print("GRID_REBUILD", clock() - tb)
    import raycost as rc

    def launch(kernel, dim, params, block=256):
        wp.launch(kernel, dim=dim, inputs=params, block_dim=block)

    full = (rows * 2, W * 2)
    launch(direct, full, args[1:7] + args[-2:] + [world_mesh.id] + grid + stripe)
    launch(surfaces, full, args + stripe)
    wp.synchronize()
    num = wp.zeros(1, dtype=int)
    pixels = wp.empty(4 * W * H, dtype=int)

    def collect():
        num.zero_()
        launch(rc.collect, full, [audit, pixels, num] + stripe)
        return int(num.numpy()[0]) * 4

    nr = collect()
    print("RAYS", nr)
    orig = wp.empty(nr, dtype=wp.vec3)
    dirs = wp.empty_like(orig)
    weights = wp.empty(nr, dtype=float)
    bounds = wp.empty_like(weights)
    result = wp.zeros(nr, dtype=wp.vec3)
    emit_args = [sc] + args[2:7] + [2 * W, pixels, orig, dirs, weights, 2 * H]
    ray_args = [orig, dirs, weights]
    gs_args = [data] + ray_args + [bounds, result]
    walk_args = [sc, data, pixels] + ray_args + [samples]

    def emit():
        launch(rc.emit, nr, emit_args)

    def trace(block):
        launch(rc.trace, nr, walk_args, block)

    def base(block):
        launch(parallel_reflection, (4, H * 2, W * 2), args + [samples], block)

    def compact():
        assert collect() == nr
        emit()
        trace(256)

    import grouped as g
    from warp.utils import radix_sort_pairs

    keys = wp.empty(2 * nr, dtype=int)
    order = wp.empty_like(keys)
    kinds = wp.empty(nr, dtype=int)
    normals = wp.empty_like(orig)
    trans = wp.empty_like(weights)
    centers = data.transforms.numpy()[:, :3]
    avg = (centers.min(0) + centers.max(0)) * 0.5
    target = wp.vec3(float(avg[0]), float(0.58 - avg[1]), float(-avg[2]))

    def group():
        launch(g.group, nr, [orig, dirs, target, keys, order])
        radix_sort_pairs(keys, order, nr)

    def lookup():
        launch(g.lookup, nr, [sc] + ray_args + [bounds, kinds, normals])

    def shade(sort):
        launch(g.ordered_field, nr, [data] + ray_args + [bounds, order, sort, result, trans])

    def finish():
        launch(g.finish, nr, walk_args + [bounds, kinds, normals, result, trans])

    def pipeline(sort):
        assert collect() == nr
        emit()
        lookup()
        if sort:
            group()
        shade(sort)
        finish()

    import sun

    # Outer bounds of all support ellipsoids in this asset's world transform.
    trf = data.transforms.numpy().astype(float)
    scales = data.scales.numpy().astype(float)
    op = data.opacities.numpy().astype(float)
    xq, yq, zq, rq = trf[:, 3:].T
    rot = np.stack(
        [
            1 - 2 * (yq * yq + zq * zq),
            2 * (xq * yq - rq * zq),
            2 * (xq * zq + rq * yq),
            2 * (xq * yq + rq * zq),
            1 - 2 * (xq * xq + zq * zq),
            2 * (yq * zq - rq * xq),
            2 * (xq * zq - rq * yq),
            2 * (yq * zq + rq * xq),
            1 - 2 * (xq * xq + yq * yq),
        ],
        axis=1,
    ).reshape(-1, 3, 3)
    factor = np.sqrt(-2 * np.log(np.clip(float(data.min_response) / np.maximum(op, 1e-6), 1e-6, 0.97)))
    ext = np.linalg.norm(rot * scales[:, None, :], axis=2) * factor[:, None] + 0.0001
    ctr = trf[:, :3] * [1, -1, -1] + [0, 0.58, 0]
    low = wp.vec3(*(ctr - ext).min(0))
    high = wp.vec3(*(ctr + ext).max(0))
    floor_ids = wp.empty(W * H * 4, dtype=int)
    floor_n = wp.zeros(1, dtype=int)

    def gather():
        floor_n.zero_()
        launch(sun.collect, full, [audit, floor_ids, floor_n] + stripe)
        return int(floor_n.numpy()[0])

    count_floor = gather()
    ray_count = count_floor * 6
    points = wp.empty(count_floor, dtype=wp.vec3)
    directions = wp.empty(ray_count, dtype=wp.vec3)
    vis = wp.empty(ray_count, dtype=float)
    active = wp.zeros(1, dtype=int)
    indices = wp.empty(ray_count * 2, dtype=int)
    spatial = wp.empty_like(indices)
    print("GROUND", count_floor, ray_count, low, high)

    def emit_sun():
        launch(sun.generate, count_floor, args[2:7] + [audit, floor_ids, points, directions])

    def select_sun(sort):
        active.zero_()
        launch(
            sun.classify,
            ray_count,
            [world_mesh.id, points, directions, low, high, vis, active, indices, spatial, sort],
        )
        return int(active.numpy()[0])

    def sun_query(n, block):
        if n:
            params = [points, directions, vis, indices]
            if variant & 1:
                launch(backend.gaussian, n, [data] + cache + params, block)
            else:
                launch(sun.gaussian, n, [data] + params, block)

    def apply_sun(image):
        launch(sun.combine, count_floor, [sc, image, audit, floor_ids, points, vis])

    def ground(image, sort, block):
        if gather() != count_floor:
            raise RuntimeError("Fixed camera required")
        emit_sun()
        n = select_sun(sort)
        if sort and n:
            radix_sort_pairs(spatial, indices, n)
        sun_query(n, block)
        apply_sun(image)

    import fastpath

    reduced = wp.empty((rows, W), dtype=wp.vec3)
    valid = wp.zeros(1, dtype=int)

    def mark():
        if profile:
            wp.synchronize()
        return clock()

    from tiles import local_direct, local_depth

    grid4 = grid
    grid2 = build(data, T, f, W, H, 2)
    assert rows % 4 == 0 and W % 4 == 0
    import lean

    bounce_ids = wp.empty(nr, dtype=int)
    bounce_n = wp.zeros(1, dtype=int)
    extra = walk_args + [bounds, kinds, normals, result, trans, bounce_ids, bounce_n]

    def filtered(mode):
        if collect() != nr:
            raise RuntimeError("Fixed camera required")
        emit()
        lookup()
        tl = mark()
        valid.zero_()
        launch(
            fastpath.candidates,
            nr,
            ray_args + [bounds, low, high, target, keys, order, valid, result, trans, reflection_order],
        )
        n = int(valid.numpy()[0])
        if n:
            radix_sort_pairs(keys, order, n)
            tm = mark()
            params = ray_args + [bounds, order, 1, result, trans]
            if variant & 2:
                launch(backend.ordered_field, n, [data] + cache + params, block)
            else:
                launch(g.ordered_field, n, [data] + params, block)
        else:
            tm = mark()
        tq = mark()
        nb = -1
        if mode & 1:
            bounce_n.zero_()
            launch(lean.simple, nr, extra)
            nb = int(bounce_n.numpy()[0])
            if nb:
                launch(lean.bounced, nb, extra, 64)
        else:
            finish()
        return n, tl, tm, tq, nb

    def depth_read(frame):
        dx, dy = offset(frame + 1)
        c = corner + dx * right - dy * up
        dep.zero_()
        wp.launch(
            local_depth if local else tiled_depth,
            dim=rows * W if local else (rows, W),
            inputs=[
                data,
                mesh.id,
                wp.vec3(*T[3, :3]),
                wp.vec3(*c),
                wp.vec3(*right),
                wp.vec3(*(-up)),
                wp.vec3(*(-back)),
                float(np.linalg.norm(back)),
                dep,
            ]
            + grid
            + stripe,
        )
        wp.synchronize()
        return dep.numpy(), dx, dy

    def reconstruct(a, dx, dy):
        u = slopes[0, :, 0] + dx / f
        v = slopes[rank::parts, 0, 1:2] - dy / f
        mesh_z = (a[:, :, 0] * scale / np.sqrt(u * u + v * v + 1.0)).astype("f")
        gaussian = (a[:, :, 5] * scale).astype("f")
        alpha = a[:, :, 6]
        fg = alpha >= np.where(mesh_z > 0, 0.5, 0.01)
        z = np.where(fg, gaussian, mesh_z)
        xyz = np.empty((rows, W, 3), dtype="f")
        xyz[:, :, 0] = u * z
        xyz[:, :, 1] = v * z
        xyz[:, :, 2] = -z
        xyz[z <= 0] = np.nan
        risk = (mesh_z - gaussian > 1) & (gaussian > 0) & (a[:, :, 7] < 48)
        return z, xyz, alpha, risk

    import cached, reciprocal
    from ipc import worker

    print("SORT", data.sorting_mode)
    assert int(data.sorting_mode) == 0
    N = len(trf)
    t0 = clock()
    cache = [wp.empty(N, dtype=wp.transform), wp.empty(N, dtype=wp.vec4)]
    wp.synchronize()
    talloc = clock()

    def prepare():
        launch(cached.prepare, N, [data] + cache)
        wp.synchronize()

    prepare()
    tc = clock()
    cost = []
    for _ in range(20):
        start = clock()
        prepare()
        cost.append((clock() - start) * 1000)
    print("PREP", N, N * 44, (talloc - t0) * 1000, (tc - talloc) * 1000, float(np.median(cost)))
    import tight

    trees = {0: asset.bvh}
    lo = wp.empty(N, dtype=wp.vec3)
    hi = wp.empty_like(lo)
    launch(tight.bounds, N, [data, lo, hi])
    wp.synchronize()
    ts0 = clock()
    launch(tight.bounds, N, [data, lo, hi])
    wp.synchronize()
    print("BOUNDS_MS", (clock() - ts0) * 1000)
    choices = list(map(int, os.environ["MODES"].split(",")))

    def tree_ids(x):
        return {5: (3, 1), 6: (1, 3)}.get(x, (x, x))

    for m in sorted({k for x in choices for k in tree_ids(x)}):
        if not m:
            continue
        t0 = clock()
        if m == 1:
            obj = wp.Bvh(wp.clone(asset.bvh.lowers), wp.clone(asset.bvh.uppers), constructor="lbvh")
            wp.synchronize()
            t0 = clock()
            wp.copy(obj.lowers, lo)
            wp.copy(obj.uppers, hi)
            obj.refit()
        else:
            obj = wp.Bvh(lo, hi, constructor={2: "lbvh", 3: "sah", 4: "median"}[m])
        wp.synchronize()
        print("TREE_MS", m, (clock() - t0) * 1000)
        trees[m] = obj
    for frame, out, stats in worker(rank, parts, H, W):
        m, frame = divmod(frame, 16)
        reflected, shaded = tree_ids(m)
        data.bvh_id = trees[shaded].id
        variant = 11
        reflection_order = shadow_order = 0
        mode = 12
        grid = grid2 if mode & 8 else grid4
        local = bool(mode & 4)
        block = int(os.environ.get("BLOCK", 64))
        backend = reciprocal if variant & 8 else cached
        profile = bool(variant & 4)
        overlap = True
        t = clock()
        if overlap:
            geo = depth_read(frame)
        start_rgb = clock()
        wp.launch(
            local_direct if local else direct,
            dim=rows * W * 4 if local else full,
            inputs=args[1:7] + args[-2:] + [world_mesh.id] + grid + stripe,
        )
        if overlap:
            z, xyz, alpha, risk = reconstruct(*geo)
        wp.synchronize()
        tp = clock()
        wp.launch(surfaces, dim=full, inputs=args + stripe)
        wp.synchronize()
        ts = clock()
        ground(buf, 1 + shadow_order, block)
        wp.synchronize()
        th = clock()
        data.bvh_id = trees[reflected].id
        fast = True
        if fast:
            nactive, tl, tm, tq, nb = filtered(mode)
        else:
            pipeline(1)
            nactive = nr
        if profile:
            wp.synchronize()
        te = clock()
        wp.launch(resolve, dim=full, inputs=[buf, audit, samples] + stripe)
        if profile:
            wp.synchronize()
        t1 = clock()
        if fast:
            launch(fastpath.reduce_rgb, (rows, W), [buf, reduced] + stripe)
        raw = (reduced if fast else buf).numpy()
        t2 = clock()
        rgb = raw if fast else raw.reshape(H, 2, W, 2, 3).mean(axis=(1, 3))
        assert np.isfinite(rgb).all()
        rgb = np.clip(np.rint(rgb * 255), 0, 255).astype("uint8")
        t3 = clock()
        if not overlap:
            geo = depth_read(frame)
            z, xyz, alpha, risk = reconstruct(*geo)
        t6 = clock()
        for dst, value in zip(out, (rgb, z, xyz, alpha, risk)):
            dst[rank::parts] = value
        stats[:] = [
            tp - start_rgb,
            ts - tp,
            th - ts,
            t3 - th,
            t3 - te,
            start_rgb - t,
            t6 - t3,
            clock() - t6,
            nactive,
            nr,
            tl - th,
            tm - tl,
            tq - tm,
            te - tq,
            nb,
        ]

    if parts == 1:
        import counts

        for m, tree in trees.items():
            data.bvh_id = tree.id
            stats = {}
            for tag, kernel, sz, args2 in [
                ("reflection", counts.reflect, nactive, [orig, dirs, bounds, order]),
                ("shadow", counts.gaussian, int(active.numpy()[0]), [points, directions, indices]),
            ]:
                counters = wp.zeros((sz, 3), dtype=int)
                launch(kernel, sz, [data] + cache + args2 + [counters], 64)
                wp.synchronize()
                v = counters.numpy()
                stats[tag] = dict(
                    rays=sz,
                    candidates=int(v[:, 0].sum()),
                    accepted=int(v[:, 1].sum()),
                    empty=int((v[:, 1] == 0).sum()),
                    candidate_p50_p95_p99_max=np.percentile(v[:, 0], [50, 95, 99, 100]).tolist(),
                )
                if tag == "reflection":
                    stats[tag].update(full48=int((v[:, 2] == 48).sum()))
            with open(f"/out/candidates{m}.json", "w") as fobj:
                json.dump(stats, fobj)
