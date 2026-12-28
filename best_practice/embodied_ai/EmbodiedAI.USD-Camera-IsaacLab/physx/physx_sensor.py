"""Render an independent PhysX scene with two software cameras."""

import json
import os
from pathlib import Path
import time

import numpy as np


def run(sim, entities, positions, targets):
    import newton
    import torch
    import warp as wp

    cfg = entities["camera"]
    assert type(sim.cfg.physics).__name__ == "PhysxCfg"
    assert not torch.count_nonzero(targets)
    print(
        "ACTIVE",
        type(sim.cfg.physics),
        sim.get_physics_dt(),
        cfg.data_types,
        flush=True,
    )
    folder = Path(os.environ["PROBE_OUT"])
    width, height = cfg.width, cfg.height
    focal, aperture = cfg.spawn.focal_length, cfg.spawn.horizontal_aperture
    assert (width, height) == (640, 480)
    device = str(sim.device)
    wp.set_device(device)
    builder = newton.ModelBuilder()
    from pxr import Usd, UsdGeom

    scene = Usd.Stage.Open(
        str(
            Path(os.environ["ISAACSIM_ASSET_ROOT"])
            / "Isaac/IsaacLab/Environments/Grid/default_ground_plane_checker_v1/default_ground_plane.usda"
        )
    )
    mesh = next(UsdGeom.Mesh(p) for p in scene.Traverse() if p.IsA(UsdGeom.Mesh))
    face = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
    assert face.size == 4
    transform = mesh.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    vertices = np.asarray(
        [tuple(transform.Transform(p)) for p in mesh.GetPointsAttr().Get()], dtype="f"
    )[face]
    uvs = np.asarray(mesh.GetPrim().GetAttribute("primvars:st").Get(), dtype="f")
    tex = next(
        a.Get().resolvedPath
        for p in scene.Traverse()
        for a in p.GetAttributes()
        if a.GetName() == "inputs:diffuse_texture"
    )
    assert Path(tex).is_file() and uvs.shape == (4, 2)
    visual = newton.Mesh(
        vertices,
        np.asarray([0, 1, 2, 0, 2, 3], dtype=np.int32),
        uvs=uvs,
        compute_inertia=False,
        texture=tex,
    )
    floor = builder.add_shape_mesh(body=-1, mesh=visual, color=(1.0, 1.0, 1.0))
    labels = {}
    bodies = [entities[f"rigid_object{i}"] for i in range(8)]
    for i, obj in enumerate(bodies):
        spawn = obj.cfg.spawn
        body = builder.add_body(label=f"object_{i}", is_kinematic=True)
        assert body == i
        opts = dict(body=body, color=tuple(spawn.visual_material.diffuse_color))
        opts["color"] = tuple(
            12.92 * x if x <= 0.0031308 else 1.055 * x ** (1 / 2.4) - 0.055
            for x in opts["color"]
        )
        if type(spawn).__name__ == "CuboidCfg":
            x, y, z = spawn.size
            shape = builder.add_shape_box(hx=x / 2, hy=y / 2, hz=z / 2, **opts)
            tag = 1
        elif type(spawn).__name__ in ("ConeCfg", "CylinderCfg"):
            from primitive import display_mesh

            cone = type(spawn).__name__ == "ConeCfg"
            visual = display_mesh(newton, spawn.radius, spawn.height, cone)
            shape = builder.add_shape_mesh(mesh=visual, **opts)
            tag = 2 if cone else 3
        else:
            raise ValueError(type(spawn).__name__)
        labels[int(shape)] = (tag, i + 1)
    assert len(labels) == 8
    model = builder.finalize(device=device)
    state = model.state()
    dst = wp.to_torch(state.body_q).reshape(8, 7)
    sensor = newton.sensors.SensorTiledCamera(
        model,
        default_render_config=newton.sensors.SensorTiledCamera.RenderConfig(
            enable_shadows=True, enable_textures=True
        ),
    )
    sensor.utils.create_default_light(
        enable_shadows=True, direction=wp.vec3(0.0, 0.0, -1.0)
    )
    rays = sensor.utils.compute_camera_rays_pinhole(
        width,
        height,
        focal_length=[focal] * 2,
        horizontal_aperture=[aperture] * 2,
        vertical_aperture=[aperture * height / width] * 2,
    )
    views = []
    for xyz in positions.cpu().tolist():
        p = wp.vec3(*xyz)
        z = wp.normalize(p)
        x = wp.normalize(wp.cross(wp.vec3(0.0, 0.0, 1.0), z))
        y = wp.cross(z, x)
        q = wp.quat_from_matrix(
            wp.mat33(x[0], y[0], z[0], x[1], y[1], z[1], x[2], y[2], z[2])
        )
        views.append([*p, *q])
    tf = wp.array(np.asarray(views, dtype="f").reshape(2, 1, 7), dtype=wp.transform)
    outputs = dict(
        color_image=wp.uint32,
        normal_image=wp.vec3,
        forward_depth_image=float,
        shape_index_image=wp.uint32,
    )
    out = {k: wp.zeros((1, 2, height, width), dtype=t) for k, t in outputs.items()}
    from channels import build, frame, intrinsics
    import omni.usd

    lut, info = build(omni.usd.get_context().get_stage(), bodies, labels, floor, model.shape_count)
    K = intrinsics(width, height, focal, aperture)
    from tonemap import color_and_masks
    table = wp.from_torch(lut.view(torch.int32).flatten(), dtype=wp.uint32)
    mask_words = wp.empty((2, height, width, 4), dtype=wp.uint32, device=device)
    packed = wp.to_torch(mask_words).view(torch.uint8)

    channels = dict(out)
    rgb = channels.pop("color_image")
    hdr = wp.zeros((1, 2, height, width), dtype=wp.vec3, device=device)
    records, trajectory = [], []
    observed = set()
    initial_depth = None
    clock = time.perf_counter

    def render():
        model.bvh_refit_shapes(state)
        sensor.update(state, tf, rays, hdr_color_image=hdr, **channels)
        wp.launch(
            color_and_masks,
            dim=rgb.size,
            inputs=[hdr.flatten(), out["shape_index_image"].flatten(), table, out["normal_image"].flatten(), int(floor),
                    rgb.flatten(), mask_words.flatten(), model.shape_count, 2.0],
            device=device,
            block_dim=256,
        )

    for step in range(1, 101):
        torch.cuda.synchronize()
        start = clock()
        sim.step()
        torch.cuda.synchronize()
        boundary = clock()
        poses = []
        for body in bodies:
            body.update(sim.get_physics_dt())
            q = body.data.root_link_pose_w
            poses.append((q.torch if hasattr(q, "torch") else q).reshape(7))
        # The pinned IsaacLab root poses and the Warp transform both store XYZW.
        dst.copy_(torch.stack(poses))
        torch.cuda.synchronize()
        synced = clock()
        # Keep the graph buffers alive and update the BVH inside every replay.
        if step == 1:
            render()
            wp.synchronize()
            with wp.ScopedCapture(device=device) as capture:
                render()
            graph = capture.graph
        wp.capture_launch(graph)
        wp.synchronize()
        rendered = clock()
        surfaces = packed[..., 10:14]
        assert surfaces.shape == (2, height, width, 4)
        torch.cuda.synchronize()
        end = clock()
        records.append(
            [
                step,
                (boundary - start) * 1e3,
                (synced - boundary) * 1e3,
                (rendered - synced) * 1e3,
                (end - rendered) * 1e3,
                (end - start) * 1e3,
            ]
        )
        trajectory.append(dst.cpu().numpy().copy())
        if step in (5, 20, 50, 100):
            a = {k: v.numpy()[0] for k, v in out.items()}
            color = (
                a["color_image"]
                .view(np.uint8)
                .reshape(2, height, width, 4)[..., :3]
                .copy()
            )
            depth = a["forward_depth_image"]
            mask = packed.cpu().numpy()
            observed.update(np.unique(mask[..., 1]).tolist())
            if step == 5:
                initial_depth = depth.copy()
            elif step == 20 and np.array_equal(initial_depth, depth):
                raise ValueError("Moving PhysX bodies produced stale depths")
            for i in (0, 1):
                assert np.isfinite(depth[i]).all() and np.all(depth[i] > 0), step
                assert color[i].std() > 0 and len(np.unique(mask[i, ..., 1])) >= 3
            data = frame(color, depth, a["normal_image"], mask)
            assert set(data) == set(cfg.data_types)
            (folder / f"info{step}.json").write_text(json.dumps(info, indent=2))
            np.savez_compressed(
                folder / f"f{step}.npz",
                **data,
                K=K,
                z=depth,
                shape_index=a["shape_index_image"],
                semantic=mask[..., 0],
                instance=mask[..., 1],
                poses=trajectory[-1],
                cameras=views,
            )
            print("VALID_FRAME", step, labels, flush=True)
    if not set(range(1, 9)).issubset(observed):
        raise ValueError(
            f"Missing object IDs in the seeded dual view: {sorted(observed)}"
        )
    np.save(folder / "poses.npy", np.asarray(trajectory))
    (folder / "timings.json").write_text(
        json.dumps(
            dict(
                backend=["PhysxCfg", "SensorTiledCamera"],
                labels=labels,
                columns=[
                    "step",
                    "simulation_ms",
                    "poses_ms",
                    "camera_ms",
                    "labels_ms",
                    "total_ms",
                ],
                data=records,
            )
        )
    )
    print("DONE", np.mean(records[10:], axis=0))
