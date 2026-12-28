"""Validate saved observations on the CPU without reference poses or images."""

import argparse
import json
from pathlib import Path

import numpy as np

from channels import palette


def verify(folder):
    def read(name):
        return json.loads((folder / name).read_text())

    if not __debug__:
        raise RuntimeError("Run without Python optimization to enable all checks")
    status = read("child.json")
    assert status["functional_pass"] and status["phase"] == "complete"
    assert status["shutdown_code"] == 0 and "shutdown_error" not in status
    assert status["tensor_device_ordinal"] == 0 and status["physics_type"] == "PhysxCfg"
    assert status["sensor"] == "SensorTiledCamera" and status["completed_steps"] == 100
    assert abs(status["dt"] - 1 / 60) < 1e-8
    timing = read("timings.json")
    assert timing["backend"] == ["PhysxCfg", "SensorTiledCamera"]
    data = np.asarray(timing["data"])
    assert data.shape == (100, 6) and np.isfinite(data).all()
    assert np.array_equal(data[:, 0], np.arange(1, 101)) and np.all(data[:, -1] > 0)
    poses = np.load(folder / "poses.npy", allow_pickle=False)
    assert poses.shape == (100, 8, 7) and np.isfinite(poses).all()
    assert np.ptp(poses[:, :, 2], axis=0).min() > 0.01
    assert np.allclose(np.linalg.norm(poses[..., 3:], axis=-1), 1, atol=1e-4)
    labels = np.array([[0, 0]] + [timing["labels"][str(i)] for i in range(1, 9)])
    assert np.array_equal(labels[:, 1], np.arange(9))
    assert np.isin(labels[1:, 0], [1, 2, 3]).all()
    colors = np.array([palette(i) for i in range(10)], dtype=np.uint8)
    observed = set()
    for step in (5, 20, 50, 100):
        with np.load(folder / f"f{step}.npz", allow_pickle=False) as frame:
            verify_frame(frame, read(f"info{step}.json"), poses[step - 1], labels, colors)
            observed.update(np.unique(frame["instance"]).tolist())
            if step == 5:
                first = frame["z"]
            if step == 20:
                assert not np.array_equal(first, frame["z"]), "Depth did not change"
    assert set(range(1, 9)) <= observed, "One or more objects were never visible"
    print(f"PASS seed {status['seed']}, 100 PhysX steps, 8 views, {data[10:, -1].mean():.3f} ms/step")


def verify_frame(frame, info, poses, labels, colors):
    shape = (2, 480, 640)
    assert np.array_equal(frame["poses"], poses)
    assert np.array_equal(frame["cameras"][:, :3], [[2.5, 2.5, 2.5], [-2.5, -2.5, 2.5]])
    k = frame["K"]
    assert k.shape == (2, 3, 3) and np.isfinite(k).all()
    assert np.array_equal(k[0], k[1]) and k[0, 0, 0] == k[0, 1, 1] > 0
    assert np.array_equal(k[0, :2, 2], [320, 240])
    rgb, depth, normal = frame["rgb"], frame["distance_to_image_plane"], frame["normals"]
    assert rgb.shape == normal.shape == (*shape, 3) and rgb.dtype == np.uint8
    assert np.isfinite(normal).all() and depth.shape == (*shape, 1)
    assert np.isfinite(depth).all() and (depth > 0).all()
    assert np.array_equal(depth[..., 0], frame["z"])
    indices = frame["shape_index"]
    assert indices.shape == shape and indices.dtype == np.uint32 and indices.max() < 9
    for name, key, ids in [
        ("semantic_segmentation", "semantic", labels[indices, 0]),
        ("instance_segmentation", "instance", labels[indices, 1]),
        ("instance_id_segmentation_fast", None, indices + 1),
    ]:
        if key:
            assert np.array_equal(frame[key], ids), key
        assert np.array_equal(frame[name], colors[ids]), name
        metadata = info[name]["idToLabels"]
        assert all(str(palette(int(idx))) in metadata for idx in np.unique(ids)), name
    instances = info["instance_segmentation"]["idToLabels"]
    meshes = info["instance_id_segmentation_fast"]["idToLabels"]
    assert len(set(meshes.values())) == 9
    for idx in range(1, 9):
        root = instances[str(palette(idx))]
        assert root == f"/World/Objects/Obj_{idx - 1:02d}"
        assert meshes[str(palette(idx + 1))].startswith(root + "/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    verify(parser.parse_args().capture)
