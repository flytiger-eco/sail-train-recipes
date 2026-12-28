"""Use the staged PhysX plugins with the original USD tutorial and a sensor-only camera."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import types

if not __debug__:
    raise RuntimeError("Run with Python assertions enabled")

root = Path(os.environ["ROOT"])
amp = Path(os.environ["PHYSX_ROOT"])
out = Path(os.environ["PROBE_OUT"])
sys.path.insert(0, "/stage/src")
import run_customer_scene_b as launcher


def camera_run(rep):
    import numpy as np
    import random
    import torch
    import omni.usd
    import isaaclab.sim as sim_utils
    from isaaclab_physx.physics import PhysxCfg
    from isaaclab.assets import RigidObjectCfg, RigidObject
    from isaaclab.sensors.camera import CameraCfg
    from isaaclab_physx.renderers import IsaacRtxRendererCfg
    from physx_sensor import run

    tutorial = root / "dst/IsaacLab/scripts/tutorials/04_sensors/run_usd_camera.py"
    text = tutorial.read_text()
    # Evaluate only the pinned scene definitions with software camera creation deferred.
    assert (
        hashlib.sha256(text.encode()).hexdigest()
        == "41c3b5346507f075fa26d01370bfae122f9ed544e3719b3b76a07e64bbef8c84"
    )
    subset = text[text.index("def define_sensor") : text.index("def run_simulator")]
    assert subset.count("camera = instantiate(camera_cfg)") == 1
    subset = subset.replace("camera = instantiate(camera_cfg)", "camera = camera_cfg")
    seed = int(os.environ["SCENE_SEED"])
    loop = "    for i in range(8):"
    assert subset.count(loop) == 1
    subset = subset.replace(
        loop, f"    random.seed({seed})\n    np.random.seed({seed})\n" + loop, 1
    )
    env = dict(locals(), Camera=CameraCfg)
    exec(compile(subset, str(tutorial), "exec"), env)
    use_fabric = True
    sim_cfg = sim_utils.SimulationCfg(
        device="cuda:0", physics=PhysxCfg(), visualizer_cfgs=[], use_fabric=use_fabric
    )
    print("CONFIG", type(sim_cfg.physics).__name__, sim_cfg.dt, use_fabric)
    if omni.usd.get_context().get_stage() is None:
        omni.usd.get_context().new_stage()
    sim = sim_utils.SimulationContext(sim_cfg)
    rep["seed"] = seed
    rep["usd_display_mesh"] = True
    rep["camera_enabled"] = True
    rep["sensor"] = "SensorTiledCamera"
    rep["display_gain"] = 2.0
    rep["graph_mode"] = "2"
    entities = env["design_scene"]()
    rng = random.Random(seed)
    expected_positions = (np.random.RandomState(seed).rand(8, 3) - [0.05, 0.05, -1]) * [
        1.5,
        1.5,
        0.5,
    ]
    for i in range(8):
        cfg_item = entities[f"rigid_object{i}"].cfg
        color = tuple(rng.random() for _ in range(3))
        kind = rng.choice(["CuboidCfg", "ConeCfg", "CylinderCfg"])
        compare_pos = np.asarray(cfg_item.init_state.pos)
        assert np.allclose(expected_positions[i], compare_pos, atol=1.0e-6, rtol=0), (
            i,
            compare_pos,
        )
        assert tuple(cfg_item.spawn.visual_material.diffuse_color) == color, (i, color)
        assert type(cfg_item.spawn).__name__ == kind, (i, kind)
    print("VERIFIED_INPUTS", seed)
    from pxr import UsdPhysics, Usd

    stage = omni.usd.get_context().get_stage()
    names = {"bodies": UsdPhysics.RigidBodyAPI, "colliders": UsdPhysics.CollisionAPI}
    scene = {
        key: [
            str(q.GetPath())
            for q in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies())
            if q.HasAPI(api)
        ]
        for key, api in names.items()
    }
    (out / "geometry.json").write_text(json.dumps(scene, indent=2))
    print("GEOMETRY", scene)
    assert len(scene["bodies"]) == 8 and len(scene["colliders"]) >= 9
    stage.Export(str(out / "scene.usda"))
    print("RESET")
    sim.reset()
    init = np.array(
        [
            entities[f"rigid_object{i}"].data.root_link_pose_w.torch[0].cpu().numpy()
            for i in range(8)
        ]
    )
    np.save(out / "reset.npy", init)
    print("RESETPOSE", init[:, :3])
    view = sim.physics_manager.get_physics_sim_view()
    rep["tensor_device_ordinal"] = view.device_ordinal
    assert view.device_ordinal == 0
    rep["fabric"] = use_fabric
    rep["physics_type"] = type(sim.cfg.physics).__name__
    rep["dt"] = sim.get_physics_dt()
    assert abs(rep["dt"] - 1 / 60) < 1e-8
    run(
        sim,
        entities,
        torch.tensor([[2.5, 2.5, 2.5], [-2.5, -2.5, 2.5]], device=sim.device),
        torch.zeros((2, 3), device=sim.device),
    )
    actual = np.load(out / "poses.npy", allow_pickle=False)
    assert actual.shape == (100, 8, 7) and np.isfinite(actual).all()
    assert np.ptp(actual[:, :, 2], axis=0).min() > 0.01
    rep["completed_steps"] = len(actual)
    # Keep all trajectory comparisons outside the live process.
    sim.stop()
    for key in list(entities):
        if key.startswith("rigid_object"):
            body = entities[key]
            body._root_view = None
            body._physics_sim_view = None
            if getattr(body, "_data", None) is not None:
                body._data._physics_sim_view = None
                body._data._root_view = None
            del body
    del entities, view
    import gc

    gc.collect()


source = amp / "probe_kit_gpu.py"
script = source.read_bytes()
assert (
    hashlib.sha256(script).hexdigest()
    == "9c0f4c5f9520461f399e68ebf90004254ed5202719e392f1bde52f5bbf4bc93a"
)
# Borrow the verified Kit bootstrap only. Return before any training imports.
script = script.decode("utf-8")
key = "            from isaaclab_tasks.contrib.humanoid_amp.humanoid_amp_env_cfg import HumanoidAmpWalkEnvCfg"
assert script.count(key) == 1
script = script.replace(
    key,
    """            phase('dual_camera')
            camera_run(rep)
            rep['functional_pass']=True
            phase('complete')
            return 0
"""
    + key,
)
mod = types.ModuleType("isolated_host")
mod.__file__ = str(source)
mod.camera_run = camera_run
exec(compile(script, str(source), "exec"), mod.__dict__)


def start(ns, rep):
    sys.path.insert(0, str(ns.kit_root.resolve()))
    import kit_app

    entry = kit_app.KitApp.startup

    def go(app, argv):
        return entry(app, launcher.normalize_kit_paths(argv, amp, out))

    kit_app.KitApp.startup = go
    try:
        app = start_kit(ns, rep)
    finally:
        kit_app.KitApp.startup = entry
    return launcher.attach_kit_shutdown(app, out)


start_kit = mod.start_isolated_kit
mod.start_isolated_kit = start
ns = argparse.Namespace(
    mode="amp",
    amp_check="train",
    drive_compat="none",
    sim_device="cuda:0",
    precision_steps=32,
    precision_ref=None,
    kit_root=Path(os.environ["KIT"]),
    extension_root=Path(os.environ["EXT"]),
    dependency_root=Path(os.environ["DEP"]),
    gpu=0,
    native_backtrace=False,
    out=out,
    child=True,
)
sys.exit(mod.child(ns))
