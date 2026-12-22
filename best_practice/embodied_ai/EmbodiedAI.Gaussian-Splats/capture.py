"""Run from gaussian-splats, using its existing .venv. Set CAPTURE_DIR to a new directory."""

from pathlib import Path
import time, json, os
from time import perf_counter as clock
import numpy as np
import ovrtx, ovstage

out = Path(os.environ["CAPTURE_DIR"]).resolve()
out.mkdir(parents=True, exist_ok=False)
renderer = ovrtx.Renderer(config=ovrtx.RendererConfig(enable_geometry_streaming=True))
stage = ovstage.Stage("ovrtx.example.gaussian-splats")
renderer.attach_ovstage(stage)
scene = Path(os.environ["SCENE"]).resolve()
names = ["LdrColor", "DistanceToImagePlaneSD", "Camera3dPositionSD"]
ordered = ", ".join("</Render/Camera/" + n + ">" for n in names)
layer = f"""#usda 1.0
(subLayers = [@{scene}@])
over "Render" {{
    over "Camera" {{
        token omni:rtx:rendermode = "RealTimePathTracing"
        rel orderedVars = [{ordered}]
        def RenderVar "DistanceToImagePlaneSD" {{
            string sourceName = "DistanceToImagePlaneSD"
        }}
        def RenderVar "Camera3dPositionSD" {{
            string sourceName = "Camera3dPositionSD"
        }}
    }}
}}
"""
ovstage.population.open_usd_from_string(stage, layer, ordinal=1)
stage.advance_write_floor(1, ovstage.Scope.ALL).wait()
records = []
try:
    for i in range(-1, int(os.environ.get("FRAMES", "8"))):
        t = clock()
        p = renderer.step(render_products={"/Render/Camera"}, delta_time=1 / 60, ordinal=1)

        result = {}
        for n in names:
            v = p["/Render/Camera"].frames[0].render_vars["/Render/Camera/" + n]
            m = v.map(device=ovrtx.Device.CPU)
            x = np.from_dlpack(m).copy()
            m.unmap()
            del m, v
            result[n] = x

        xyz = result["Camera3dPositionSD"]
        z = result["DistanceToImagePlaneSD"].squeeze()
        rgb = result["LdrColor"][:, :, :3].copy()
        pos = xyz[:, :, :3] * 0.01
        pos[xyz[:, :, 3] == 0] = np.nan
        del p
        elapsed = clock() - t
        ready = time.time()
        t = clock()
        if i < 0:
            continue
        if i == 0:
            np.savez(out / f"f{i + 1}.npz", rgb=rgb, z=z, xyz=pos)
        records.append(dict(frame=i + 1, compute=elapsed, ready=ready, write=clock() - t))
    (out / "times.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records))
finally:
    renderer.detach_ovstage()
    renderer.destroy()
    stage.destroy()
