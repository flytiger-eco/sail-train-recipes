"""Render the first USD render product, without editing the stage."""

import bpy, sys, os, _cycles, time
from pxr import Usd, UsdGeom
from pathlib import Path

device, mode, samples, path = sys.argv[sys.argv.index("--") + 1 :]
path = str(Path(path).resolve())
stage = Usd.Stage.Open(path)
products = [
    p
    for p in stage.Traverse()
    if p.GetTypeName() == "RenderProduct" and p.GetRelationship("camera").GetTargets()
]
product = products[int(os.environ.get("PRODUCT_INDEX", "0"))]
cam = stage.GetPrimAtPath(product.GetRelationship("camera").GetTargets()[0])
w, h = product.GetAttribute("resolution").Get()
bpy.ops.wm.read_factory_settings(use_empty=True)
s = bpy.context.scene
bpy.ops.wm.usd_import(filepath=path, create_world_material=True, import_render=True)
s.camera = next(o for o in s.objects if o.type == "CAMERA" and o.name == cam.GetName())
print("PRODUCT", cam.GetPath(), w, h, "WORLD", s.world, flush=True)
for o in s.objects:
    if o.type == "POINTCLOUD":
        print("CLOUD", o.name, o.data.type, len(o.data.points), flush=True)
    if o.type == "MESH":
        print("MESH", o.name, len(o.data.polygons), [m.name for m in o.material_slots], flush=True)
if mode == "bridge":
    for p in stage.Traverse():

        def val(key):
            return p.GetAttribute(key).Get()

        if p.GetTypeName() == "DomeLight" and not s.world:
            tex = val("inputs:texture:file")
            if not tex or not tex.resolvedPath:
                raise ValueError("Unresolved dome")
            s.world = bpy.data.worlds.new(p.GetName())
            s.world.use_nodes = True
            t = s.world.node_tree
            env = t.nodes.new("ShaderNodeTexEnvironment")
            env.image = bpy.data.images.load(tex.resolvedPath)
            import math
            from mathutils import Matrix

            rot = (
                Matrix(UsdGeom.XformCache().GetLocalToWorldTransform(p))
                .transposed()
                .to_quaternion()
                .to_matrix()
            )
            up = (
                Matrix.Rotation(math.pi / 2, 3, "X")
                if UsdGeom.GetStageUpAxis(stage) == "Y"
                else Matrix.Identity(3)
            )
            mapping = t.nodes.new("ShaderNodeMapping")
            # USD DomeLight center +Z, north +Y. Cycles center +X, north +Z.
            usd_to_env = Matrix(((0, 0, 1), (1, 0, 0), (0, 1, 0)))
            version = val("omni:rtx:usdluxVersion")
            if version is None:
                version = 2411
            if version < 2505:
                # Legacy RTX convention: +Z pole, -X at center of latlong.
                usd_to_env = Matrix.Diagonal((-1.0, -1.0, 1.0))
            print("LIGHT_VERSION", version, flush=True)
            mapping.inputs["Rotation"].default_value = (
                usd_to_env @ rot.inverted() @ up.inverted()
            ).to_euler()
            t.links.new(
                t.nodes.new("ShaderNodeTexCoord").outputs["Generated"], mapping.inputs["Vector"]
            )
            t.links.new(mapping.outputs[0], env.inputs["Vector"])
            bg = t.nodes.get("Background")
            # Gaussian radiance is already image-referred. Expose only the physical light.
            exposure = UsdGeom.Camera(cam).ComputeLinearExposureScale(Usd.TimeCode.Default())
            bg.inputs["Strength"].default_value = (
                val("inputs:intensity") * 2 ** val("inputs:exposure") * exposure
            )
            t.links.new(env.outputs[0], bg.inputs[0])
            print("DOME", tex, bg.inputs["Strength"].default_value)
        if p.GetTypeName() != "Shader":
            continue
        mdl = val("info:mdl:sourceAsset:subIdentifier")
        if mdl not in ("OmniPBR", "OmniGlass"):
            if mdl:
                print("UNSUPPORTED_MDL", p.GetPath(), mdl, flush=True)
            continue
        name = p.GetParent().GetName()
        m = bpy.data.materials.get(name)
        if not m:
            print("UNBOUND", p.GetPath(), flush=True)
            continue
        m.use_nodes = True
        t = m.node_tree
        bs = t.nodes.get("Principled BSDF")
        if not bs:
            bs = t.nodes.new("ShaderNodeBsdfPrincipled")
            out = t.nodes.get("Material Output") or t.nodes.new("ShaderNodeOutputMaterial")
            t.links.new(bs.outputs[0], out.inputs["Surface"])
        if mdl == "OmniGlass":
            if val("inputs:thin_walled"):
                raise NotImplementedError("OmniGlass thin-walled mode")
            bs.inputs["Transmission Weight"].default_value = 1
            for key, slot, default in [
                ("glass_color", "Base Color", (1, 1, 1)),
                ("glass_ior", "IOR", 1.491),
                ("frosting_roughness", "Roughness", 0.0),
            ]:
                x = val("inputs:" + key)
                if x is None:
                    x = default
                bs.inputs[slot].default_value = (*x, 1) if slot == "Base Color" else x
            print("GLASS", name, bs.inputs["IOR"].default_value, flush=True)
            continue
        bs.inputs["Base Color"].default_value = (0.2, 0.2, 0.2, 1)
        for key, slot in [
            ("diffuse_color_constant", "Base Color"),
            ("metallic_constant", "Metallic"),
            ("reflection_roughness_constant", "Roughness"),
            ("specular_level", "Specular IOR Level"),
        ]:
            x = val("inputs:" + key)
            if x is not None:
                bs.inputs[slot].default_value = (*x, 1) if slot == "Base Color" else x
        tex = val("inputs:diffuse_texture")
        if tex:
            node = t.nodes.new("ShaderNodeTexImage")
            node.image = bpy.data.images.load(tex.resolvedPath)
            t.links.new(node.outputs[0], bs.inputs["Base Color"])
        print(
            "PBR",
            name,
            bs.inputs["Metallic"].default_value,
            bs.inputs["Roughness"].default_value,
            tex,
            flush=True,
        )
s.render.engine = "CYCLES"
s.render.resolution_x, s.render.resolution_y = w, h
s.render.resolution_percentage = 100
s.cycles.samples = int(samples)
s.cycles.use_denoising = os.getenv("DENOISE") == "1"
if s.cycles.use_denoising:
    s.cycles.denoiser = "OPENIMAGEDENOISE"
    s.cycles.denoising_use_gpu = False
    print("DENOISE CPU OIDN", flush=True)
s.cycles.use_adaptive_sampling = False
s.cycles.device = "CPU"
if device == "CUDA":
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "CUDA"
    prefs.refresh_devices()
    for d in prefs.devices:
        d.use = d.type == "CUDA"
        print("DEVICE", d.name, d.type, d.use, flush=True)
    assert any(d.type == "CUDA" and d.use for d in prefs.devices)
    s.cycles.device = "GPU"
    assert _cycles.set_device_override("CUDA")
clouds = [o for o in s.objects if o.type == "POINTCLOUD" and o.data.type == "GAUSSIAN_SPLAT"]
if len(clouds) != 1:
    raise ValueError("Hybrid requires exactly one Gaussian field")
clouds[0].visible_camera = False
if os.getenv("PIXEL_BOX") == "1":
    s.cycles.pixel_filter_type = "BOX"
print("FILTER", s.cycles.pixel_filter_type, flush=True)
print("PRIMARY: Warp ordered SH, secondary: Cycles", flush=True)
s.render.filepath = "/out/secondary.png"
start = time.perf_counter()
bpy.ops.render.render(write_still=True)
print("DONE", device, mode, samples, time.perf_counter() - start, flush=True)
