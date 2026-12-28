"""Validate the fixed scene and import both Warp paths without allocating a card."""

import os
from importlib import import_module, metadata
from pathlib import Path
from pxr import Usd, UsdGeom
from newton import Gaussian
import numpy as np

for package in ("warp-lang", "newton", "numpy", "usd-core", "OpenEXR", "Pillow"):
    print(package, metadata.version(package))
for module in (
    "shadow",
    "primary_ordered",
    "parallel_kernel",
    "tiles",
    "raycost",
    "grouped",
    "sun",
    "fastpath",
    "lean",
    "cached",
    "reciprocal",
    "ipc",
    "tight",
    "counts",
):
    import_module(module)
stage = Usd.Stage.Open(os.environ["SCENE"])
fields = [p for p in stage.Traverse() if p.GetTypeName() == "ParticleField3DGaussianSplat"]
if len(fields) != 1:
    raise ValueError("Expected one Gaussian field")
products = [
    p
    for p in stage.Traverse()
    if p.GetTypeName() == "RenderProduct" and p.GetRelationship("camera").GetTargets()
]
if not products or tuple(products[0].GetAttribute("resolution").Get()) != (768, 512):
    raise ValueError("The benchmark needs the first 768 by 512 render product")
for path in ("/World/sphere/Sphere", "/World/sphere/Sphere_01", "/World/Ground/ground"):
    if not stage.GetPrimAtPath(path).IsA(UsdGeom.Mesh):
        raise ValueError(path)
for path, key in [
    ("/World/Dome", "inputs:texture:file"),
    ("/World/Ground/Looks/ground_srf/Shader", "inputs:diffuse_texture"),
]:
    if not stage.GetPrimAtPath(path).GetAttribute(key).Get().resolvedPath:
        raise ValueError(path)
transform = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(fields[0]))
if not np.allclose(
    transform, [[100, 0, 0, 0], [0, -100, 0, 0], [0, 0, -100, 0], [0, 58, 0, 1]], atol=1e-5
):
    raise ValueError("Unexpected Gaussian transform")
asset = Gaussian.create_from_usd(fields[0], min_response=1 / 255)
if asset.sh_coeffs.shape[1] != 48:
    raise ValueError("Expected SH3 coefficients")
Path("/out/validated.txt").write_text(
    f"Validated {len(asset.sh_coeffs)} Gaussian splats and imported the render modules.\n"
)
