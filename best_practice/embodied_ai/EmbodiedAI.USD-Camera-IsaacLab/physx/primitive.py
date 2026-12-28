"""Use OpenUSD display geometry and smooth normals in the software sensor."""

import numpy as np


def display_mesh(newton, radius, height, cone):
    """Match the measured radial resolution of the pinned renderer."""
    from pxr import GeomUtil

    generator = GeomUtil.ConeMeshGenerator if cone else GeomUtil.CylinderMeshGenerator
    sides = 10
    topology = generator.GenerateTopology(sides, True)
    points = np.asarray(
        generator.GeneratePoints(sides, radius, height), dtype=np.float32
    )
    normals = np.asarray(
        generator.GenerateNormals(sides, radius, height), dtype=np.float32
    )
    if normals.shape != points.shape:
        raise ValueError("Expected one USD display normal per vertex")
    if cone:
        # A single apex has no unique side normal. Interpolate the two rim
        # normals and leave normalization to the ray hit, as on the reference.
        normals = normals.copy()
        normals[points[:, 2] == points[:, 2].max()] = 0.0
    indices = np.asarray(topology.GetFaceVertexIndices(), dtype=np.int32)
    triangles = []
    start = 0
    for count in topology.GetFaceVertexCounts():
        face = indices[start : start + count]
        start += count
        for i in range(1, count - 1):
            a, b, c = face[0], face[i], face[i + 1]
            # The two tip vertices of each cone quad have the same position.
            if not np.array_equal(points[b], points[c]):
                triangles.extend((a, b, c))
    return newton.Mesh(
        points,
        np.asarray(triangles, dtype=np.int32),
        normals=normals,
        compute_inertia=False,
    )
