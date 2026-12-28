"""Filmic display transform for Newton linear HDR sensor output."""

import warp as wp
from newton._src.utils.color import linear_to_srgb_wp
from newton._src.sensors.warp_raytrace.tiling import pack_rgba_to_uint32


@wp.func
def curve(x: float):
    return wp.clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0)


@wp.kernel
def color_and_masks(
    hdr: wp.array(dtype=wp.vec3),
    indices: wp.array(dtype=wp.uint32),
    table: wp.array(dtype=wp.uint32),
    normals: wp.array(dtype=wp.vec3),
    floor: int,
    rgb: wp.array(dtype=wp.uint32),
    masks: wp.array(dtype=wp.uint32),
    count: int,
    gain: float,
):
    i = wp.tid()
    linear = hdr[i] * gain
    # Adjust the balance of ambient and direct illumination on metallic primitives.
    # Keep the textured ground and all geometry outputs unchanged.
    surface = int(indices[i])
    if surface >= 0 and surface < count and surface != floor:
        z = wp.clamp(normals[i][2], -1.0, 1.0)
        direct = wp.max(0.0, z)
        ambient = 0.125 + 0.075 * z
        blue = 0.1425 + 0.0825 * z
        level = 0.25 + 0.5 * direct
        rg = level / (ambient + direct)
        b = level / (blue + direct)
        linear = wp.cw_mul(linear, wp.vec3(rg, rg, b))
    color = wp.vec3(curve(linear[0]), curve(linear[1]), curve(linear[2]))
    rgb[i] = pack_rgba_to_uint32(linear_to_srgb_wp(color), 1.0)
    row = int(indices[i])
    if row < 0 or row >= count:
        row = count
    for j in range(4):
        masks[4*i+j] = table[4*row+j]
