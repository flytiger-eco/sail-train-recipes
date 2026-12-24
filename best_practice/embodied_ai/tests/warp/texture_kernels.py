"""Real Warp sampling kernels. The caller sets the device and cache before import."""

import numpy as np
import warp as wp


@wp.kernel
def scalar(texture: wp.Texture2D, uv: wp.array[wp.vec2f], out: wp.array[float]):
    i = wp.tid()
    out[i] = wp.texture_sample(texture, uv[i], dtype=float)


@wp.kernel
def pair(texture: wp.Texture2D, uv: wp.array[wp.vec2f], out: wp.array[wp.vec2f]):
    i = wp.tid()
    out[i] = wp.texture_sample(texture, uv[i], dtype=wp.vec2f)


@wp.kernel
def rgba(texture: wp.Texture2D, uv: wp.array[wp.vec2f], out: wp.array[wp.vec4f]):
    i = wp.tid()
    out[i] = wp.texture_sample(texture, uv[i], dtype=wp.vec4f)


def sample(size, wrap_axis, channels, coords):
    device = wp.get_device()
    kernel, dtype = {1: (scalar, float), 2: (pair, wp.vec2f), 4: (rgba, wp.vec4f)}[channels]
    shape = (size, size) if channels == 1 else (size, size, channels)
    data = np.arange(1, size * size * channels + 1, dtype=np.float32).reshape(shape)
    mode = wp.TextureAddressMode
    texture = wp.Texture2D(
        data, normalized_coords=True, filter_mode=wp.TextureFilterMode.CLOSEST,
        address_mode_u=mode.WRAP if wrap_axis == 0 else mode.CLAMP,
        address_mode_v=mode.WRAP if wrap_axis == 1 else mode.CLAMP,
        device=device,
    )
    uv = wp.array(np.asarray(coords, dtype=np.float32), dtype=wp.vec2f, device=device)
    out = wp.zeros(len(coords), dtype=dtype, device=device)
    wp.launch(kernel, dim=len(coords), inputs=[texture, uv, out], device=device)
    return out.numpy().reshape(len(coords), channels).tolist()
