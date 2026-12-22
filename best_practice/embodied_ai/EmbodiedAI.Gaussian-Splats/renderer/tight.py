import warp as wp
from newton import Gaussian


@wp.kernel
def bounds(data: Gaussian.Data, lo: wp.array(dtype=wp.vec3), hi: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    tf = data.transforms[i]
    center = wp.transform_get_translation(tf)
    ratio = data.min_response / wp.max(1.0e-6, data.opacities[i])
    scale = data.scales[i] * wp.sqrt(-2.0 * wp.log(wp.clamp(ratio, 1.0e-6, 0.97)))
    a = wp.transform_vector(tf, wp.vec3(scale[0], 0.0, 0.0))
    b = wp.transform_vector(tf, wp.vec3(0.0, scale[1], 0.0))
    c = wp.transform_vector(tf, wp.vec3(0.0, 0.0, scale[2]))
    ext = wp.vec3(0.0)
    for k in range(3):
        ext[k] = wp.length(wp.vec3(a[k], b[k], c[k])) + 0.00001
    lo[i] = center - ext
    hi[i] = center + ext
