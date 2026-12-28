"""Create segmentation metadata from the live USD stage, with one surface per shape."""
import numpy as np


def palette(i):
    if i == 0:
        return (0, 0, 0, 255)
    return ((67 * i + 13) % 256, (131 * i + 29) % 256, (199 * i + 37) % 256, 255)


def build(stage, objects, labels, floor, count):
    from pxr import Usd, UsdGeom
    import torch
    # The tutorial has one rendered ground mesh and one visual primitive per object.
    leaves = [str(p.GetPath()) for p in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies())
              if p.IsA(UsdGeom.Gprim) and p.GetTypeName() in ('Mesh', 'Cube', 'Cylinder', 'Cone')]
    def visual(root):
        hits = [p for p in leaves if p.startswith(root + '/')]
        if len(hits) != 1:
            raise ValueError(f'Expected a single visual primitive below {root}, got {hits}')
        return hits[0]
    roots = [str(item.cfg.prim_path) for item in objects]
    paths = [visual(root) for root in roots]
    floor_path = visual('/World/defaultGroundPlane')
    if len(set(paths + [floor_path])) != count or set(labels) | {floor} != set(range(count)):
        raise ValueError('Shape-to-primitive map is incomplete')
    semantic, instance, mesh, classes = {}, {}, {}, {}
    lut = np.zeros((count + 1, 16), dtype=np.uint8)
    for shape in range(count):
        tag, item = labels.get(shape, (0, 0))
        name = ['UNLABELLED', 'cube', 'cone', 'cylinder'][tag]
        mesh_path = paths[item - 1] if item else floor_path
        inst_path = roots[item - 1] if item else 'UNLABELLED'
        a, b, c = palette(tag), palette(item), palette(shape + 1)
        lut[shape, :14] = [tag, item, *a, *b, *c]
        semantic[str(a)] = {'class': name}
        instance[str(b)] = inst_path
        mesh[str(c)] = mesh_path
        if item:
            classes[str(b)] = {'class': name}
    info = dict(rgb=None, distance_to_image_plane=None, normals=None,
                semantic_segmentation={'idToLabels': semantic},
                instance_segmentation={'idToLabels': instance, 'idToSemantics': classes},
                instance_id_segmentation_fast={'idToLabels': mesh})
    return torch.as_tensor(lut, device='cuda:0'), info


def intrinsics(width, height, focal, aperture):
    f = width * focal / aperture
    return np.repeat(np.array([[[f, 0, width/2], [0, f, height/2], [0, 0, 1]]],dtype='f'),2,axis=0)


def frame(image, depth, normal, mask):
    return dict(rgb=image, distance_to_image_plane=depth[...,None], normals=normal,
                semantic_segmentation=mask[...,2:6].copy(),
                instance_segmentation=mask[...,6:10].copy(),
                instance_id_segmentation_fast=mask[...,10:14].copy())
