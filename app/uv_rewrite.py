"""Re-densify projected decals baked into a small native UV0 atlas.

The workbench evaluates artwork per projected pixel, while the export bakes it
into the mesh's own UV0 atlas. A model whose UV islands are much smaller than
the projected image (re-unwrapped or imported geometry) therefore receives
only a fraction of the texels the artwork needs: the game samples a blurry,
aliased copy while the editor preview stays crisp.

This module selects the faces that lose texels, replaces their UV0 with the
projection's own coordinates (one image pixel per atlas texel) and hands the
export a vertex/index rewrite description. Nothing else about the mesh changes:
positions, normals, skin weights, bone indices, other UV channels and every
unselected triangle keep their original bytes.
"""
from compute_runtime import np


def projection_uv(layer, points, normals):
    """Projected image coordinates, clamped into the atlas.

    The workbench samples the image with edge clamping, so the baked atlas has
    to do the same: vertices beyond the image edge stay on the border texel.
    """
    import weapon_baker as baker
    uv, _ = baker.projection_coordinates(points, normals, layer)
    return np.clip(uv.reshape(-1, 3, 2), 0.0, 1.0).astype(np.float32)


def uv_area(uvs):
    edges = uvs[:, 1:].astype(np.float64) - uvs[:, :1]
    return np.abs(edges[:, 0, 0] * edges[:, 1, 1] - edges[:, 0, 1] * edges[:, 1, 0]) * .5


def needs_rewrite(layer, image_size, uvs, mapped, size):
    """True for faces whose atlas texel budget shrinks the projected image.

    `mapped` is the per-face projected image UV (N, 3, 2). A face is rewritten
    when its UV0 triangle covers fewer atlas texels than the projected image
    area it displays. Image area is measured in image pixels; atlas area in
    atlas texels.
    """
    height, width = image_size[:2]
    projected = uv_area(mapped) * (width * height)
    available = uv_area(uvs) * (size * size)
    return available + 1e-9 < projected
