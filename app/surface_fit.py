"""Local exterior profiles shared by the GPU preview and every exported mesh."""
import base64
from functools import lru_cache
import math
from compute_runtime import np

STATIONS = 49
COS30 = math.sqrt(3) / 2
TURN = 2 - math.sqrt(3)


def optic_window(component, components):
    """Sight axis and aperture radii, in the unmounted model's YZ plane."""
    for other in components:
        if other["role"] == "lens":
            low, high = np.asarray(other["bounds"])[:, 1:]
            if np.all(high > low):
                return [*((low + high) / 2).tolist(), *((high - low) / 2).tolist()]
    # A mechanical sight has no lens mesh. Its aiming line is the model
    # X axis and its upper rim limits the size of the opening.
    low, high = component["bounds"]
    radius = max(.001, min(high[2], (high[1] - low[1]) / 2))
    return [0., 0., radius, radius]


def closed_windows(window, positions):
    """Locate opaque objective discs that share the housing material.

    A lens may only be tagged at one end. Look for transverse faces in
    the centre of the clear aperture and carry their axial positions to
    lower detail levels, even when a bake batch contains only the rim.
    """
    verts = np.asarray(positions, dtype=float)
    centres = verts.mean(1)
    radius = np.linalg.norm((centres[:, 1:] - window[:2]) / window[2:4], axis=1)
    normal = np.cross(verts[:, 1] - verts[:, 0], verts[:, 2] - verts[:, 0])
    hit = (radius < .55) & (np.abs(normal[:, 0]) > .86 * np.linalg.norm(normal, axis=1))
    xs = np.sort(centres[hit, 0])
    if not len(xs):
        return ()
    cuts = np.flatnonzero(np.diff(xs) > .5 * max(window[2:4])) + 1
    return tuple(float(np.median(group)) for group in np.split(xs, cuts))


def optic_objectives(window, positions):
    """Find end glass sharing a housing draw, including simplified LODs.

    Call only for a sight with actual optics. Native lens/reticle draws
    are already protected separately. An empty aperture or a mechanical
    sight does not need a cylinder of excluded base-image faces.
    """
    verts = np.asarray(positions, dtype=float)
    protected = np.zeros(len(verts), dtype=bool)
    if not len(verts):
        return protected
    # Intersect the optical axis with the projected triangle, not its
    # centroid. Coarse meshes can span the opening with just two triangles.
    yz = (verts[:, :, 1:] - window[:2]) / window[2:4]
    edge = np.roll(yz, -1, axis=1)
    cross = yz[:, :, 0] * edge[:, :, 1] - yz[:, :, 1] * edge[:, :, 0]
    axis = (cross.min(1) >= -1.e-6) | (cross.max(1) <= 1.e-6)
    axis &= np.abs(cross.sum(1)) > 1.e-8
    if not axis.any():
        return protected
    normal = np.cross(verts[:, 1] - verts[:, 0], verts[:, 2] - verts[:, 0])
    axial = np.abs(normal[:, 0]) / np.maximum(np.linalg.norm(normal, axis=1), 1.e-20)
    seeds = axis & (axial > .86)
    if not seeds.any():
        return protected
    # Follow the connected cap, including the sloping shoulder of domed
    # glass. Limit the traversal to the cap's depth and facing direction
    # so a touching tube, bevel or mounting foot cannot flood the mask.
    reach = max(window[2:4])
    for front in (True, False):
        facing = (normal[:, 0] > 0) == front
        starts = np.flatnonzero(seeds & facing)
        if not len(starts):
            continue
        slab = np.zeros(len(verts), dtype=bool)
        for x in np.unique(verts[starts, :, 0].mean(1)):
            slab |= np.max(np.abs(verts[:, :, 0] - x), axis=1) <= reach
        selected = np.flatnonzero(slab & facing & (axial > .06))
        # Use coincident 3D positions across UV seams. Never connect
        # neighbouring parts merely because they share a texture island.
        vertices, inverse = np.unique(verts[selected].reshape(-1, 3), axis=0, return_inverse=True)
        ids = inverse.reshape(-1, 3)
        found = seeds[selected]
        touched = np.zeros(len(vertices), dtype=bool)
        while found.any():
            touched[ids[found]] = True
            protected[selected[found]] = True
            found = ~protected[selected] & touched[ids].any(1)
    return protected


def optic_interior(window, positions):
    """Exclude the inward wall, bevels and recessed stops of a sight.

    Test original triangles in part-local space, before any assembly,
    projection or face subdivision. The opposite wall of a hollow tube
    faces the projector even when the decal was placed on the outside.
    """
    verts = np.asarray(positions, dtype=float)
    normal = np.cross(verts[:, 1] - verts[:, 0], verts[:, 2] - verts[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1.e-20)
    radial = verts[:, :, 1:].mean(1) - window[:2]
    # Both triangles of a thin annular strip touch its inner edge. Testing
    # just their centres can alternate between protected and exposed faces.
    edge = np.linalg.norm((verts[:, :, 1:] - window[:2]) / window[2:4], axis=2).min(1)
    radius = np.minimum(edge, np.linalg.norm(radial / window[2:4], axis=1))
    facing = (radial * normal[:, 1:]).sum(1) / np.maximum(np.linalg.norm(radial, axis=1), 1.e-12)
    # Flared entrances can be wider than the glass. Keep the outward
    # skin independent of the wall thickness, even on a thin red dot.
    wall = (radius <= 1.45) & (facing < -.06)
    stop = (radius <= 1.08) & (np.abs(normal[:, 0]) > .96) & (facing <= .22)
    for x in window[4:]:
        # A domed end has outward normals along its shoulders.
        at_end = np.abs(verts[:, :, 0].mean(1) - x) < .65 * max(window[2:4])
        stop |= at_end & (radius <= 1.09) & (np.abs(normal[:, 0]) > .18)
    return wall | stop


def validate(projection):
    fit = projection.get("fit")
    def vector(values, count):
        return (isinstance(values, list) and len(values) == count and
                all(type(x) in (int, float) and math.isfinite(x) and abs(x) <= 100 for x in values))
    if (not isinstance(fit, dict) or not vector(fit.get("profiles"), STATIONS * 16)
            or not vector(fit.get("range"), 4) or not vector([fit.get("relief"), fit.get("reach")], 2)
            or ("frontLimit" in fit and (not vector([fit["frontLimit"]], 1) or fit["frontLimit"] <= 0))
            or ("eye" in fit and ("frontLimit" not in fit or not vector(fit["eye"], 3) or fit["eye"][2] <= 0))
            or not 0 < fit["relief"] <= fit["reach"]
            or any(fit["range"][i+2] - fit["range"][i] < 1e-9 for i in (0, 1))
            or not all(vector(projection.get(k), 3) for k in ("origin", "normal", "u", "v"))):
        raise ValueError("贴花表面轮廓不完整，请重新定位贴花")
    if "depth" in fit:
        depth = fit["depth"]
        if (not isinstance(depth, dict) or "frontLimit" not in fit or
                not all(type(depth.get(k)) is int and 1 <= depth[k] <= 161 for k in ("width", "height")) or
                not isinstance(depth.get("cells"), str) or len(depth["cells"]) > 35000):
            raise ValueError("贴花遮挡数据无效，请重新定位贴花")
        try:
            _depth_grid(depth["width"], depth["height"], depth["cells"])
        except ValueError as exc:
            raise ValueError("贴花遮挡数据无效，请重新定位贴花") from exc
    frame = np.array([projection[k] for k in ("u", "v", "normal")], dtype=float)
    if (np.any(np.abs((frame * frame).sum(1) - 1) > .005) or
            abs(float(np.linalg.det(frame))) < .001):
        raise ValueError("贴花表面方向无效")


def rescale(fit, sx, sy, sz):
    """Scale profile supports when an ammunition sample is rebound."""
    profiles = np.asarray(fit["profiles"], dtype=float).reshape(4, STATIONS, 4)
    for row, scale in zip(profiles, (sx, sx, sy, sy)):
        for j, a, b in ((1, .5, COS30), (2, COS30, .5)):
            gap = a * row[:, 3] + b * row[:, 0] - row[:, j]
            row[:, j] = a * row[:, 3] * scale + b * row[:, 0] * sz - gap * min(scale, sz)
        row[:, 0] *= sz
        row[:, 3] *= scale
    fit["profiles"] = profiles.ravel().tolist()
    fit["range"] = (np.array(fit["range"]) * [sx, sy, sx, sy]).tolist()
    fit["relief"] *= sz
    fit["reach"] *= sz
    if "frontLimit" in fit:
        fit["frontLimit"] *= sz
    if "eye" in fit:
        fit["eye"] = (np.array(fit["eye"]) * [sx, sy, sz]).tolist()


def depth_limits(fit):
    return -fit["reach"], fit.get("frontLimit", 1.6 * fit["relief"])


@lru_cache(maxsize=64)
def _depth_grid(width, height, cells):
    return np.frombuffer(base64.b64decode(cells, validate=True), dtype=np.uint8).reshape(height, width)


def continuous_coordinates(fit, profiles, x, y, z, nz):
    """A face normal may reject a back face, but never steers a fold."""
    planar = np.ones_like(z, dtype=float) if "eye" in fit else None

    def bend(h, s):
        a, b, c, d = h.T
        loss = np.maximum(0., a + d - TURN * (a + 2 * (b + c) + d))
        t = np.clip(1. + (s - d) / (fit["relief"] + 1.5 * loss), 0., 1.)
        depth = np.maximum(0., a - z)
        weight = t*t*(3. - 2.*t)
        if planar is not None:
            np.minimum(planar, 1. - weight, out=planar)
        return weight * depth*depth / (depth + 1.5 * loss + 1.e-8)

    def unfold(row, s, at, axis):
        lo, hi = fit["range"][axis::2]
        t = np.clip((at - lo) / (hi - lo), 0., 1.) * (STATIONS - 1)
        cell = np.minimum(t.astype(np.intp), STATIONS - 2)
        frac = (t - cell)[:, None]
        def section(index):
            left = profiles[index, cell]
            return left + (profiles[index, cell + 1] - left) * frac
        return s + bend(section(row), s) - bend(section(row+1), -s)

    u = unfold(0, x, y, 1)
    v = unfold(2, y, x, 0)
    back, front = depth_limits(fit)
    valid = (nz >= -.2) & (z >= back) & (z <= front)
    if "depth" in fit:
        depth = fit["depth"]
        grid = _depth_grid(depth["width"], depth["height"], depth["cells"])
        l, b, r, t = fit["range"]
        col = np.clip((x-l) * grid.shape[1] / (r-l), 0, grid.shape[1]-1).astype(np.intp)
        row = np.clip((y-b) * grid.shape[0] / (t-b), 0, grid.shape[0]-1).astype(np.intp)
        floor = back + (front - back) * (grid[row, col] / 255.)
        travel = np.maximum(np.abs(u-x), np.abs(v-y))
        valid &= (z >= 0) | (z + travel >= floor)
    if planar is not None:
        ex, ey, ez = fit["eye"]
        k = planar * np.clip(z / np.maximum(ez - z, .001), -.25, .25)
        u += (x - ex) * k
        v += (y - ey) * k
    return u, v, valid


def triangle_candidates(points, normals, layer):
    """Conservative interval test. A curved image edge can enter a triangle
    between probes, so bound the entire bend before exact per-texel tests.
    """
    p = layer["projection"]
    fit, move = p["fit"], layer.get("placement", {})
    profiles = p.get("_sections")
    if profiles is None:
        profiles = np.asarray(fit["profiles"]).reshape(4, STATIONS, 4)
    normal = np.asarray(p["normal"])
    local = points - p["origin"]
    depth = local @ normal
    back, front = depth_limits(fit)
    near = np.maximum(back, depth.min(1))
    keep = (near <= front) & (depth.max(1) >= back) & (normals @ normal >= -.2)
    bounds = []
    for axis in ("u", "v"):
        s = local @ np.asarray(p[axis])
        bounds.append((s.min(1), s.max(1)))

    def interval(axis):
        low, high = bounds[axis]
        a, b = fit["range"][1-axis::2]
        start, end = (np.clip((x-a)/(b-a), 0., 1.) * (STATIONS-1) for x in bounds[1-axis])
        left, right = start.astype(np.intp), np.ceil(end).astype(np.intp)

        def extension(row, outer):
            h = profiles[row]
            # A bend can only start in the outer band, and its displacement
            # is no greater than the distance to the front support.
            loss = h[:, 0] + h[:, 3] - TURN * (h[:, :-1] + h[:, 1:]).sum(1)
            edge = h[:, 3] - fit["relief"] - 1.5 * np.maximum(0., loss)
            # Range extrema for the stations spanned by each triangle.
            indices = np.arange(STATIONS)
            covered = indices[None, :] >= indices[:, None]
            earliest = np.minimum.accumulate(np.where(covered, edge, np.inf), axis=1)
            support = np.maximum.accumulate(np.where(covered, h[:, 0], -np.inf), axis=1)
            return np.where(outer >= earliest[left, right], np.maximum(0., support[left, right] - near), 0.)

        pad = 0.
        if "eye" in fit:
            # Perspective correction is bounded, including through folds.
            eye = fit["eye"][axis]
            far = np.minimum(depth.max(1), front)
            shift = np.maximum(np.abs(near), np.abs(far))
            factor = np.minimum(.25, shift / np.maximum(fit["eye"][2] - far, .001))
            pad = np.maximum(np.abs(low-eye), np.abs(high-eye)) * factor
        return low - extension(2*axis + 1, -low) - pad, high + extension(2*axis, high) + pad

    x0, x1 = interval(0)
    y0, y1 = interval(1)
    x = (x0 + x1) * .5 - move.get("x", 0)
    y = (y0 + y1) * .5 - move.get("y", 0)
    rx, ry = (x1 - x0) * .5, (y1 - y0) * .5
    angle = math.radians(move.get("angle", 0))
    c, s = math.cos(angle), math.sin(angle)
    scale = .5 * move.get("scale", 1)
    hw, hh = scale * p["width"], scale * p["height"]
    return (keep & (np.abs(c*x + s*y) <= hw + abs(c)*rx + abs(s)*ry) &
            (np.abs(c*y - s*x) <= hh + abs(c)*ry + abs(s)*rx) &
            (np.abs(x) <= rx + abs(c)*hw + abs(s)*hh) &
            (np.abs(y) <= ry + abs(c)*hh + abs(s)*hw))


def coordinates(projection, x, y, z, normals):
    # Keep this in step with surface-fit.js and the live fragment shader.
    fit = projection["fit"]
    profiles = projection.get("_sections")
    if profiles is None:
        profiles = np.asarray(fit["profiles"], dtype=float).reshape(4, STATIONS, 4)
    nz = normals @ np.asarray(projection["normal"])
    if "frontLimit" in fit:
        return continuous_coordinates(fit, profiles, x, y, z, nz)
    nx, ny = (normals @ np.asarray(projection[k]) for k in ("u", "v"))
    across = np.abs(nx) > np.abs(ny)
    side = np.where(across, nx, ny)
    sign = np.where(side < 0, -1., 1.)
    s = sign * np.where(across, x, y)
    row = np.where(across, 0, 2) + (side < 0)
    lx, ly, hx, hy = fit["range"]
    t = np.where(across, (y-ly)/(hy-ly), (x-lx)/(hx-lx))
    t = np.clip(t, 0, 1) * (STATIONS - 1)
    cell = np.minimum(t.astype(np.intp), STATIONS - 2)
    left = profiles[row, cell]
    h = left + (profiles[row, cell+1] - left) * (t-cell)[:, None]
    a, b, c, d = h.T
    distance = np.column_stack((z-a, .5*s + COS30*z-b, COS30*s + .5*z-c, s-d))
    side = np.abs(side)
    align = np.column_stack((nz, .5*side + COS30*nz, COS30*side + .5*nz, side))
    best = np.argmax(distance + fit["relief"] * align, axis=1)
    best[nz >= .9] = 0
    select = np.arange(len(z)), best
    valid = ((nz >= -.2) & (align[select] >= .44) & (z >= -fit["reach"]) &
             (z <= 1.6 * fit["relief"]) & (np.abs(distance[select]) <= 1.65 * fit["relief"]))
    arc = np.column_stack((s, COS30*s - .5*z, .5*s - COS30*z, -z))
    arc[:, 1:] += TURN * np.cumsum(h[:, :-1] + h[:, 1:], axis=1)
    mapped = sign * arc[select]
    return np.where(across, mapped, x), np.where(across, y, mapped), valid


def intersects(corners, layer):
    p = layer["projection"]
    fit, placement = p["fit"], layer.get("placement", {})
    normal, u, v = (np.asarray(p[key]) for key in ("normal", "u", "v"))
    local = corners - p["origin"]
    z = local @ normal
    back, front = depth_limits(fit)
    if z.max() < back or z.min() > front:
        return False
    angle = math.radians(placement.get("angle", 0))
    c, s = abs(math.cos(angle)), abs(math.sin(angle))
    scale = placement.get("scale", 1) * .5
    for pos, values, extent in (("x", local @ u, c*p["width"] + s*p["height"]),
                                ("y", local @ v, s*p["width"] + c*p["height"])):
        mid = placement.get(pos, 0)
        # Along a folded face arc length exceeds straight-line distance.
        padding = front - back if "frontLimit" in fit else 3 * fit["relief"]
        if "eye" in fit:
            padding += .25 * np.max(np.abs(values - fit["eye"][int(pos == "y")]))
        if values.min() > max(0, mid + scale*extent) + padding or values.max() < min(0, mid - scale*extent) - padding:
            return False
    return True
