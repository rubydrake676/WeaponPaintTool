"""Rasterize workbench layers in stock UVs or bind-pose charts for spatial emission."""
from collections import defaultdict
from functools import lru_cache
import copy
import hashlib
import io
import json
import math

from PIL import Image
from compute_runtime import np
import studio_core as core
import native_writer
import surface_fit
import flipbook_bake
from ammo_mapping import remap_layer
from weapon_assets import bones, native_positions, read_group


def linear(rgb):
    values = np.asarray(rgb, dtype=np.float32)
    return np.where(values <= .04045, values / 12.92, ((values + .055) / 1.055) ** 2.4)


def srgb(rgb):
    values = np.maximum(np.asarray(rgb), 0)
    return np.where(values <= .0031308, values * 12.92, 1.055 * values ** (1 / 2.4) - .055)


def color(value):
    value = value.lstrip("#")
    if len(value) != 6:
        raise ValueError("颜色应为六位十六进制")
    return linear(np.array([int(value[index:index + 2], 16) for index in (0, 2, 4)]) / 255)


def plane_depth_range(projection):
    if "_nativeDepthRange" in projection:
        return projection["_nativeDepthRange"]
    depth = max(.00001, float(projection.get("depth", .2)))
    return (-depth - .00002, .00002) if projection.get("depthMode") == "inward" else (-depth, depth)


def include_wrapped_lod_depth(layers, preview_bounds, vertices):
    """A wrap spanning the entire preview part also spans its native LOD silhouettes."""
    lo, hi = np.asarray(preview_bounds)
    for layer in layers:
        projection = layer.get("projection", {})
        if not (layer.get("imageHash") and projection.get("type", "plane") == "plane" and
                projection.get("wrap", True) and projection.get("depthMode") == "inward"):
            continue
        normal = np.asarray(projection["normal"])
        origin = projection["origin"]
        back, front = plane_depth_range(projection)
        extent = np.abs(normal) @ ((hi-lo) * .5)
        middle = normal @ ((hi+lo) * .5 - origin)
        if middle - extent < back - 1e-7 or middle + extent > front + 1e-7:
            continue
        depths = (vertices - origin) @ normal
        projection["_nativeDepthRange"] = (min(back, float(depths.min()) - 1e-7),
                                            max(front, float(depths.max()) + 1e-7))


def projection_coordinates(points, normals, layer):
    projection = layer.get("projection", {})
    origin = np.asarray(projection.get("origin", [0, 0, 0]))
    u = np.asarray(projection.get("u", [1, 0, 0]))
    v = np.asarray(projection.get("v", [0, 0, 1]))
    normal = np.asarray(projection.get("normal", [0, -1, 0]))
    local = points - origin
    x, y, z = local @ u, local @ v, local @ normal
    placement = layer.get("placement", {})
    cylinder = projection.get("type") == "cylinder"
    surface = projection.get("type") == "surface"
    if surface:
        x, y, facing = surface_fit.coordinates(projection, x, y, z, normals)
    elif cylinder:
        radius = max(float(projection.get("radius", .1)), .00001)
        radial_length = np.hypot(x, z)
        facing = ((normals @ u) * x + (normals @ normal) * z) > float(projection.get("cutoff", .001)) * radial_length
        x = radius * np.arctan2(x, z)
        z = radial_length - radius
    else:
        facing = normals @ normal > float(projection.get("cutoff", .001))
    x = x - float(placement.get("x", 0))
    if cylinder:
        x = (x + math.pi * radius) % (2 * math.pi * radius) - math.pi * radius
    y = y - float(placement.get("y", 0))
    angle = math.radians(float(placement.get("angle", 0)))
    scale = max(.00001, float(placement.get("scale", 1)))
    width = max(.00001, float(projection.get("width", .2))) * scale
    if cylinder:
        width = min(width, 2 * math.pi * radius)
    height = max(.00001, float(projection.get("height", .2))) * scale
    uv = np.stack(((math.cos(angle) * x + math.sin(angle) * y) / width + .5,
                   .5 - (-math.sin(angle) * x + math.cos(angle) * y) / height), axis=1)
    depth = max(.00001, float(projection.get("depth", .2)))
    if surface:
        inside = facing
    elif cylinder:
        inside = np.abs(z) <= depth
    else:
        back, front = plane_depth_range(projection)
        inside = (z >= back) & (z <= front)
    if cylinder:
        inside &= radial_length >= .000001
    if not surface and projection.get("wrap", True):
        facing = np.ones(len(points), dtype=bool)
    valid = facing & inside
    valid &= np.all((uv >= 0) & (uv <= 1), axis=1)
    crop = np.asarray(layer.get("crop", [0, 0, 1, 1]), dtype=float)
    uv = crop[:2] + uv * (crop[2:] - crop[:2])
    return uv, valid


def cylinder_intersects(points, layer):
    """Find potentially painted triangles on either side of the angular seam."""
    projection = layer["projection"]
    placement = layer.get("placement", {})
    local = points - np.asarray(projection["origin"])
    x, y, z = (local @ np.asarray(projection[axis]) for axis in ("u", "v", "normal"))
    radius, depth = projection["radius"], projection["depth"]
    period = 2 * math.pi * radius
    scale = placement.get("scale", 1)
    width = min(period, projection["width"] * scale)
    height = projection["height"] * scale
    angle = math.radians(placement.get("angle", 0))
    cosine, sine = math.cos(angle), math.sin(angle)
    arc = (radius * np.arctan2(x, z) - placement.get("x", 0) + period / 2) % period - period / 2
    arc = arc[:, :1] + (arc - arc[:, :1] + period / 2) % period - period / 2
    y -= placement.get("y", 0)
    hit = np.zeros(len(points), dtype=bool)
    for shift in (-period, 0, period):
        horizontal = cosine * (arc + shift) + sine * y
        vertical = -sine * (arc + shift) + cosine * y
        hit |= ((horizontal.min(1) <= width / 2) & (horizontal.max(1) >= -width / 2) &
                (vertical.min(1) <= height / 2) & (vertical.max(1) >= -height / 2))
    near_x = np.maximum(0, np.maximum(x.min(1), -x.max(1)))
    near_z = np.maximum(0, np.maximum(z.min(1), -z.max(1)))
    # A cap can cross the axis and span angles beyond its vertex extrema.
    half_height = (abs(cosine) * height + abs(sine) * width) / 2
    hit |= (near_x == 0) & (near_z == 0) & (y.min(1) <= half_height) & (y.max(1) >= -half_height)
    return (hit & (np.hypot(near_x, near_z) <= radius + depth) &
            (np.hypot(x, z).max(1) >= radius - depth))


def layer_applies(layer, part):
    if not layer.get("enabled", True):
        return False
    if layer.get("coverageMode") == "faces" and part["instanceId"] not in layer.get("coverage", {}):
        return False
    target = layer.get("target", {})
    if part["instanceId"] in target.get("excludedComponentInstanceIds", []):
        return False
    listed = target.get("componentInstanceIds", [])
    if part["role"] == "ammo":
        return (part["instanceId"] in listed or part["hostEntityId"] in (target.get("ammoHosts") or []) or
                (target.get("ammoHosts") is None and part.get("ammoSyncSourceId") in listed))
    if target.get("scope", "assembly") == "assembly":
        return part["hostEntityId"] in target.get("assemblyWeaponIds", [layer["weaponId"]])
    return part["instanceId"] in listed


@lru_cache(maxsize=128)
def native_part_bounds(root, unit_id, descriptor_stamp):
    descriptor = core.read_model(root, unit_id)
    source = root / "native/unit" / (unit_id[2:] + ".unit.main")
    gpu = source.with_suffix(".gpu")
    unit = native_writer.parse(source.read_bytes(), gpu.read_bytes() if gpu.is_file() else b"")
    skeleton = bones(unit["main"], {})
    result = {}
    for row in descriptor["coverage"]:
        pos, _, _ = read_group(unit, unit["meshes"][row["mesh"]], row["group"], skeleton, skin_names=False)
        roles = np.asarray(row["roles"])
        for role in set(row["roles"]):
            points = pos[roles == role]
            lo, hi = points.min((0, 1)), points.max((0, 1))
            if role in result:
                lo, hi = np.minimum(lo, result[role][0]), np.maximum(hi, result[role][1])
            result[role] = lo, hi
    return result


def panel_correspondence(high, low):
    """Map coarse face centres to the closest compatible preview triangle.

    Used only for older parts with no precomputed links. Test all nearby
    surfaces, including unselected ones, so a rail in front of the panel
    wins its own triangles. Ambiguous gaps stay unpainted.
    """
    def normals(triangles):
        n = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)

    high, low = np.asarray(high, float), np.asarray(low, float)
    result = np.full(len(low), -1, dtype=np.int32)
    if not len(high) or not len(low):
        return result
    hn, ln = normals(high), normals(low)
    centres = low.mean(axis=1)
    tolerance = np.clip(.008 * np.ptp(high, axis=(0, 1)).max(), .00025, .0025)
    lower, upper = high.min(1) - tolerance, high.max(1) + tolerance
    # Bound temporary memory independently of the number of LODs.
    batch = max(1, 500000 // len(high))
    for start in range(0, len(low), batch):
        p = centres[start:start + batch]
        overlap = np.ones((len(p), len(high)), dtype=bool)
        for axis in range(3):
            overlap &= (p[:, None, axis] >= lower[:, axis]) & (p[:, None, axis] <= upper[:, axis])
        i, j = np.nonzero(overlap)
        i += start
        normal = hn[j]
        distance = np.abs(np.sum((centres[i] - high[j, 0]) * normal, axis=1))
        facing = np.sum(normal * ln[i], axis=1)
        good = (distance <= tolerance) & (facing > .8)
        for k in range(3):
            a = high[j, k]
            edge = high[j, (k + 1) % 3] - a
            good &= np.sum(np.cross(edge, centres[i] - a) * normal, axis=1) >= -1e-12
        # Prefer nearby skin over a farther parallel surface, even at a seam.
        order = np.lexsort((-facing[good], distance[good], i[good]))
        ids, first = np.unique(i[good][order], return_index=True)
        result[ids] = j[good][order[first]]
    return result


@lru_cache(maxsize=32)
def panel_links(root, unit_id, role, stamp):
    path = root / "models" / (unit_id[2:] + ".npz")
    with np.load(path, allow_pickle=False) as arrays:
        rep = arrays[role + "_representative"]
        refs = arrays[role + "_refs"][rep]
        if role + "_lod" in arrays:
            return refs, arrays[role + "_lod"]
        high = arrays[role + "_positions"][rep]
    descriptor = core.read_model(root, unit_id)
    source = root / "native/unit" / (unit_id[2:] + ".unit.main")
    gpu = source.with_suffix(".gpu")
    unit = native_writer.parse(source.read_bytes(), gpu.read_bytes() if gpu.is_file() else b"")
    skeleton = bones(unit["main"], {})
    links = []
    for row in descriptor["coverage"]:
        m, g = row["mesh"], row["group"]
        selected = np.asarray(row["roles"]) == role
        selected[refs[(refs[:, 0] == m) & (refs[:, 1] == g), 2]] = False
        indices = np.flatnonzero(selected)
        if not len(indices):
            continue
        positions = read_group(unit, unit["meshes"][m], g, skeleton, skin_names=False)[0]
        match = panel_correspondence(high, positions[indices])
        valid = match >= 0
        links.append(np.column_stack((np.full(valid.sum(), m), np.full(valid.sum(), g),
                                      indices[valid], match[valid])))
    return refs, np.concatenate(links) if links else np.empty((0, 4), dtype=np.int32)


def bind_panel(layer, part, project, native_lods):
    identity = part["instanceId"]
    source = layer["coverageSources"][identity]
    if (part["role"] == "ammo" or source["unitId"] != part["unitId"] or source["count"] != part["count"]
            or layer.get("migrationPending")):
        raise ValueError("贴花选面和当前部件不匹配，请重新选面")
    selected = np.zeros(part["count"] // 3, dtype=bool)
    selected[layer["coverage"][identity]] = True
    if not native_lods:
        layer["_nativeMask"] = selected
        return
    root = core.pack_for(project)
    path = root / "models" / (part["unitId"][2:] + ".npz")
    refs, lod = panel_links(root, part["unitId"], part["componentId"], path.stat().st_mtime_ns)
    coarse = lod[selected[lod[:, 3]], :3]
    layer["_linkedFaces"] = face_numbers(np.concatenate((refs[selected], coarse)))


def bind_face_selection(layer, part, project):
    """Resolve whole selected triangles once. Corner sectors keep their barycentric mask."""
    if layer.get("coverageMode") != "quads":
        return
    identity = part["instanceId"]
    source = layer.get("coverageSources", {}).get(identity, {})
    if source.get("unitId", part["unitId"]) != part["unitId"]:
        return
    selected = layer.get("coverage", {}).get(identity, [])
    quads = part["quads"]
    if not selected or not quads:
        return
    indices = np.unique(np.asarray(selected, dtype=int))
    if indices[0] < 0 or indices[-1] >= len(quads):
        return
    if len(indices) == len(quads):
        layer["coverageMode"] = "whole"
        return
    if not part.get("lodLinks"):
        return
    triangles = np.zeros(part["count"] // 3, dtype=np.uint8)
    for index in indices:
        a, b, corner, _ = quads[index]
        if b >= 0:
            triangles[a] = triangles[b] = 7
        else:
            triangles[a] |= 1 << corner
    if np.any((triangles != 0) & (triangles != 7)):
        return
    key = part["componentId"]
    path = core.pack_for(project) / "models" / (part["unitId"][2:] + ".npz")
    with np.load(path, allow_pickle=False) as arrays:
        lod = arrays[key + "_lod"]
        refs = arrays[key + "_refs"][arrays[key + "_representative"]]
    enabled = triangles == 7
    picked = np.concatenate((refs[enabled], lod[enabled[lod[:, 3]], :3]))
    layer["_linkedFaces"] = face_numbers(picked)


def face_numbers(refs):
    return (refs[:, 0].astype(np.int64) << 48) | (refs[:, 1].astype(np.int64) << 32) | refs[:, 2]


def bind_geometry(layers, refs):
    for layer in layers:
        if "_linkedFaces" in layer:
            layer["_nativeMask"] = np.isin(face_numbers(refs), layer["_linkedFaces"], kind="sort")


def supports_projection(layers):
    return all(layer.get("coverageMode") != "quads" or "_linkedFaces" in layer for layer in layers)


def layers_for(part, project, *, native_lods=False):
    layers = [copy.deepcopy(layer) for layer in core.paint_layers(project) if layer_applies(layer, part)
              and not (native_lods and layer.get("animation") and layer.get("opacity", 1) <= 0)]
    anchored = [layer for layer in layers if layer.get("imageHash") and layer.get("anchor", {}).get("assembledTransform")]
    ammo = part["role"] == "ammo"
    missing_sources = [layer for layer in layers if ammo and layer.get("kind") != "baseImage" and not layer.get("ammoSource") and
                       (layer.get("imageHash") or has_stamps(layer))]
    if anchored or missing_sources:
        assembly = core.assembly(project, part["hostEntityId"])
        components = {item["instanceId"]: item for item in assembly["parts"]}
        for layer in anchored:
            anchor = layer["anchor"]
            current = components.get(anchor["instanceId"])
            if current is None:
                continue
            delta = np.asarray(current["assembledTransform"]) @ np.linalg.inv(np.asarray(anchor["assembledTransform"]))
            projection = layer["projection"]
            projection["origin"] = (delta @ np.array([*projection["origin"], 1]))[:3].tolist()
            for axis in ("u", "v", "normal"):
                projection[axis] = (delta[:3, :3] @ np.asarray(projection[axis])).tolist()
            if layer.get("ammoSource", {}).get("instanceId") == current["instanceId"]:
                layer["ammoSource"]["assembledTransform"] = current["assembledTransform"]
        for layer in missing_sources:
            targets = [components.get(identity) for identity in layer.get("target", {}).get("componentInstanceIds", ())]
            sample = next((item for item in targets if item and item["role"] == "ammo"), None)
            sample = sample or components.get(part.get("ammoSyncSourceId"))
            if sample:
                layer["ammoSource"] = {key: sample[key] for key in ("unitId", "componentId", "instanceId", "assembledTransform")}
                layer["ammoSource"]["bounds"] = sample["localBounds"]
    if ammo:
        layers = [remap_layer(layer, part, {"bounds": part["localBounds"]}) for layer in layers]
    accepted = []
    bounds = None
    for layer in layers:
        layer.pop("_linkedFaces", None)
        layer.pop("_nativeMask", None)
        projection = layer.get("projection", {})
        if projection.get("type") == "surface":
            projection["_sections"] = np.asarray(projection["fit"]["profiles"], dtype=float).reshape(4, surface_fit.STATIONS, 4)
        if layer.get("coverageMode") == "faces":
            bind_panel(layer, part, project, native_lods)
        elif native_lods:
            bind_face_selection(layer, part, project)
        if layer["kind"] == "baseImage" or not layer.get("imageHash") or projection_intersects(layer, part["bounds"]):
            accepted.append(layer)
        elif native_lods and part["componentId"] != "ammo" and supports_projection([layer]):
            if bounds is None:
                root = core.pack_for(project)
                path = root / "models" / (part["unitId"][2:] + ".json")
                all_bounds = native_part_bounds(root, part["unitId"], path.stat().st_mtime_ns)
                local = all_bounds.get(part["componentId"], part["localBounds"])
                bounds = core.transformed_bounds(local, np.asarray(part["assembledTransform"]))
            if projection_intersects(layer, bounds):
                accepted.append(layer)
    return accepted


def projection_intersects(layer, bounds):
    minimum, maximum = bounds
    corners = np.array([[x, y, z] for x in (minimum[0], maximum[0]) for y in (minimum[1], maximum[1]) for z in (minimum[2], maximum[2])])
    projection = layer["projection"]
    if projection.get("type") == "surface":
        return surface_fit.intersects(corners, layer)
    if projection.get("type") == "cylinder":
        return True
    local = corners - np.asarray(projection["origin"])
    placement = layer.get("placement", {})
    x = local @ np.asarray(projection["u"]) - placement.get("x", 0)
    y = local @ np.asarray(projection["v"]) - placement.get("y", 0)
    angle = math.radians(placement.get("angle", 0))
    projected = np.stack((math.cos(angle) * x + math.sin(angle) * y,
                          -math.sin(angle) * x + math.cos(angle) * y,
                          local @ np.asarray(projection["normal"])), axis=1)
    scale = placement.get("scale", 1)
    limits = np.array([projection["width"] * scale / 2, projection["height"] * scale / 2, projection["depth"]])
    upper = limits.copy()
    if projection.get("depthMode") == "inward":
        upper[2] = .00002
        limits[2] += .00002
    return bool(np.all(projected.max(0) >= -limits) and np.all(projected.min(0) <= upper))


def layer_coverage(layer, part, triangle, barycentric):
    if "_nativeMask" in layer:
        return np.full(len(barycentric), layer["_nativeMask"][triangle], dtype=bool)
    coverage = layer.get("coverage", {})
    if layer.get("coverageMode") == "faces":
        return np.full(len(barycentric), triangle in coverage.get(part["instanceId"], ()), dtype=bool)
    if layer.get("coverageMode") != "quads":
        return np.ones(len(barycentric), dtype=bool)
    selection = coverage.get(part["instanceId"], [])
    source = layer.get("coverageSources", {}).get(part["instanceId"])
    if source and source["unitId"] != part["unitId"]:
        return np.zeros(len(barycentric), dtype=bool)
    mask = np.zeros(len(barycentric), dtype=bool)
    for index in selection:
        if not 0 <= index < len(part["quads"]):
            continue
        quad = part["quads"][index]
        if quad[0] != triangle and quad[1] != triangle:
            continue
        if quad[1] >= 0:
            mask[:] = True
        else:
            # Q_A is exactly the barycentric Voronoi sector at vertex A.
            corner = quad[2]
            mask |= ((barycentric[:, corner] >= barycentric[:, (corner + 1) % 3] - 1e-7) &
                     (barycentric[:, corner] >= barycentric[:, (corner + 2) % 3] - 1e-7))
    return mask


def triangle_pixels(uv, size, preserve_thin=False, *, coverage=False):
    """Return wrapped texels and their barycentric coordinates on the source triangle."""
    shifted = uv - np.floor(uv.mean(0))
    output = []
    for dx in range(math.floor(float(shifted[:, 0].min())), math.floor(float(shifted[:, 0].max())) + 1):
        for dy in range(math.floor(float(shifted[:, 1].min())), math.floor(float(shifted[:, 1].max())) + 1):
            points = (shifted - [dx, dy]) * size
            minimum = np.clip(np.floor(points.min(0)).astype(int), 0, size - 1)
            maximum = np.clip(np.ceil(points.max(0)).astype(int), 0, size - 1)
            a, b, c = points
            denominator = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
            if abs(denominator) < 1e-12:
                continue
            yy, xx = np.mgrid[minimum[1]:maximum[1] + 1, minimum[0]:maximum[0] + 1]
            x, y = xx + .5, yy + .5
            first = ((b[1] - c[1]) * (x - c[0]) + (c[0] - b[0]) * (y - c[1])) / denominator
            second = ((c[1] - a[1]) * (x - c[0]) + (a[0] - c[0]) * (y - c[1])) / denominator
            third = 1 - first - second
            inside = (first >= -1e-7) & (second >= -1e-7) & (third >= -1e-7)
            mask = inside
            if preserve_thin:
                # Even a wide triangle can have a long, subtexel tip. Cover every
                # intersected pixel square and give center samples priority in the bake.
                margins = np.abs(np.roll(points, -1, axis=0) - np.roll(points, 1, axis=0)).sum(axis=1)
                margins /= 2 * abs(denominator)
                mask = inside | ((first >= -margins[0]) & (second >= -margins[1]) & (third >= -margins[2]) &
                                 (x + .5 > points[:, 0].min()) & (x - .5 < points[:, 0].max()) &
                                 (y + .5 > points[:, 1].min()) & (y - .5 < points[:, 1].max()))
            if np.any(mask):
                barycentric = np.stack((first[mask], second[mask], third[mask]), axis=1)
                outside = ~inside[mask]
                if outside.any():
                    # Clipping negative weights can move a sample almost the length
                    # of a thin triangle. Project onto the closest edge in texel space.
                    samples_xy = np.column_stack((x[mask][outside], y[mask][outside]))
                    closest = np.zeros((len(samples_xy), 3))
                    best = np.full(len(samples_xy), np.inf)
                    for i in range(3):
                        j = (i + 1) % 3
                        edge = points[j] - points[i]
                        delta = samples_xy - points[i]
                        t = np.clip((delta @ edge) / max(edge @ edge, 1e-24), 0, 1)
                        distance = np.sum((delta - t[:, None] * edge) ** 2, axis=1)
                        nearer = distance < best
                        closest[nearer] = 0
                        closest[nearer, i] = 1 - t[nearer]
                        closest[nearer, j] = t[nearer]
                        best[nearer] = distance[nearer]
                    barycentric[outside] = closest
                samples = (xx[mask], yy[mask], barycentric)
                output.append((*samples, inside[mask]) if coverage else samples)
    return output


def source_images(layers):
    result = {}
    for layer in layers:
        for identity, artwork in ((layer.get("imageHash"), True), *((mask, False) for mask in core.emission_masks(layer, include_saved=False))):
            key = identity if artwork else ("mask", identity)
            if identity and key not in result:
                image = Image.open(core.image_path(identity)).convert("RGBA")
                pixels = np.asarray(image, dtype=np.float32) / 255
                if artwork:
                    pixels[:, :, :3] = linear(pixels[:, :, :3]) * pixels[:, :, 3:]
                result[key] = pixels
    return result


def sample_pixels(pixels, uv, *, repeat=False):
    height, width = pixels.shape[:2]
    if repeat:
        x = (uv[:, 0] % 1) * width - .5
        y = (uv[:, 1] % 1) * height - .5
    else:
        x = np.clip(uv[:, 0] * width - .5, 0, width - 1)
        y = np.clip(uv[:, 1] * height - .5, 0, height - 1)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    if repeat:
        # -1 is the last texel. Blend across the seam as in RepeatWrapping.
        x1, y1 = (x0 + 1) % width, (y0 + 1) % height
    else:
        x1, y1 = np.minimum(x0 + 1, width - 1), np.minimum(y0 + 1, height - 1)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    return ((pixels[y0, x0] * (1 - fx) + pixels[y0, x1] * fx) * (1 - fy) +
            (pixels[y1, x0] * (1 - fx) + pixels[y1, x1] * fx) * fy)


@lru_cache(maxsize=24)
def native_pixels(path, display):
    pixels = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255
    return linear(pixels) if display else pixels


def original_values(part, triangle, uv, root=None):
    root = root or core.BUILTIN
    group = next((group for group in part.get("materialGroups", []) if group["start"] <= triangle * 3 < group["start"] + group["count"]), None)
    if group is None:
        return None
    folder = root / "preview"
    identity = group.get("previewMaterial", group["material"])
    base_path = folder / (identity + "_base.png")
    data_path = folder / (identity + "_mra.png")
    if not base_path.is_file() or not data_path.is_file():
        return None
    coordinates = uv - np.floor(uv)
    base = sample_pixels(native_pixels(str(base_path), True), coordinates)
    data = sample_pixels(native_pixels(str(data_path), False), coordinates)
    parameters = np.ones((len(uv), 4), dtype=np.float32)
    parameters[:, :2] = data[:, :2]
    return base, parameters


def emission_strength(settings, points, seconds):
    mode = settings.get("mode", "static")
    if mode == "breathe":
        period = max(.1, float(settings["period"]))
        phase = float(settings.get("phase", 0))
        wave = (1 - math.cos(2 * math.pi * seconds / period + phase)) / 2
        return settings.get("minimum", .2) + (settings.get("maximum", 4) - settings.get("minimum", .2)) * wave
    strength = settings.get("intensity", 1)
    if mode != "flow":
        return strength
    progress = flow_position(settings, points)
    width = settings["width"]
    phase = (seconds * settings["speed"] + settings.get("phase", 0) / math.tau) % 1
    distance = phase * (1 + width) - progress
    start = np.clip(distance / (width * .2), 0, 1)
    tail = np.clip((width - distance) / (width * .8), 0, 1)
    return strength * (start * start * (3 - 2 * start)) * (tail * tail * (3 - 2 * tail))


def flow_position(settings, points):
    low, high = settings["range"]
    progress = np.clip((points[:, 0] - low) / (high - low), 0, 1)
    return 1 - progress if settings["direction"] == "frontToBack" else progress


def is_animated(layer):
    light = layer.get("emission", {})
    return (layer["kind"] == "emission" or light.get("enabled")) and light.get("mode") in ("flow", "breathe")


def has_stamps(layer):
    return layer["kind"] == "stroke" or layer["kind"] == "emission" and "brush" in layer


def masked_coverage(images, identity, uv):
    sample = sample_pixels(images[("mask", identity)], uv)
    return sample[:, 0] * sample[:, 3]


def evaluate(points, normals, barycentric, triangle, part, layers, images, seconds=0, original=None, animated_slots=None,
             prepared_brushes=None, color_coverage=None, decal_alpha=None, stock_uv=None, animation_hits=None):
    glass = part["surfaceRole"] == "glass"
    base = np.tile(color("#56627f" if glass else "#656b78"), (len(points), 1))
    emission = np.zeros((1 + len(animated_slots or ()), len(points), 3), dtype=np.float32)
    parameters = np.tile([.05, .13, 1., 1.] if glass else [.2, .65, 1., 1.], (len(points), 1))
    if original is not None:
        base, parameters = (value.copy() for value in original)
    # paint_layers places component colors before the ordered editable layers.
    for layer in layers:
        selected = layer["_sampleMask"] if "_sampleMask" in layer else layer_coverage(layer, part, triangle, barycentric)
        opacity = np.clip(float(layer.get("opacity", 1)), 0, 1)
        alpha = selected.astype(np.float32) * opacity
        if has_stamps(layer):
            stamps = prepared_brushes[layer["layerId"]] if prepared_brushes is not None else prepare_brush(layer, part)
            alpha *= brush_weights(points, normals, layer, stamps)
        uv = None
        if layer.get("imageHash"):
            if layer["kind"] == "baseImage":
                if stock_uv is None:
                    raise ValueError("部件底图缺少原始 UV 坐标")
                uv, valid = stock_uv * layer.get("tiles", [1, 1]), True
                sample = sample_pixels(images[layer["imageHash"]], uv, repeat=True)
            else:
                uv, valid = layer["_sampleUV"] if "_sampleUV" in layer else projection_coordinates(points, normals, layer)
                sample = sample_pixels(images[layer["imageHash"]], uv)
            alpha *= valid * sample[:, 3]
            rgb = np.divide(sample[:, :3], sample[:, 3:], out=np.zeros_like(sample[:, :3]), where=sample[:, 3:] > 1e-8)
        else:
            rgb = color(layer.get("color", "#ffffff"))
        # A neighbouring layer can paint this draw even when this GIF's
        # entire cropped area is transparent. Track actual samples per layer.
        if animation_hits is not None and (layer.get("animation") or layer["layerId"] in (animated_slots or ())):
            if layer["layerId"] not in animation_hits and np.any(alpha > 0):
                animation_hits.add(layer["layerId"])
        if layer["kind"] != "emission":
            if decal_alpha is not None:
                decal_alpha[:] = alpha
            if color_coverage is not None:
                color_coverage |= alpha > 0
            base = base * (1 - alpha[:, None]) + rgb * alpha[:, None]
            emission *= 1 - alpha[:, None]
            if layer["kind"] == "baseImage":
                # Only replace albedo. Retain the metalness and roughness below it.
                continue
            parameters[:, 0] = parameters[:, 0] * (1 - alpha) + float(layer.get("metalness", .2)) * alpha
            parameters[:, 1] = parameters[:, 1] * (1 - alpha) + float(layer.get("roughness", .65)) * alpha
        settings = layer.get("emission", {})
        if layer["kind"] == "emission" or settings.get("enabled"):
            slot = animated_slots.get(layer["layerId"], 0) if animated_slots else 0
            if slot:
                peak = settings.get("maximum", 4) if settings["mode"] == "breathe" else settings.get("intensity", 1)
            else:
                peak = emission_strength(settings, points, seconds)
            amount = alpha * peak
            if uv is not None and settings.get("regions"):
                for region in settings["regions"]:
                    mask = masked_coverage(images, region["maskHash"], uv)
                    tint = color(region["color"]) * (rgb if region.get("useImageColor") else 1)
                    emission[slot] += tint * (amount * mask)[:, None]
            else:
                if settings.get("maskHash") and uv is not None:
                    amount *= masked_coverage(images, settings["maskHash"], uv)
                tint = color(settings.get("color", layer.get("color", "#ffffff")))
                emission[slot] += tint * (rgb if uv is not None else 1) * amount[:, None]
    return np.clip(base, 0, 1), np.maximum(emission if animated_slots else emission[0], 0), parameters


def stamp_targets(stamp, part):
    return (stamp["unitId"] == part["unitId"] and
            (stamp["partId"] == part["instanceId"] or part["instanceId"] in stamp.get("additionalPartIds", ())))


def prepare_brush(layer, part):
    matrix = np.asarray(part["assembledTransform"])
    inverse = np.linalg.inv(matrix[:3, :3])
    prepared = []
    for stamp in layer.get("brush", {}).get("stamps", []):
        if not stamp_targets(stamp, part):
            continue
        center = (matrix @ np.array([*stamp["position"], 1]))[:3]
        normal = np.asarray(stamp["normal"]) @ inverse
        normal /= max(float(np.linalg.norm(normal)),1e-12)
        prepared.append((center, normal, stamp["radius"]))
    return prepared


def solid_brush(layer, points, normals, stamps):
    """Prove full coverage before replacing a brush texture with a constant.

    The opaque core of each stamp is convex. All three corners must be
    inside the *same* stamp; isolated hits on three corners do not suffice.
    """
    if (layer["kind"] != "stroke" or layer.get("opacity", 1) != 1 or layer.get("imageHash")
            or layer.get("coverageMode") == "quads" or layer.get("emission", {}).get("enabled")):
        return False
    hardness = float(layer["brush"].get("hardness", .7))
    covered = np.zeros(len(points), dtype=bool)
    for center, normal, radius in stamps:
        candidates = np.flatnonzero(~covered & (normals @ normal > .05))
        if not len(candidates):
            continue
        relative = points[candidates] - center
        depth = relative @ normal
        radial = np.linalg.norm(relative - depth[..., None] * normal, axis=2)
        covered[candidates] = ((np.abs(depth) <= radius * .5) & (radial <= radius * hardness)).all(axis=1)
        if covered.all():
            return True
    return False


def single_magazine_sample(part):
    # A single native sample has no hidden copies requiring shared UVs.
    return (part.get("role") == "ammo" and not part.get("ejectedCasing")
            and (part.get("attachment") or {}).get("role") == "magazine"
            and len(part.get("ammoInstances", ())) == 1)


def spatial_light(layers):
    # Legacy quad selections index the representative mesh. Keep their native UV mapping.
    return (supports_projection(layers)
            and any(layer["kind"] == "emission" or layer.get("emission", {}).get("enabled") for layer in layers)
            and any(has_stamps(layer) or layer.get("imageHash") or
                    layer.get("emission", {}).get("mode") == "flow" for layer in layers))


def projected_artwork(layers):
    """A projected image has an authored position on every native mesh."""
    return (any(layer.get("imageHash") for layer in layers)
            and supports_projection(layers))


def shared_decal_uvs(layers):
    return (projected_artwork(layers) and not any((layer.get("animation") and layer["kind"] != "baseImage") or has_stamps(layer) or layer["kind"] == "emission"
            or layer.get("emission", {}).get("enabled") for layer in layers))


def light_coordinates(vertices, refs):
    """Project each face along its dominant axis in the shader's bind-pose space."""
    normals = np.cross(vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0])
    axes = np.argmax(np.abs(normals), axis=1)
    sides = 2 * axes + (normals[np.arange(len(axes)), axes] < 0)
    coords = np.empty((*vertices.shape[:2], 2), dtype=np.float32)
    charts = {}
    for mesh in np.unique(refs[:, 0]):
        on_mesh = refs[:, 0] == mesh
        low, high = vertices[on_mesh].min(axis=(0, 1)), vertices[on_mesh].max(axis=(0, 1))
        for axis in np.unique(axes[on_mesh]):
            u, v = (i for i in range(3) if i != axis)
            extent = np.maximum((high - low)[[u, v]], 1e-8)
            scale = np.exp2(np.floor(np.log2(.875 / extent)))
            # Quantization gives related draws reusable shader constants and leaves a border.
            offset = np.rint((.5 - (low[[u, v]] + high[[u, v]]) * (.5 * scale)) * 16) / 16
            selected = on_mesh & (axes == axis)
            coords[selected] = vertices[selected][:, :, [u, v]] * scale + offset
            charts[int(mesh), int(axis)] = (u, v, *map(float, scale), *map(float, offset))
    return coords, sides, charts


def crop_chart(chart, faces, size):
    """Keep the original texel density without exporting an almost empty full texture."""
    points = faces * size
    guard = max(4, size // 128)
    lo = np.floor(points.min(axis=(0, 1)) - guard).astype(int)
    hi = np.ceil(points.max(axis=(0, 1)) + guard).astype(int)
    side = 64  # Smallest square supported by the stock albedo template's resident mip chain.
    while side < size:
        step = side // 4
        start = np.clip((lo // step) * step, 0, size - side)
        if np.all(hi <= start + side):
            ratio = size / side
            u, v, su, sv, ou, ov = chart
            cropped = (u, v, su * ratio, sv * ratio, ou * ratio - float(start[0]) / side,
                       ov * ratio - float(start[1]) / side)
            return cropped, (points - start) / side, side
        side *= 2
    return chart, faces, size


def chart_footprint(uv, depth, size):
    """Depth plane at every coarse texel touched by a face and its filter footprint."""
    points = uv.astype(np.float64) * size
    a, b, c = points
    ab, bc, ca = a - b, b - c, c - a
    area = bc[1] * (a[0] - c[0]) - bc[0] * (a[1] - c[1])
    if abs(area) < 1e-12:
        return []
    # Two texels cover the box reduction and the following bilinear lookup.
    radius = 2
    lo = np.maximum(0, np.floor(points.min(0) - radius).astype(int))
    hi = np.minimum(size - 1, np.ceil(points.max(0) + radius).astype(int))
    yy, xx = np.mgrid[lo[1]:hi[1]+1, lo[0]:hi[0]+1]
    x, y = xx + .5 - c[0], yy + .5 - c[1]
    first = (bc[1] * x - bc[0] * y) / area
    second = (ca[1] * x - ca[0] * y) / area
    margins = radius * np.abs([bc, ca, ab]).sum(1) / abs(area)
    keep = (first >= -margins[0]) & (second >= -margins[1]) & (1 - first - second >= -margins[2])
    values = depth[2] + first[keep] * (depth[0] - depth[2]) + second[keep] * (depth[1] - depth[2])
    return [(xx[keep], yy[keep], values)]


def brush_weights(points, normals, layer, stamps):
    result = np.zeros(len(points),dtype=np.float32)
    hardness = float(layer.get("brush",{}).get("hardness",.7))
    lower, upper = points.min(0), points.max(0)
    for center, normal, radius in stamps:
        # The stamp is confined to a cylinder of depth ±radius/2.
        if any(np.maximum(lower - center, center - upper) > radius * 1.12):
            continue
        relative = points-center
        depth = relative@normal
        distance = np.linalg.norm(relative-depth[:,None]*normal,axis=1)/radius
        fade = np.clip((1-distance)/max(1-hardness,1e-5),0,1)
        fade = fade*fade*(3-2*fade)
        result = np.maximum(result,fade*(normals@normal>.05)*(np.abs(depth)<=radius*.5))
    return result


def part_arrays(part, project):
    path = core.pack_for(project) / "models" / (part["unitId"][2:] + ".npz")
    with np.load(path, allow_pickle=False) as arrays:
        role = part["componentId"]
        representative = arrays[role + "_representative"]
        positions = arrays[role + "_positions"][representative]
        uvs = arrays[role + "_uvs"][representative]
        refs = arrays[role + "_refs"][representative]
    return positions, uvs, refs


def protected_refs(refs, guard):
    locked = np.zeros(len(refs), dtype=bool)
    for (mesh, group), mask in guard.items():
        ids = (refs[:, 0] == mesh) & (refs[:, 1] == group)
        locked[ids] = mask[refs[ids, 2]]
    return locked


def objective_faces(part, positions, refs):
    """Only join vertices in one draw. Different LODs can share UVs and positions."""
    if "opticObjectives" not in part:
        return None
    window = part["opticWindow"]
    if refs is None:
        return surface_fit.optic_objectives(window, positions)
    objectives = np.zeros(len(positions), dtype=bool)
    for mesh, group in np.unique(refs[:, :2], axis=0):
        rows = (refs[:, 0] == mesh) & (refs[:, 1] == group)
        objectives[rows] = surface_fit.optic_objectives(window, positions[rows])
    return objectives


def paint_masks(part, positions, layers, prepared_brushes=None, *, refs=None):
    matrix = np.asarray(part["assembledTransform"])
    points = positions @ matrix[:3, :3].T + matrix[:3, 3]
    normals = np.cross(positions[:, 1] - positions[:, 0], positions[:, 2] - positions[:, 0]) @ np.linalg.inv(matrix[:3, :3])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-20)
    result = {}
    interior = None
    objectives = objective_faces(part, positions, refs)
    for layer in layers:
        mask = np.full(len(positions), layer.get('opacity', 1) > 0, dtype=bool)
        if objectives is not None:
            # An underlying fill or a separate glow must not re-enable glass.
            mask &= ~objectives
        if has_stamps(layer):
            centers = points.mean(1)
            radii = np.linalg.norm(points-centers[:,None,:],axis=2).max(1)
            touched = np.zeros(len(positions),dtype=bool)
            stamps = prepared_brushes[layer["layerId"]] if prepared_brushes is not None else prepare_brush(layer, part)
            for center, normal, radius in stamps:
                depth = (points - center) @ normal
                touched |= ((np.linalg.norm(centers - center, axis=1) <= radii + radius * 1.2) &
                            (normals @ normal > .05) & (depth.min(1) <= radius * .5) & (depth.max(1) >= -radius * .5))
            mask &= touched
        if "_nativeMask" in layer:
            mask &= layer["_nativeMask"]
        elif layer.get("coverageMode") == "faces":
            if "_linkedFaces" in layer:
                raise ValueError("选面缺少当前网格的原生索引")
            mask &= np.isin(np.arange(len(positions)), layer["coverage"].get(part["instanceId"], []))
        elif layer.get('coverageMode') == 'quads':
            selected = np.zeros(len(positions), dtype=bool)
            for index in layer.get('coverage', {}).get(part['instanceId'], []):
                quad = part['quads'][index]
                selected[quad[0]] = True
                if quad[1] >= 0:
                    selected[quad[1]] = True
            mask &= selected
        if layer.get('imageHash') and layer["kind"] != "baseImage":
            if part.get("opticWindow"):
                if interior is None:
                    interior = surface_fit.optic_interior(part["opticWindow"], positions)
                mask &= ~interior
            projection = layer['projection']
            if projection.get('type') == 'cylinder':
                mask &= cylinder_intersects(points, layer)
            elif projection.get('type') == 'surface' and 'frontLimit' in projection["fit"]:
                mask &= surface_fit.triangle_candidates(points, normals, layer)
            elif projection.get('type') == 'surface':
                # A folded triangle can cross the image with all three corners
                # outside it. Include edge and centre probes before rasterizing.
                probes = np.concatenate((points, (points + np.roll(points, 1, axis=1)) * .5,
                                         points.mean(axis=1, keepdims=True)), axis=1)
                uv, _ = projection_coordinates(probes.reshape(-1, 3), np.repeat(normals, 7, axis=0), layer)
                uv = uv.reshape(-1, 7, 2)
                crop = layer.get("crop", [0, 0, 1, 1])
                mask &= np.all(uv.max(1) >= crop[:2], axis=1) & np.all(uv.min(1) <= crop[2:], axis=1)
                depth = (points - projection["origin"]) @ np.asarray(projection["normal"])
                back, front = surface_fit.depth_limits(projection["fit"])
                mask &= (depth.min(1) <= front) & (depth.max(1) >= back)
                mask &= normals @ np.asarray(projection["normal"]) >= -.2
            else:
                uv, _ = projection_coordinates(points.reshape(-1,3), np.repeat(normals,3,axis=0), layer)
                crop = np.asarray(layer.get('crop',[0,0,1,1]))
                uv = ((uv-crop[:2])/(crop[2:]-crop[:2])).reshape(-1,3,2)
                mask &= np.all(uv.max(1) >= 0, axis=1) & np.all(uv.min(1) <= 1, axis=1)
                normal = np.asarray(projection['normal'])
                depth = (points-np.asarray(projection['origin'])) @ normal
                back, front = plane_depth_range(projection)
                mask &= (depth.min(1) <= front) & (depth.max(1) >= back)
                if not projection.get('wrap', True):
                    mask &= normals @ normal > projection.get('cutoff',.001)
        result[layer['layerId']] = mask
    return result


def animation_groups(clips, masks, triangles):
    """Partition by the ordered set of clocks on each face, before reading frames.

    Keep the empty group for static paint. Even an initially transparent GIF
    may cover the same face as a second clip later in its loop.
    """
    groups = {(): np.asarray(triangles, dtype=np.intp)}
    for layer in clips:
        key = layer["layerId"]
        mask = masks[key]
        updated = {}
        for ids, indices in groups.items():
            hits = mask[indices]
            if hits.all():
                updated[ids + (key,)] = indices
            elif hits.any():
                updated[ids + (key,)] = indices[hits]
                updated[ids] = indices[~hits]
            else:
                updated[ids] = indices
        groups = updated
    return groups


def animation_bins(bins, clips, masks):
    """Keep a shared atlas when one face already needs every active clock.

    Edges of partially overlapping images can stay with their overlap instead
    of allocating several high-resolution grids per draw.
    """
    for row in bins:
        faces = row["triangles"]
        if len(clips) > 1:
            groups = animation_groups(clips, masks, faces)
            combined = {key for ids in groups for key in ids}
            if max(map(len, groups)) < len(combined):
                for indices in groups.values():
                    yield dict(triangles=indices.tolist())
                continue
        yield dict(triangles=faces)


def uv_footprint(uv, cells=32):
    """Include a guard cell on both sides of each wrapped UV interval."""
    low = np.floor(uv.min(0) * cells).astype(int) - 1
    high = np.floor(uv.max(0) * cells).astype(int) + 1
    x, y = (np.arange(start, start + min(cells, stop - start + 1)) % cells
            for start, stop in zip(low, high))
    return np.ix_(y, x)


def pack_decal_groups(grouped, uvs):
    """Merge complete face directions only where their guarded UV regions are disjoint."""
    packed = {}
    occupancy = defaultdict(list)
    for key, faces in grouped.items():
        covered = np.zeros((32, 32), dtype=bool)
        for face in faces:
            covered[uv_footprint(uvs[face])] = True
        for other, used in occupancy[key[:2]]:
            if not np.any(covered & used):
                packed[other].extend(faces)
                used |= covered
                break
        else:
            packed[key] = list(faces)
            occupancy[key[:2]].append((key, covered))
    return packed


@lru_cache(maxsize=256)
def preview_resolution(path):
    if not path.is_file():
        return 0
    with Image.open(path) as image:
        return max(image.size)


def decal_resolution(part, root, triangles, world, uvs, normals, layers, masks, images, limit):
    """Match the stock surface and projected image texel density, up to the existing limit."""
    density = 256.
    for group in part.get("materialGroups", ()):
        first, end = group["start"], group["start"] + group["count"]
        if np.any((triangles * 3 >= first) & (triangles * 3 < end)):
            name = group.get("previewMaterial", group["material"])
            for suffix in ("_base.png", "_mra.png"):
                density = max(density, preview_resolution(root / "preview" / (name + suffix)))
    for layer in layers:
        image_id = layer.get("imageHash")
        if not image_id:
            continue
        if layer["kind"] == "baseImage":
            height, width = images[image_id].shape[:2]
            repeat_x, repeat_y = layer.get("tiles", [1, 1])
            density = max(density, width * repeat_x, height * repeat_y)
            continue
        if layer["projection"].get("type", "plane") not in ("plane", "surface"):
            return limit
        active = triangles[masks[layer["layerId"]][triangles]]
        if not len(active):
            continue
        mapped, _ = projection_coordinates(world[active].reshape(-1, 3), np.repeat(normals[active], 3, axis=0), layer)
        height, width = images[image_id].shape[:2]
        mapped = mapped.reshape(-1, 3, 2) * (width, height)
        tex_edges = uvs[active, 1:].astype(np.float64) - uvs[active, :1]
        valid = np.abs(np.linalg.det(tex_edges)) > 1e-14
        if valid.any():
            derivative = np.linalg.solve(tex_edges[valid], (mapped[:, 1:] - mapped[:, :1])[valid])
            density = max(density, float(np.linalg.norm(derivative, axis=(1, 2)).max()))
        if density >= limit:
            return limit
    return min(limit, 1 << (max(1, math.ceil(density)) - 1).bit_length())


def decal_samples(ink, surface):
    """Sample both artwork and visible background before padding the UV islands."""
    samples = []
    for mask in (ink, surface & ~ink):
        indices = np.flatnonzero(mask)
        if len(indices) > 1024:
            indices = indices[np.linspace(0, len(indices) - 1, 1024, dtype=int)]
        y, x = np.unravel_index(indices, mask.shape)
        samples.append((np.column_stack((x, y)) + .5) / (mask.shape[1], mask.shape[0]))
    return np.concatenate(samples).astype(np.float32)


def stock_decal_parameters(preview, alpha, layer, samples, full, coverage=None):
    """Composite metalness and roughness on the native material's own texel grid."""
    if not preview.is_file() or not len(samples):
        return full
    stock = native_pixels(str(preview), False)
    h, w = stock.shape[:2]
    if max(w, h) >= full.shape[0] or min(w, h) < 32 or any(n & (n-1) for n in (w, h)):
        return full
    active = np.asarray(Image.fromarray(alpha).resize((w, h), Image.Resampling.BOX))
    target = np.asarray([layer.get("metalness", .2), layer.get("roughness", .65)], np.float32)
    candidate = np.ones((h, w, 4), np.float32)
    candidate[..., :2] = stock[..., :2] * (1 - active[..., None]) + target * active[..., None]
    original = sample_pixels(stock, samples)[:, :2]
    strength = sample_pixels(alpha[..., None], samples)
    expected = original * (1 - strength) + target * strength
    actual = sample_pixels(candidate, samples)[:, :2]
    error = np.max(np.abs(actual - expected), axis=1)
    if np.quantile(error, .95) > .04 or error.max() > .12:
        return full
    if coverage is not None:
        # Keep a complete neighborhood at the stock MRA template's first
        # resident mip; avoid copying irrelevant stock detail into every ZIP.
        tiles = np.asarray(Image.fromarray(coverage.astype(np.float32)).resize((32, 32), Image.Resampling.BOX)) > 0
        padded = np.pad(tiles, 1, mode="wrap")
        guard = np.logical_or.reduce([padded[y:y+32, x:x+32] for y in range(3) for x in range(3)])
        keep = np.repeat(np.repeat(guard, h // 32, axis=0), w // 32, axis=1)
        candidate[~keep, :2] = target
    return candidate


def plain_decal_faces(layer, image, world, normals, candidates):
    """Classify constant and transparent projected triangles before allocating UV maps."""
    varying = candidates.copy()
    solids = defaultdict(list)
    height, width = image.shape[:2]
    faces = np.flatnonzero(candidates)
    mapped, valid = projection_coordinates(world[faces].reshape(-1, 3), np.repeat(normals[faces], 3, axis=0), layer)
    mapped = mapped.reshape(-1, 3, 2)
    valid = valid.reshape(-1, 3).all(1)
    lo = np.clip(np.floor(mapped.min(1) * (width, height) - .5), (0, 0), (width-1, height-1)).astype(int)
    hi = np.clip(np.ceil(mapped.max(1) * (width, height) - .5), (0, 0), (width-1, height-1)).astype(int)
    for index, face in enumerate(faces):
        x, y = lo[index]
        right, bottom = hi[index] + 1
        area = image[y:bottom, x:right]
        if not np.any(area[..., 3]):
            varying[face] = False
        elif valid[index] and layer.get("opacity", 1) == 1:
            value = area[0, 0]
            if value[3] == 1 and np.all(area == value):
                varying[face] = False
                solids[tuple(value[:3])].append(face)
    return varying, solids


def collapsed_uv_faces(uvs, positions):
    edges = uvs[:, 1:].astype(np.float64) - uvs[:, :1]
    area = edges[:, 0, 0] * edges[:, 1, 1] - edges[:, 0, 1] * edges[:, 1, 0]
    spatial_area = np.cross(positions[:, 1] - positions[:, 0], positions[:, 2] - positions[:, 0])
    return (area == 0) & np.any(spatial_area != 0, axis=1)


def light_resolution(triangles, world, uvs, layers, masks, brushes):
    """Preserve a fine mask even when a simplified mesh squeezes the UVs."""
    side = 512
    for layer in layers:
        if layer["kind"] != "emission" and not layer.get("emission", {}).get("enabled"):
            continue
        if layer.get("imageHash"):
            side = max(side, 1024)
        key = layer["layerId"]
        if not brushes.get(key):
            continue
        hit = triangles[masks[key][triangles]]
        uv = uvs[hit].astype(np.float64)
        edge = uv[:, 1:] - uv[:, :1]
        valid = np.abs(np.linalg.det(edge)) > 1e-16
        if not valid.any():
            continue
        points = world[hit[valid]]
        # Largest 3D displacement per UV unit, in any direction. Keep at
        # least three texels per brush radius where the texture budget permits.
        gradient = np.linalg.solve(edge[valid], points[:, 1:] - points[:, :1])
        stretch = np.linalg.svd(gradient, compute_uv=False)[:, 0].max()
        radius = min(stamp[2] for stamp in brushes[key])
        while side < 2048 and side * radius < 3 * stretch:
            side *= 2
    return side


def background_groups(part, layers, masks, affected, emitter):
    """UV0 is identical on repeated islands. Bake them once per original material.

    Leave faces with spatially varying overlays to the ordinary projection path.
    An ejected casing cannot be split between multiple materials.
    """
    eligible = affected.copy()
    base_layers = []
    for layer in layers:
        mask = masks[layer["layerId"]]
        if layer["kind"] == "baseImage" and mask.any():
            eligible &= mask
            base_layers.append(layer)
        elif (layer["kind"] in ("fill", "brush") and not layer.get("imageHash")
              and not layer.get("emission", {}).get("enabled") and layer.get("coverageMode") != "quads"
              and "_nativeMask" not in layer):
            if mask.any():
                eligible &= mask
                base_layers.append(layer)
        else:
            eligible &= ~mask
    if not eligible.any() or not any(layer["kind"] == "baseImage" for layer in base_layers):
        return
    groups = defaultdict(list)
    for entry in part.get("materialGroups", ()):
        start, count = entry["start"] // 3, entry["count"] // 3
        indices = np.flatnonzero(eligible[start:start + count]) + start
        if len(indices):
            groups[(entry["material"], entry.get("previewMaterial"))].extend(indices.tolist())
    if not part.get("materialGroups"):
        groups[None] = np.flatnonzero(eligible).tolist()
    if emitter and (len(groups) != 1 or len(next(iter(groups.values()))) != len(affected)):
        return
    for faces in groups.values():
        yield faces, base_layers


def background_pixels(part, triangle, layers, images, root, side, cancel):
    """Sample at texel centres, including outside the original triangle islands."""
    base = np.empty((side, side, 3), np.float32)
    parameters = np.empty((side, side, 4), np.float32)
    axis = (np.arange(side, dtype=np.float32) + .5) / side
    for y in range(0, side, 32):
        cancel()
        uv = np.stack(np.meshgrid(axis, axis[y:y+32]), -1).reshape(-1, 2)
        original = original_values(part, triangle, uv, root)
        # All layers in this pass depend only on UV0, never on pose or normal.
        dummy = np.broadcast_to(np.zeros(3, np.float32), (len(uv), 3))
        rgb, _, material = evaluate(dummy, dummy, dummy, triangle, part, layers, images,
                                    original=original, stock_uv=uv)
        base[y:y+32] = rgb.reshape(-1, side, 3)
        parameters[y:y+32] = material.reshape(-1, side, 4)
    return dict(base=base, parameters=parameters, emission=np.zeros((1, 1, 3), np.float32))


def surfaces(part, project, size=512, cancel=lambda: None, for_preview=False, masks=None, seconds=0,
             native_motion=False, geometry=None, native_unit=None, shared_uv=False,
             repair_collapsed_uv=False, position_decal=False, frame_cache=None):
    layers = layers_for(part, project, native_lods=native_unit is not None)
    if for_preview:
        layers = copy.deepcopy(layers)
        for layer in layers:
            settings = layer.get("emission", {})
            if settings.get("mode") in ("breathe", "flow"):
                if settings["mode"] == "breathe":
                    settings["intensity"] = settings.get("maximum", 4)
                settings["mode"] = "static"
    positions, uvs, refs = geometry if geometry is not None else part_arrays(part, project)
    bind_geometry(layers, refs)
    native_root = core.pack_for(project)
    # A model emitter overrides the Unit's slot table with one material.
    # Bake both painted and untouched faces into the same stock UV layout.
    emitter = bool(part.get("ejectedCasing") and not for_preview)
    opaque_fill = any(layer["kind"] in ("fill", "brush") and layer.get("coverageMode") != "quads" and layer.get("opacity", 1) == 1 for layer in layers)
    has_native = not opaque_fill and bool(part.get("materialGroups")) and (native_root / "preview/materials.json").is_file()
    if not for_preview and geometry is None and any(layer.get("imageHash") for layer in layers):
        size = max(size, 2048)
    matrix = np.asarray(part["assembledTransform"])
    assembled = positions @ matrix[:3, :3].T + matrix[:3, 3]
    if shared_uv or position_decal:
        include_wrapped_lod_depth(layers, part["bounds"], assembled)
    local_normals = np.cross(positions[:, 1] - positions[:, 0], positions[:, 2] - positions[:, 0])
    normals = local_normals @ np.linalg.inv(matrix[:3, :3])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-20)
    sides = np.argmax(np.abs(local_normals), axis=1) * 2 + (np.take_along_axis(local_normals, np.argmax(np.abs(local_normals), axis=1)[:, None], axis=1)[:, 0] < 0)
    images = source_images(layers)
    flipbook = native_motion and any(layer.get("animation") for layer in layers)
    if flipbook and frame_cache is None:
        frame_cache = flipbook_bake.FrameCache()
    streamed_artwork = not flipbook and native_unit is not None and any(layer.get("imageHash") for layer in layers) and not any(
        layer["kind"] == "emission" or layer.get("emission", {}).get("enabled") for layer in layers)
    pack_sides = streamed_artwork and part["componentId"] != "ammo" and supports_projection(layers) and not any(
        has_stamps(layer) for layer in layers)
    prepared_brushes = {layer["layerId"]: prepare_brush(layer, part) for layer in layers if has_stamps(layer)}
    brush_export = bool(prepared_brushes) and native_unit is not None and not for_preview
    if brush_export and part["role"] == "ammo" and solid_brush(
            layers[-1], assembled, normals, prepared_brushes.get(layers[-1]["layerId"], ())):
        last = layers[-1]
        yield dict(key=part["instanceId"] + "/solid-brush", instanceId=part["instanceId"], unitId=part["unitId"],
                   componentId=part["componentId"], surfaceRole=part["surfaceRole"], triangles=list(range(len(refs))),
                   refs=refs.tolist(), base=color(last.get("color", "#ffffff")),
                   parameters=np.array([last.get("metalness", .2), last.get("roughness", .65), 1., 1.]),
                   emission=np.zeros((1, 1, 3), dtype=np.float32))
        return
    # A brush has one authored center and depth on every LOD, as in the workbench.
    bake_uvs, charts = uvs, {}
    masks = masks if masks is not None else paint_masks(part, positions, layers, prepared_brushes, refs=refs)
    affected = np.logical_or.reduce(list(masks.values())) if masks else np.zeros(len(positions), dtype=bool)
    if emitter and affected.any():
        affected[:] = True
    has_background = any(layer["kind"] == "baseImage" for layer in layers)
    if has_background and not position_decal:
        for i, (faces, active) in enumerate(background_groups(part, layers, masks, affected, emitter)):
            metadata = dict(key=f'{part["instanceId"]}/base-{i}', instanceId=part["instanceId"],
                            unitId=part["unitId"], componentId=part["componentId"], surfaceRole=part["surfaceRole"],
                            artwork=True, triangles=faces, refs=refs[faces].tolist())
            if flipbook and any(layer.get("animation") for layer in active):
                yield from flipbook_bake.surface(metadata, part, active, masks, images, assembled, normals,
                                                 uvs, prepared_brushes, native_root, cancel, whole_uv=True,
                                                 frame_cache=frame_cache)
            else:
                side = decal_resolution(part, native_root, np.asarray(faces), assembled, uvs, normals,
                                        active, masks, images, size if for_preview else max(2048, size))
                yield dict(**metadata, **background_pixels(part, faces[0], active, images, native_root, side, cancel))
            affected[faces] = False
        if not affected.any():
            return
    # Brush, masked image and base color must be readable at the same UV0 in
    # every pass. Skinning does not change UV0. A degenerate triangle must
    # never switch a whole component to a different coordinate system.
    native_light_uv = (native_unit is not None and not emitter and not position_decal
                       and (flipbook or spatial_light(layers)))
    if position_decal:
        # Share projection constants across the native detail levels. Only these
        # faces use the extra shader, and their stock UVs still sample the base material.
        raw = native_positions(native_unit, refs[affected])
        coords, directions, common = light_coordinates(raw, np.zeros((len(raw), 1), dtype=int))
        raw_positions = np.empty_like(positions)
        raw_positions[affected] = raw
        bake_uvs = uvs.copy()
        bake_uvs[affected], sides[affected] = coords, directions
        charts = {(int(mesh), axis): chart for mesh in np.unique(refs[affected, 0])
                  for (_, axis), chart in common.items()}
    elif native_light_uv:
        # A face with zero UV area cannot hold a 2D mask. Sample its centre
        # independently, retaining the time channel when hit by an animation.
        collapsed = affected & collapsed_uv_faces(uvs, positions)
        for triangle in np.flatnonzero(collapsed):
            cancel()
            triangle_layers = [layer for layer in layers if masks[layer["layerId"]][triangle]]
            if flipbook and any(layer.get("animation") for layer in triangle_layers):
                metadata = dict(key=f'{part["instanceId"]}/frame-point-{triangle}', instanceId=part["instanceId"],
                                unitId=part["unitId"], componentId=part["componentId"], surfaceRole=part["surfaceRole"],
                                triangles=[int(triangle)], refs=refs[triangle:triangle+1].tolist(), artwork=True)
                yield from flipbook_bake.surface(metadata,part,triangle_layers,masks,images,assembled,normals,
                                                 uvs,prepared_brushes,native_root,cancel,collapsed=True,frame_cache=frame_cache)
                continue
            moving = [layer for layer in triangle_layers if native_motion and is_animated(layer)]
            slots = {layer["layerId"]: i + 1 for i, layer in enumerate(moving)}
            center = assembled[triangle].mean(0)[None]
            hit = np.zeros(1, dtype=bool)
            values = evaluate(center, normals[triangle][None],
                              np.full((1, 3), 1/3), triangle, part, triangle_layers, images,
                              stock_uv=uvs[triangle].mean(0)[None],
                              original=original_values(part, triangle, uvs[triangle].mean(0)[None], native_root),
                              prepared_brushes=prepared_brushes, animated_slots=slots, color_coverage=hit)
            rgb, light, params = values
            animated = []
            if moving:
                for layer, value in zip(moving, light[1:], strict=True):
                    if not value.any():
                        continue
                    settings = layer["emission"]
                    pixels = np.zeros((64, 64, 4), np.float32)
                    pixels[..., :3] = value[0]
                    if settings["mode"] == "flow":
                        pixels[..., 3] = flow_position(settings, center)[0]
                    animated.append((layer["layerId"], settings, pixels))
                light = light[0]
            if animated:
                light = np.broadcast_to(light[0], (64, 64, 3))
            else:
                light = light.reshape(1, 1, 3)
            yield dict(key=f'{part["instanceId"]}/collapsed-{triangle}', instanceId=part["instanceId"],
                       unitId=part["unitId"], componentId=part["componentId"], surfaceRole=part["surfaceRole"],
                       triangles=[int(triangle)], refs=refs[triangle:triangle+1].tolist(),
                       base=rgb[0], parameters=params[0], emission=light, nativeBrushUV=True, animated=animated,
                       untouchedTriangles=() if hit.any() or animated or light.any() else (int(triangle),))
        affected &= ~collapsed
    if shared_uv and len(layers) == 1 and layers[0].get("projection") and layers[0]["projection"].get("type", "plane") == "plane":
        layer = layers[0]
        affected, solids = plain_decal_faces(layer, images[layer["imageHash"]], assembled, normals, affected)
        for index, (rgb, faces) in enumerate(solids.items()):
            yield dict(key=f'{part["instanceId"]}/solid-{index}', instanceId=part["instanceId"], unitId=part["unitId"],
                       surfaceRole=part["surfaceRole"], componentId=part["componentId"], triangles=faces,
                       refs=refs[faces].tolist(), base=np.asarray(rgb, dtype=np.float32),
                       parameters=np.array([layer.get("metalness", .2), layer.get("roughness", .65), 1., 1.]),
                       emission=np.zeros((1, 1, 3), dtype=np.float32))
    # Single, body-mounted or magazine samples can have a nonzero surface with
    # zero texture area. Do not project onto multiple instanced copies or
    # the one-material emitter. Those still share the authored UV layout.
    body_sample = (native_unit is not None and not for_preview and not position_decal and not charts
                   and (part.get("variantId") == "body" or single_magazine_sample(part)) and part["role"] == "ammo"
                   and len(part.get("ammoInstances", ())) == 1 and shared_decal_uvs(layers))
    # A flat panel can have zero-area UV triangles on just one LOD. Repair
    # only its actual static hits with the stock position chart. Do not
    # broaden this to unrelated artwork, old asset locks or masked-out faces.
    repair_all = (shared_uv and repair_collapsed_uv) or body_sample
    repair_panels = (native_unit is not None and native_motion and not for_preview and not position_decal
                     and not native_light_uv and not emitter and part["role"] != "ammo"
                     and core.locked_pack_hash(project) == core.STOCK_155 and native_root == core.BUILTIN
                     and shared_decal_uvs(layers))
    repair_masks = [masks[layer["layerId"]] for layer in layers if layer.get("imageHash")
                    and (repair_all or (repair_panels and layer.get("coverageMode") == "faces"))]
    if repair_masks:
        image_faces = np.logical_or.reduce(repair_masks)
        needs_chart = affected & image_faces & collapsed_uv_faces(uvs, positions)
        if needs_chart.any():
            yield from surfaces(part, project, size, cancel, masks={k: mask & needs_chart for k, mask in masks.items()},
                                native_motion=native_motion, geometry=(positions, uvs, refs), native_unit=native_unit,
                                position_decal=True)
            affected &= ~needs_chart
    overlap_coords = positions
    overlap_tolerance = .001
    if shared_uv and len(layers) == 1 and layers[0].get("projection") and affected.any():
        layer = layers[0]
        projection = layer["projection"]
        if projection.get("type", "plane") == "plane":
            depth = (assembled[affected] - projection["origin"]) @ np.asarray(projection["normal"])
            back, front = plane_depth_range(projection)
            if depth.min() >= back and depth.max() <= front:
                # Coplanar artwork with the same source-image coordinates is
                # identical even if its two receiving surfaces differ in depth.
                mapped, _ = projection_coordinates(assembled.reshape(-1, 3), np.repeat(normals, 3, axis=0), layer)
                h, w = images[layer["imageHash"]].shape[:2]
                overlap_coords = (mapped.reshape(-1, 3, 2) * (w, h)).astype(np.float32)
                overlap_tolerance = .25
    partition_uv = any(layer.get("imageHash") or layer.get("coverageMode") == "quads" or has_stamps(layer) or
                       (is_animated(layer) if native_motion else layer.get("emission", {}).get("mode") == "flow") for layer in layers)
    grouped = defaultdict(list)
    material_at = {}
    if shared_uv:
        for entry in part["materialGroups"]:
            key = (entry["material"], entry.get("previewMaterial", entry["material"]))
            for triangle in range(entry["start"] // 3, (entry["start"] + entry["count"]) // 3):
                material_at[triangle] = key
    for index, side in enumerate(sides):
        if not affected[index]:
            continue
        partition_side = int(side) if charts or (partition_uv and not native_light_uv and part["componentId"] != "ammo") else 0
        if native_light_uv:
            # Wrapped/mirrored islands in different integer cells can touch
            # only in a filtered mip, even when their texel centres are disjoint.
            partition_side = tuple(map(int, np.floor(uvs[index].mean(0))))
        mesh, group = map(int, refs[index, :2])
        key = (*material_at[index], 0) if shared_uv else (mesh, group, partition_side)
        grouped[key].append(index)
    if pack_sides and not shared_uv and not charts:
        grouped = pack_decal_groups(grouped, uvs)
    for (mesh, group, side), indices in grouped.items():
        cancel()
        bins = []
        probe_size = 512 if native_light_uv else min(size, 256 if charts else 192)
        for serial, triangle in enumerate(indices):
            if serial % 128 == 0:
                cancel()
            chosen = None
            if charts:
                chart = charts[mesh, side // 2]
                depth = raw_positions[triangle, :, side // 2] * min(chart[2:4])
                pixels = chart_footprint(bake_uvs[triangle], depth, probe_size)
            else:
                footprint = triangle_pixels(uvs[triangle], probe_size, native_light_uv) if partition_uv and not emitter else []
                pixels = [(x, y, barycentric @ overlap_coords[triangle]) for x, y, barycentric in footprint]
            for candidate in bins:
                conflict = False
                for x, y, sample in pixels:
                    old = candidate["occupancy"][y, x]
                    if charts:
                        # Compare depths at the same UV, including subtexel and grazing faces.
                        overlaps = np.any(np.abs(old - sample) > 1e-5)
                    else:
                        overlaps = np.any(np.linalg.norm(old - sample, axis=1) > overlap_tolerance)
                    if overlaps:
                        conflict = True
                        break
                if not conflict:
                    chosen = candidate
                    break
            if chosen is None:
                shape = (probe_size, probe_size) if charts else (probe_size, probe_size, overlap_coords.shape[-1])
                chosen = dict(triangles=[], occupancy=np.full(shape, np.nan, dtype=np.float32))
                bins.append(chosen)
            chosen["triangles"].append(triangle)
            for x, y, sample in pixels:
                chosen["occupancy"][y, x] = sample
        # Coincident UVs with different face restrictions cannot share paint,
        # even for a uniform fill underneath or a transparent animation frame.
        panel_masks = [masks[layer["layerId"]] for layer in layers if layer.get("coverageMode") == "faces"]
        if panel_masks:
            separated = []
            for partition in bins:
                by_mask = defaultdict(list)
                for triangle in partition["triangles"]:
                    by_mask[tuple(mask[triangle] for mask in panel_masks)].append(triangle)
                separated.extend(dict(triangles=rows) for rows in by_mask.values())
            bins = separated
        # UV compatibility alone does not imply a common playback timeline.
        # Split after occupancy testing so additional clocks never multiply
        # the large per-bin position buffers. A casing has only one draw slot.
        if flipbook and not emitter:
            clips = [layer for layer in layers if layer.get("animation") and layer.get("opacity", 1) > 0]
            bins = list(animation_bins(bins, clips, masks))
            chosen = candidate = old = None
        for bin_index, partition in enumerate(bins):
            cancel()
            surface_layers = [layer for layer in layers if np.any(masks[layer['layerId']][partition['triangles']])]
            if flipbook and any(layer.get("animation") for layer in surface_layers):
                key = "/".join((part["instanceId"],str(mesh),str(group),str(side),str(bin_index)))
                metadata = dict(key=key, instanceId=part["instanceId"], unitId=part["unitId"],
                                componentId=part["componentId"], surfaceRole=part["surfaceRole"], artwork=True,
                                triangles=partition["triangles"], refs=refs[partition["triangles"]].tolist())
                yield from flipbook_bake.surface(metadata,part,surface_layers,masks,images,assembled,normals,
                                                 uvs,prepared_brushes,native_root,cancel,focus=True,frame_cache=frame_cache)
                continue
            animated_layers = [(layer["layerId"], layer["emission"]) for layer in surface_layers if native_motion and is_animated(layer)]
            animated_slots = {identity: i + 1 for i, (identity, _) in enumerate(animated_layers)}
            surface_partitioned = any(layer.get("imageHash") or layer.get("coverageMode") == "quads" or has_stamps(layer) or
                                      layer.get("emission", {}).get("mode") == "flow" for layer in surface_layers) or bool(animated_layers)
            surface_opaque = any(layer['kind'] in ('fill','brush') and layer.get('coverageMode') != 'quads' and layer.get('opacity',1) == 1 for layer in surface_layers)
            surface_nonuniform = surface_partitioned or (has_native and not surface_opaque)
            artwork = any(layer.get("imageHash") for layer in surface_layers)
            projected_light = bool(charts) or native_motion and any(
                (layer.get("imageHash") or has_stamps(layer)) and (layer["kind"] == "emission" or layer.get("emission", {}).get("enabled"))
                for layer in surface_layers)
            optic_decal = part["role"] == "optic" and artwork and (shared_uv or for_preview)
            preserve_edges = projected_light or streamed_artwork or brush_export or native_light_uv or optic_decal
            surface_size = size if artwork else min(size, 512)
            if projected_light or brush_export or native_light_uv:
                surface_size = max(surface_size, 1024)
            light_side = 512
            if projected_light and native_light_uv:
                light_side = light_resolution(np.asarray(partition["triangles"]), assembled, bake_uvs,
                                              surface_layers, masks, prepared_brushes)
                surface_size = max(surface_size, light_side)
            plain_artwork = native_light_uv and artwork and not projected_light and not any(
                has_stamps(layer) or is_animated(layer) for layer in surface_layers)
            if plain_artwork:
                # Repeated small islands on a lit component may only contain
                # the background decal. Size these using the decal footprint.
                surface_size = decal_resolution(part, native_root, np.asarray(partition["triangles"]), assembled,
                                                bake_uvs, normals, surface_layers, masks, images, surface_size)
            if pack_sides and artwork:
                surface_size = decal_resolution(part, native_root, np.asarray(partition["triangles"]), assembled,
                                                bake_uvs, normals, surface_layers, masks, images, surface_size)
            key = "/".join((part["instanceId"], str(mesh), str(group), str(side), str(bin_index)))
            metadata = dict(key=key, instanceId=part["instanceId"], unitId=part["unitId"], componentId=part["componentId"],
                            surfaceRole=part["surfaceRole"], artwork=artwork,
                            triangles=partition["triangles"],
                            refs=refs[partition["triangles"]].tolist())
            if brush_export:
                metadata["brushPaint"] = True
            if native_light_uv:
                metadata["nativeBrushUV"] = True
                metadata["lightResidentSize"] = light_side
            face_uvs = bake_uvs[partition["triangles"]]
            if position_decal:
                metadata["positionDecal"] = True
                metadata["lightChart"] = charts[mesh, side // 2]
            elif charts:
                metadata["lightChart"], face_uvs, surface_size = crop_chart(charts[mesh, side // 2], face_uvs, surface_size)
            if not surface_nonuniform:
                triangle = partition["triangles"][0]
                values = evaluate(assembled[triangle].mean(0)[None], normals[triangle][None],
                                  np.array([[1 / 3] * 3]), triangle, part, surface_layers, images, seconds=seconds,
                                  stock_uv=uvs[triangle].mean(0)[None],
                                  prepared_brushes=prepared_brushes)
                uniform = (np.broadcast_to(value[0].astype(np.float32),
                                           (surface_size, surface_size, value.shape[-1])) for value in values)
                base, emission, parameters = uniform
                yield dict(**metadata, base=base, emission=emission, parameters=parameters)
                continue
            glass = part["surfaceRole"] == "glass"
            base = np.tile(color("#56627f" if glass else "#656b78"), (surface_size, surface_size, 1))
            emission = np.zeros_like(base)
            animated = [np.zeros((surface_size, surface_size, 4), dtype=np.float32) for _ in animated_layers]
            parameters = np.tile(np.asarray([.05, .13, 1, 1] if glass else [.2, .65, 1, 1], dtype=np.float32), (surface_size, surface_size, 1))
            painted = np.zeros((surface_size, surface_size), dtype=bool)
            interior = np.zeros_like(painted)
            decal_ink = np.zeros_like(painted) if (streamed_artwork and artwork) or plain_artwork else None
            alpha_map = np.zeros(painted.shape, np.float32) if shared_uv and len(layers) == 1 else None
            track_color = preserve_edges and any(layer["kind"] != "emission" for layer in surface_layers)
            untouched = set(partition["triangles"]) if preserve_edges and not emitter else set()
            spot_colors = defaultdict(list)
            for serial, triangle in enumerate(partition["triangles"]):
                if serial % 128 == 0:
                    cancel()
                triangle_layers = [layer for layer in surface_layers if masks[layer["layerId"]][triangle]]
                sampled = False
                for x, y, barycentric, inside in triangle_pixels(face_uvs[serial], surface_size, preserve_edges, coverage=True):
                    if preserve_edges and not inside.all():
                        keep = inside | ~interior[y, x]
                        x, y, barycentric, inside = x[keep], y[keep], barycentric[keep], inside[keep]
                        if not x.size:
                            continue
                    sampled = True
                    points = barycentric @ assembled[triangle]
                    stock_uv = barycentric @ uvs[triangle] if not surface_opaque or has_background else None
                    original = None if surface_opaque else original_values(part, triangle, stock_uv, native_root)
                    record_color = decal_ink is not None or (track_color and triangle in untouched)
                    color_coverage = np.zeros(len(points), dtype=bool) if record_color else None
                    alpha = np.zeros(len(points), np.float32) if alpha_map is not None else None
                    rgb, light, values = evaluate(points, np.tile(normals[triangle], (len(points), 1)), barycentric,
                                                   triangle, part, triangle_layers, images, seconds=seconds, original=original,
                                                   animated_slots=animated_slots, prepared_brushes=prepared_brushes,
                                                   color_coverage=color_coverage, decal_alpha=alpha, stock_uv=stock_uv)
                    if alpha_map is not None:
                        alpha_map[y, x] = alpha
                    if triangle in untouched and (np.any(light > 0) or color_coverage is not None and color_coverage.any()):
                        untouched.remove(triangle)
                    if decal_ink is not None:
                        decal_ink[y, x] = color_coverage
                    base[y, x], parameters[y, x] = rgb, values
                    emission[y, x] = light[0] if animated else light
                    for channel, (_, settings), radiance in zip(animated, animated_layers, light[1:] if animated else (), strict=True):
                        channel[y, x, :3] = radiance
                        if settings["mode"] == "flow":
                            channel[y, x, 3] = flow_position(settings, points)
                    painted[y, x] = True
                    interior[y[inside], x[inside]] = True
                if optic_decal and not sampled:
                    # A collapsed UV or a sliver entirely sharing other faces'
                    # texels would otherwise revert to the original housing.
                    hit = np.zeros(1, bool)
                    center = assembled[triangle].mean(0)[None]
                    original = original_values(part, triangle, uvs[triangle].mean(0)[None], native_root)
                    values = evaluate(center, normals[triangle][None], np.full((1, 3), 1/3), triangle, part,
                                      triangle_layers, images, seconds=seconds, original=original,
                                      stock_uv=uvs[triangle].mean(0)[None],
                                      prepared_brushes=prepared_brushes, color_coverage=hit)
                    if hit[0] or values[1].any():
                        spot_colors[tuple(tuple(row[0]) for row in values)].append(triangle)
            if spot_colors:
                separate = {i for faces in spot_colors.values() for i in faces}
                remaining = [i for i in partition["triangles"] if i not in separate]
                for index, (colors, faces) in enumerate(spot_colors.items()):
                    rgb, light, params = (np.asarray(value, dtype=np.float32) for value in colors)
                    yield dict(**dict(metadata, key=f"{key}/point-{index}", triangles=faces, refs=refs[faces].tolist()),
                               base=rgb[None, None] if for_preview else rgb, emission=light[None, None],
                               parameters=params[None, None] if for_preview else params)
                if not remaining:
                    continue
                untouched -= separate
                metadata.update(triangles=remaining, refs=refs[remaining].tolist())
            if decal_ink is not None:
                metadata["artworkSamples"] = decal_samples(decal_ink, painted)
                metadata["sharedDecal"] = shared_uv or position_decal
                if shared_uv:
                    # Only the colour texture on a painted turn may need an
                    # extra resident mip. Flat layers keep the existing budget.
                    for layer in surface_layers:
                        projection = layer.get("projection", {})
                        if projection.get("type") != "surface":
                            continue
                        faces = [i for i in metadata["triangles"]
                                 if i not in untouched and masks[layer["layerId"]][i]]
                        if faces and np.any(normals[faces] @ np.asarray(projection["normal"]) < .9):
                            metadata["foldedArtwork"] = True
                            break
            margin = max(4, surface_size // 64) if shared_uv else max(4, surface_size // 256) if charts else 4
            if brush_export or native_light_uv:
                # Guard against both block compression and the mip filter footprint.
                margin = max(margin, surface_size // 64)
            padding = [base, emission, parameters, *animated]
            if alpha_map is not None:
                padding.append(alpha_map)
            extend_texels(painted, padding, margin)
            if alpha_map is not None:
                parameters = stock_decal_parameters(native_root / "preview" / (group + "_mra.png"),
                                                    alpha_map, layers[0], metadata["artworkSamples"], parameters, painted)
            output = [(identity, settings, pixels) for (identity, settings), pixels in zip(animated_layers, animated, strict=True)
                      if np.any(pixels[..., :3] > 0)]
            if emitter and untouched and len(untouched) != len(partition["triangles"]):
                untouched.clear()
            yield dict(**metadata, base=base.astype(np.float32, copy=False), emission=emission.astype(np.float32, copy=False),
                       parameters=parameters.astype(np.float32, copy=False), animated=output, untouchedTriangles=untouched)


def extend_texels(painted, channels, margin=4):
    """Extend island edges far enough for the coarsest sampled mip."""
    rows = np.flatnonzero(painted.any(axis=1))
    if not len(rows):
        return
    columns = np.flatnonzero(painted.any(axis=0))
    window = (slice(max(0, rows[0] - margin), rows[-1] + margin + 1),
              slice(max(0, columns[0] - margin), columns[-1] + margin + 1))
    painted = painted[window]
    channels = [channel[window] for channel in channels]
    for _ in range(margin):
        border = np.zeros_like(painted)
        for axis, shift in ((0, -1), (0, 1), (1, -1), (1, 1)):
            shifted = np.zeros_like(painted)
            if axis == 0:
                if shift == 1:
                    shifted[1:, :] = painted[:-1, :]
                else:
                    shifted[:-1, :] = painted[1:, :]
            elif shift == 1:
                shifted[:, 1:] = painted[:, :-1]
            else:
                shifted[:, :-1] = painted[:, 1:]
            neighbor = shifted & ~painted & ~border
            rows, columns = np.nonzero(neighbor)
            source = (rows - shift, columns) if axis == 0 else (rows, columns - shift)
            for channel in channels:
                channel[rows, columns] = channel[source]
            border |= neighbor
        painted |= border


def png_bytes(pixels, display=True):
    values = srgb(pixels) if display else pixels
    image = Image.fromarray(np.rint(np.clip(values, 0, 1) * 255).astype(np.uint8))
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


def preview(project):
    data = core.assembly(project)
    key_data = dict(weapons=project["weapons"], links=project.get("links", []), layers=core.paint_layers(project),
                    active=project["activeWeaponId"], assetLocks=project["assetLocks"], baker=10)
    signature = hashlib.sha256(core.json_bytes(key_data)).hexdigest()
    folder = core.DATA / "cache/preview" / signature
    manifest = folder / "manifest.json"
    if manifest.is_file():
        try:
            info = json.loads(manifest.read_text(encoding="utf-8"))
            if all((folder / name).is_file() and core.file_hash(folder / name) == expected for name, expected in info["hashes"].items()):
                return info
        except (OSError, ValueError, KeyError, TypeError):
            pass
    folder.mkdir(parents=True, exist_ok=True)
    descriptions = []
    hashes = {}
    for part in data["parts"]:
        if not part["active"]:
            continue
        for surface in surfaces(part, project, 256, for_preview=True):
            identity = hashlib.sha256(surface["key"].encode()).hexdigest()[:16]
            files = {}
            peak = float(surface["emission"].max())
            for channel, pixels, display in (("base", surface["base"], True), ("emission", surface["emission"] / max(peak, 1), False), ("parameters", surface["parameters"], False)):
                name = identity + "_" + channel + ".png"
                raw = png_bytes(pixels, display)
                core.atomic_write(folder / name, raw)
                hashes[name] = hashlib.sha256(raw).hexdigest()
                files[channel] = "/cache/preview/" + signature + "/" + name
            descriptions.append(dict(instanceId=part["instanceId"], triangles=surface["triangles"], files=files,
                                     emissionScale=max(peak, 1), surfaceRole=surface["surfaceRole"]))
    result = dict(signature=signature, surfaces=descriptions, hashes=hashes)
    core.atomic_write(manifest, core.json_bytes(result))
    return result
