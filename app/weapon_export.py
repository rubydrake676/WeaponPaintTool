"""Native geometry-preserving output and verified manager-compatible packages."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import copy
import gzip
import hashlib
import io
from itertools import count
import json
import math
import os
import shutil
import struct
import subprocess
import time
import zipfile
import zlib

from PIL import Image
from compute_runtime import np
from archive_layout import validate_archive
from block_encoder import encode_mip, prepare_mip, pack_range, block_total
from weapon_assets import hash64, thin, bones, read_group, group_indices, optical_guard
import native_writer as native
import native_motion as motion
import native_optics
import native_highpower as highpower
import native_shader
import casing_effects
import studio_core as core
import weapon_baker as baker
import flipbook_bake
import flipbook_detail
import native_flipbook

UNIT = 0xe0a48d0be9a7453f
MATERIAL = 0xeac0b497876adedf
TEXTURE = 0xcd4238c6a0c69e32
PATCH = "9ba626afa44a3aa3.patch_0"

WORKERS = max(1, int(os.environ.get("HD2_EXPORT_WORKERS", "0")) or min(16, os.cpu_count() or 4))
CHUNK_BLOCKS = 16384
POOL = None

# Export quality tiers. The shared projected-decal atlas is what caps in-game
# texel density on meshes whose native UV islands are tiny, so the tier sets
# the atlas edge; higher tiers also switch the colour/MRA textures to native
# BC7 and keep every mip instead of compacting the artwork mips.
QUALITY_TIERS = {
    "2k": dict(atlas=2048, bc7=False, keep_mips=False,
               label="标准 2K（BC1 压缩，兼容）"),
    "4k": dict(atlas=4096, bc7=True, keep_mips=True,
               label="高 4K（BC7，推荐）"),
    "8k": dict(atlas=8192, bc7=True, keep_mips=True,
               label="极高 8K（BC7，实验，需要大内存）"),
}
QUALITY_DEFAULT = "4k"


def normalize_quality(quality, original_quality=False):
    """Map the legacy originalQuality flag and the new tier onto one value."""
    if quality is None:
        return QUALITY_DEFAULT if original_quality else "2k"
    if not isinstance(quality, str) or quality not in QUALITY_TIERS:
        raise ValueError("导出画质设置无效，请重新打开导出窗口")
    return quality


def atlas_edge(quality):
    return QUALITY_TIERS[quality]["atlas"]


def worker_pool():
    global POOL
    if POOL is None:
        POOL = ThreadPoolExecutor(max_workers=WORKERS, thread_name_prefix="texture")
    return POOL


def array_digest(array):
    """按缓冲协议直接哈希，避免 tobytes 复制整张贴图。"""
    return hashlib.sha256(np.ascontiguousarray(array, dtype="<f4")).hexdigest()


def channel_planes(source):
    """通道拆成连续平面；PIL 对非连续视图会整块复制，先拆开可省下每个 MIP 的重复拷贝。"""
    return [np.ascontiguousarray(source[:, :, channel]) for channel in range(4)]


def build_mip(planes, size):
    return np.clip(np.stack([np.asarray(Image.fromarray(plane).resize(size, Image.Resampling.LANCZOS)) for plane in planes],
                            axis=2), 0, 1)


def emission_mips(pixels, count):
    """Area-average radiance; only lit samples contribute to the sweep position."""
    levels = [pixels]
    for mip in range(1, count):
        previous = levels[-1]
        height, width = previous.shape[:2]
        samples = [previous[y::2 if height > 1 else 1, x::2 if width > 1 else 1]
                   for y in range(min(height, 2)) for x in range(min(width, 2))]
        output = samples[0].copy()
        weights = samples[0][..., :3].max(axis=2)
        weighted_position = samples[0][..., 3] * weights
        for sample in samples[1:]:
            intensity = sample[..., :3].max(axis=2)
            weights += intensity
            weighted_position += sample[..., 3] * intensity
            output += sample
        output /= len(samples)
        np.divide(weighted_position, weights, out=output[..., 3], where=weights > 0)
        levels.append(output)
    return levels


def artwork_resident_size(size):
    return 512 if size >= 1024 else 256


def residency_limit(side, minimum):
    return max(0, (side // minimum).bit_length() - 1)


def mip_layout(width, height, count, fmt):
    block_bytes = 8 if fmt in (71, 72, 80) else 16
    dimensions = [(max(1, width >> mip), max(1, height >> mip)) for mip in range(count)]
    return [(w, h, ((w + 3) // 4) * ((h + 3) // 4) * block_bytes) for w, h in dimensions]


def sampled_mip(dds, layout, level, samples):
    width, height, length = layout[level]
    start = 148 + sum(size for _, _, size in layout[:level])
    header = bytearray(dds[:148])
    struct.pack_into("<III", header, 12, height, width, length)
    struct.pack_into("<I", header, 28, 1)
    with Image.open(io.BytesIO(header + dds[start:start + length])) as image:
        return baker.sample_pixels(np.asarray(image.convert("RGBA")), samples)


def compact_artwork_mips(dds, layout, samples, minimum, material_data):
    """Discard a top mip only if both the ink and its surroundings retain their decoded values."""
    if len(samples) == 0:
        return 0
    reference = sampled_mip(dds, layout, 0, samples)
    last = 0
    for level, (w, h, _) in enumerate(layout[1:], 1):
        if min(w, h) < minimum:
            break
        error = np.max(np.abs(sampled_mip(dds, layout, level, samples) - reference), axis=1)
        if np.quantile(error, .95) > (12 if material_data else 8) or error.max() > (30 if material_data else 24):
            break
        last = level
    return last


def texture_header(main, layout, fmt, streamed):
    header = bytearray(main)
    w, h, length = layout[0]
    struct.pack_into("<I", header, 8, streamed)
    struct.pack_into("<II", header, 204, h, w)
    struct.pack_into("<I", header, 212, length)
    struct.pack_into("<I", header, 220, len(layout))
    struct.pack_into("<I", header, 320, fmt)
    header[12:192] = bytes(180)
    offset, remaining = 0, sum(size for _, _, size in layout)
    for mip, (w, h, length) in enumerate(layout):
        struct.pack_into("<IIHH", header, 12 + mip * 12, offset, remaining, w, h)
        offset += length
        remaining -= length
    return bytes(header)


def decal_resident_mip(dds, layout, stock_level, samples):
    """Choose the coarsest usable color mip up to the previous artwork quality."""
    width, height, _ = layout[0]
    detail_level = min(stock_level, residency_limit(min(width, height), artwork_resident_size(min(width, height))))
    chosen = stock_level
    if stock_level > detail_level and len(samples):
        reference = sampled_mip(dds, layout, detail_level, samples)
        for chosen in range(stock_level, detail_level-1, -1):
            error = np.max(np.abs(sampled_mip(dds, layout, chosen, samples) - reference), axis=1)
            if np.quantile(error, .95) <= 20 and error.max() <= 48:
                break
    return chosen


def encode_mips(mips, fmt, artwork=False):
    prepared = [prepare_mip(values, fmt) for values in mips]
    tasks = []
    for mip, values in enumerate(mips):
        total = block_total(values)
        split = max(1, min(WORKERS, -(-total // CHUNK_BLOCKS)))
        step = -(-total // split)
        for start in range(0, total, step):
            tasks.append((mip, start, min(start + step, total)))
    parts = worker_pool().map(lambda task: pack_range(prepared[task[0]], fmt, task[1], task[2], artwork), tasks)
    joined = [[] for _ in mips]
    for task, part in zip(tasks, parts, strict=True):
        joined[task[0]].append(part)
    return [b"".join(chunks) for chunks in joined]


def dds_rgba8(pixels):
    """Uncompressed RGBA8 DDS for handing one mip to the BC7 encoder."""
    data = (np.clip(pixels, 0, 1) * 255 + 0.5).astype(np.uint8)
    height, width = data.shape[:2]
    header = bytearray(148)
    header[0:4] = b"DDS "
    struct.pack_into("<7I", header, 4, 124, 0x81007, height, width, width * 4, 0, 1)
    struct.pack_into("<II4sIIIII", header, 76, 32, 4, b"DX10", 0, 0, 0, 0, 0)
    struct.pack_into("<I", header, 108, 0x1000)
    struct.pack_into("<IIIII", header, 128, 28, 3, 0, 1, 0)
    return bytes(header) + data.tobytes()


def encode_bc7_mips(mips):
    """Encode every mip as BC7 with the bundled DirectXTex converter."""
    import tempfile
    folder = Path(tempfile.mkdtemp(prefix="bc7-", dir=str(core.DATA / "tmp")))
    source_folder = folder / "src"
    source_folder.mkdir()
    texconv = core.APP / "engine/texconv.exe"
    try:
        buffers = []
        for level, values in enumerate(mips):
            source = source_folder / f"mip{level}.dds"
            source.write_bytes(dds_rgba8(values))
            process = subprocess.run([str(texconv), "-f", "BC7_UNORM", "-m", "1", "-y", "-dx10",
                                      "-o", str(folder), str(source)], capture_output=True,
                                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), timeout=120)
            target = folder / f"mip{level}.dds"
            if process.returncode or not target.is_file():
                raise ValueError("BC7 纹理编码失败: " + process.stderr.decode("utf-8", "replace")[-400:])
            buffers.append(target.read_bytes()[148:])
            target.unlink(missing_ok=True)
        return buffers
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def reprojects_part(part, layers):
    return (baker.spatial_light(layers) or
            ((part["componentId"] != "ammo" or baker.single_magazine_sample(part)) and baker.projected_artwork(layers)) or
            (baker.supports_projection(layers) and any("_linkedFaces" in layer for layer in layers)))


def clip_groups(project, part, layers, clips, units):
    """Check the same per-face timelines used by the native writer, including distant LODs."""
    if len(clips) == 1 or part.get("ejectedCasing"):
        yield clips
        return
    unit_id = part["unitId"]
    role = part["componentId"]
    positions, _, refs = baker.part_arrays(part, project)
    if unit_id not in units:
        path = core.pack_for(project) / "native/unit" / (unit_id[2:] + ".unit.main")
        main = path.read_bytes()
        gpu = path.with_suffix(".gpu")
        parsed = native.parse(main, gpu.read_bytes() if gpu.is_file() else b"")
        descriptor = core.model(unit_id, project)
        skeleton = bones(main, {})
        units[unit_id] = (parsed, skeleton, descriptor["coverage"], protected_optics(parsed, descriptor, skeleton))
    parsed, skeleton, coverage, guards = units[unit_id]
    if reprojects_part(part, layers):
        rows = [(positions, refs)]
        for row in coverage:
            mesh, group = row["mesh"], row["group"]
            if role not in row["roles"]:
                continue
            selected = np.asarray(row["roles"]) == role
            present = refs[(refs[:, 0] == mesh) & (refs[:, 1] == group), 2]
            selected[present] = False
            indices = np.flatnonzero(selected)
            if len(indices):
                xyz = read_group(parsed, parsed["meshes"][mesh], group, skeleton, skin_names=False)[0]
                rows.append((xyz[indices], np.column_stack((np.full_like(indices, mesh),
                                                          np.full_like(indices, group), indices))))
        positions, refs = (np.concatenate(column) for column in zip(*rows))
    baker.bind_geometry(clips, refs)
    masks = baker.paint_masks(part, positions, clips, refs=refs)
    available = np.flatnonzero(~baker.protected_refs(refs, guards))
    by_id = {layer["layerId"]: layer for layer in clips}
    for ids, faces in baker.animation_groups(clips, masks, available).items():
        if ids and len(faces):
            yield [by_id[key] for key in ids]


def export_plan(project, scope="current", excluded_shared_units=(), repair_collapsed_uv=False, original_quality=False,
                quality=None):
    core.validate_project(project)
    if not isinstance(repair_collapsed_uv, bool):
        raise ValueError("贴花 UV 修复设置无效，请重新打开导出窗口")
    if not isinstance(original_quality, bool):
        raise ValueError("原画质导出设置无效，请重新打开导出窗口")
    quality = normalize_quality(quality, original_quality)
    original_quality = quality != "2k"
    if scope != "current":
        raise ValueError("导出范围为当前武器")
    weapon_id = project["activeWeaponId"]
    weapons = core.project_weapons(project)
    assembly = core.assembly(project, weapon_id)
    active_parts = [part for part in assembly["parts"] if part["active"] and not part.get("paintSourceId")]
    layers_by_part = {part["instanceId"]: baker.layers_for(part, project, native_lods=True) for part in active_parts}
    # A stock copy at the same resource ID can override another weapon's painted
    # attachment. Only emit changed Units. Keep all instances of those Units for
    # the existing linked-assembly conflict and material checks.
    edited_units = {part["exportUnitId"] for part in active_parts
                    if part["exportUnitId"] != part["unitId"] or layers_by_part[part["instanceId"]]}
    removed = assembly["removedAttachments"]
    labels = defaultdict(list)
    for part in active_parts:
        if layers_by_part[part["instanceId"]] or part["exportUnitId"] != part["unitId"]:
            labels[part["exportUnitId"]].append(part["label"])
    shared = []
    for identity in sorted(edited_units | {item["exportUnitId"] for item in removed}):
        hosts = core.shared_impact([identity], project)
        if len(hosts) > 1:
            label = "、".join(dict.fromkeys(labels[identity])) or "移除的配件"
            shared.append(dict(unitId=identity, label=label, weapons=hosts))
    if not isinstance(excluded_shared_units, (list, tuple)) or any(not isinstance(i, str) for i in excluded_shared_units):
        raise ValueError("共享部件选择无效，请重新打开导出窗口")
    excluded = set(excluded_shared_units)
    if not excluded.issubset(row["unitId"] for row in shared):
        raise ValueError("可省略的共享部件已变化，请重新打开导出窗口")
    edited_units -= excluded
    changed = [part for part in active_parts if part["exportUnitId"] in edited_units]
    can_repair = any(part["componentId"] != "ammo" and baker.shared_decal_uvs(layers_by_part[part["instanceId"]])
                     and any(layer.get("projection") for layer in layers_by_part[part["instanceId"]])
                     for part in changed)
    repair_collapsed_uv = can_repair and repair_collapsed_uv
    removed = [item for item in removed if item["exportUnitId"] not in excluded]
    issues = []
    removed_units = {item["exportUnitId"] for item in removed}
    if removed_units.intersection(part["exportUnitId"] for part in active_parts):
        issues.append(dict(code="shared_attachment_removal", message="同一原生配件在当前装配中同时被保留和移除，请复核关联装备的配件选择。"))
    issues.extend(dict(code="migration_pending", layerId=layer["layerId"], message="此图层有待复核的资产迁移映射，请在选面后重新绑定图层范围")
                  for layer in core.paint_layers(project) if layer.get("migrationPending") and any(baker.layer_applies(layer, part) for part in active_parts))
    output_units = edited_units | removed_units
    ammo_targets = [dict(hostWeaponId=p["hostEntityId"], unitId=p["exportUnitId"],
                         source=p.get("ammoSyncSourceId", p["instanceId"]),
                         location="effect" if p.get("ejectedCasing") else
                                  "body" if p["variantId"] == "body" else "attachment")
                    for p in changed if p["role"] == "ammo" and layers_by_part[p["instanceId"]]]
    casing_units = {part["exportUnitId"] for part in changed if part.get("ejectedCasing")}
    effects = [dict(hostWeaponId=identity, **row) for identity in assembly["linkedWeaponIds"]
                      for row in core.casing_index(core.pack_for(project))["weapons"].get(identity, ())
                      if row["unitId"] in casing_units]
    if any("particleMaterialId" not in row or not
           (core.pack_for(project) / "native/particles" / (row["particleId"][2:] + ".particles.main")).is_file()
           for row in effects):
        issues.append(dict(code="missing_casing_effect", message="工程缺少抛壳特效，请在「工程 → 资产」中迁移并另存后再导出弹药涂装。"))
    selected_attachments = []
    for identity in assembly["linkedWeaponIds"]:
        host = weapons[identity]
        selected = assembly["states"][identity]["accessories"]
        for item in host["attachments"] + host["magazines"]:
            if item["variantId"] == selected.get(item["role"]) and not item.get("unavailable"):
                selected_attachments.append(dict(hostWeaponId=identity, role=item["role"], label=item["label"],
                                                 nativeSettingId=item.get("nativeSettingId"),
                                                 unitId=item.get("exportUnitId")))
    impacts = core.shared_impact(output_units, project)
    animated = {}
    layouts = []
    clip_units = {}
    for part in changed:
        local = layers_by_part[part["instanceId"]]
        clips = [layer for layer in local if layer.get("animation") and layer.get("opacity",1) > 0]
        if clips:
            animated.update((layer["layerId"], "flipbook") for layer in clips)
            for group in clip_groups(project, part, local, clips, clip_units):
                try:
                    recipe, frames = flipbook_bake.atlas_timeline(group)
                    layouts.append(dict(instanceId=part["instanceId"],layers=sorted(frames[0]),columns=recipe[1],
                                        rows=recipe[2],cells=len(frames),steps=len(recipe[5]),detail=flipbook_bake.quality(group),
                                        durationMs=sum(recipe[5])/recipe[3],introMs=native_flipbook.intro_ticks(recipe)/recipe[3]))
                except ValueError as exc:
                    names = "、".join(layer.get("name") or layer["layerId"] for layer in group)
                    issues.append(dict(code="flipbook_timing", instanceId=part["instanceId"],
                                       layers=[layer["layerId"] for layer in group],
                                       message=f'{part["label"]}（{names}）{exc}'))
        for layer in layers_by_part[part["instanceId"]]:
            source = layer.get("coverageSources", {}).get(part["instanceId"])
            if source and source["unitId"] != part["unitId"]:
                issues.append(dict(code="ammo_surface_mapping", layerId=layer["layerId"], message="此弹药设计的选面来自另一原生模板，请复核并重新绑定当前选面"))
            emission = layer.get("emission", {})
            if not emission.get("enabled") and layer["kind"] != "emission":
                continue
            mode = emission.get("mode")
            if mode in motion.ANIMATED:
                animated.setdefault(layer["layerId"], mode)
    if animated or repair_collapsed_uv:
        folder = core.pack_for(project) / "native/material"
        resources = [f"{motion.SURFACE_PARENT:016x}.material.{part}" for part in ("main", "gpu")]
        if repair_collapsed_uv or "flipbook" in animated.values():
            resources.append(f"{motion.EMISSION_TEMPLATE:016x}.material.main")
        if not all((folder / name).is_file() for name in resources):
            message = "此工程的资产包缺少位置投影材质，可取消退化 UV 修复后导出" if repair_collapsed_uv else "此工程的资产包缺少可用的原生动画发光材质"
            issues.append(dict(code="native_projection_asset" if repair_collapsed_uv else "native_animation_asset", message=message))
        elif "flipbook" in animated.values() and core.file_hash(folder / resources[1]) != motion.COMPACT_SURFACE_SHA256:
            issues.append(dict(code="flipbook_build", message="动图需要匹配 27243501 的原生武器材质"))
    if not output_units:
        issues.append(dict(code="no_changes", message="当前装配没有需要导出的涂装或配件更换。"))
    signature = hashlib.sha256(core.json_bytes(dict(project=project, scope=scope, excludedSharedUnits=sorted(excluded),
                                                    repairCollapsedUV=repair_collapsed_uv,
                                                    originalQuality=original_quality, quality=quality))).hexdigest()
    return dict(scope=scope, projectRevision=project["revision"], signature=signature,
                parts=[{key: part[key] for key in ("instanceId", "unitId", "exportUnitId", "label", "role", "variantId")} for part in changed],
                weapons=[dict(weaponId=identity, label=weapons[identity]["label"]) for identity in assembly["linkedWeaponIds"]],
                outputDirectory=str(core.EXPORT_ROOT),
                nativeUnits=sorted(output_units), removedAttachments=removed, sharedImpact=impacts,
                ammoTargets=ammo_targets, ejectedCasings=effects,
                selectedAttachments=selected_attachments, sharedUnits=shared, excludedSharedUnits=sorted(excluded),
                canRepairCollapsedUV=can_repair, repairCollapsedUV=repair_collapsed_uv,
                originalQuality=original_quality, quality=quality,
                issues=issues, canExport=bool(output_units) and not issues, animatedLayers=animated, gameValidated=False,
                previewSource="离线工作台预览", assetLocks=project["assetLocks"], flipbookLayouts=layouts)


def package_name(value):
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("请输入安装包名称")
    name = value.strip()
    if name.lower().endswith(".zip"):
        name = name[:-4]
    return core.safe_name(name)


def unit_fingerprint(segments):
    digest = hashlib.sha256()
    for segment in segments:
        digest.update(struct.pack("<Q", len(segment)))
        digest.update(segment)
    return digest.hexdigest()


def previous_unit_hashes(archive, manifest, matching):
    """Read just the overlapping Unit ranges from older tool-generated packages."""
    known = dict(manifest.get("nativeUnitHashes", {}))
    missing = {int(key, 16) for key in matching if key not in known}
    if not missing:
        return known
    with archive.open(PATCH) as main:
        header = main.read(72)
        types, count = struct.unpack_from("<II", header, 4)
        table = 72 + types * 32
        if table + count * 80 > archive.getinfo(PATCH).file_size:
            raise ValueError("补丁资源表不完整")
        main.seek(table)
        rows = []
        for _ in range(count):
            row = struct.unpack("<7Q6I", main.read(80))
            if row[0] in missing and row[1] == UNIT:
                rows.append(row)
        with archive.open(PATCH + ".stream") as stream, archive.open(PATCH + ".gpu_resources") as gpu:
            for row in rows:
                segments = []
                for handle, start, size in zip((main, stream, gpu), row[2:5], row[7:10], strict=True):
                    if size:
                        handle.seek(start)
                    segment = handle.read(size)
                    if len(segment) != size:
                        raise ValueError("补丁中的模型数据不完整")
                    segments.append(segment)
                known[f"0x{row[0]:016x}"] = unit_fingerprint(segments)
    return known


def shared_conflicts(final, plan):
    labels = {row["unitId"]: row["label"] for row in plan.get("sharedUnits", ())}
    current = plan.get("nativeUnitHashes", {})
    conflicts = []
    if not labels.keys() & current.keys():
        return conflicts
    for sibling in sorted(final.parent.glob("*.zip")):
        if sibling == final:
            continue
        try:
            with zipfile.ZipFile(sibling) as archive:
                manifest = json.loads(archive.read("mod_manifest.json"))
                if manifest.get("format") != "HD2WeaponPaintMod":
                    continue
                matching = labels.keys() & current.keys() & set(manifest["nativeUnits"])
                if not matching:
                    continue
                previous = previous_unit_hashes(archive, manifest, matching)
            conflicts.extend(dict(package=sibling.name, unitId=k, label=labels[k]) for k in sorted(matching)
                             if k in previous and previous[k] != current[k])
        except (OSError, EOFError, ValueError, KeyError, TypeError, AttributeError, RuntimeError, struct.error,
                zipfile.BadZipFile, zlib.error):
            continue
    return conflicts


def material_texture_bindings(raw):
    """Texture IDs referenced by a native material's binding table."""
    nt = struct.unpack_from("<I", raw, 64)[0]
    if nt > 4096 or 136 + nt * 12 > len(raw):
        return ()
    return struct.unpack_from("<" + "Q" * nt, raw, 136 + nt * 4)


def patch_material(raw, bindings, fields):
    raw = bytearray(raw)
    nt, nv = struct.unpack_from("<I", raw, 64)[0], struct.unpack_from("<I", raw, 104)[0]
    for index in range(nt):
        key = struct.unpack_from("<I", raw, 136 + index * 4)[0]
        if key in bindings:
            struct.pack_into("<Q", raw, 136 + nt * 4 + index * 8, bindings[key])
    written = set()
    for index in range(nv):
        kind, count, key, offset, stride = struct.unpack_from("<5I", raw, 136 + nt * 12 + index * 20)
        if key in fields:
            values = fields[key]
            if len(values) != kind + 1:
                raise ValueError("原生材质参数尺寸不匹配")
            struct.pack_into("<" + "f" * len(values), raw, 136 + nt * 12 + nv * 20 + offset, *values)
            written.add(key)
    if written != set(fields):
        raise ValueError("原生材质缺少所需参数")
    return bytes(raw)


def protected_optics(parsed, descriptor, bone_list):
    """Keep original draw slots for tagged lenses and glass sharing a housing draw.

    Compute from the whole original draw, before any splits or nearest-face
    fallback. This also covers solid fills, which bypass texture baking.
    """
    coverage = descriptor["coverage"]
    guards = optical_guard(parsed, coverage)
    if not guards or not any(part["role"] == "lens" for part in descriptor["parts"]):
        return guards
    for component in descriptor["parts"]:
        if component["role"] != "optic":
            continue
        window = baker.surface_fit.optic_window(component, descriptor["parts"])
        for row in coverage:
            role = component["componentId"]
            if role not in row["roles"]:
                continue
            key = row["mesh"], row["group"]
            mesh = parsed["meshes"][key[0]]
            positions = read_group(parsed, mesh, key[1], bone_list, skin_names=False)[0]
            selected = np.asarray(row["roles"]) == role
            glass = baker.surface_fit.optic_objectives(window, positions[selected])
            if glass.any():
                mask = guards.setdefault(key, np.zeros(len(positions), dtype=bool))
                mask[selected] |= glass
    return guards


def optical_plane(pack, coverage):
    """Housing groups may share a single optical frame across several materials."""
    if not any("lens" in r["roles"] for r in coverage):
        return None
    planes = set()
    for key in {int(r["material"], 16) for r in coverage if "optic" in r["roles"]}:
        path = pack / "native/material" / f"{key:016x}.material.main"
        if path.is_file():
            plane = native_optics.aperture(path.read_bytes())
        elif key in native_optics.PORTABLE_HOUSINGS:
            plane = native_optics.portable_aperture(key, core.read_catalog(pack))
        else:
            continue
        if plane:
            planes.add(plane)
    if len(planes) > 1:
        raise ValueError("同一瞄具中有多个不同的视窗，无法安全共用外壳材质")
    return next(iter(planes), None)


class NativeOutput:
    def __init__(self, root, project, progress, cancel):
        self.root, self.project = root, project
        self.pack = core.pack_for(project)
        self.progress, self.cancel = progress, cancel
        self.resources = {}
        self.profiles = []
        self.texture_reports = []
        self.unit_reports = []
        self.source_units = []
        self.hashes = []
        self.source_resources = {}
        self.surface_by_part = {}
        self.material_cache = {}
        self.texture_cache = {}
        self.exported_materials = set()
        self.preserved_materials = set()
        self.preserved_textures = set()
        self.frame_cache = flipbook_bake.FrameCache()
        self.motion_parents = {}
        self.motion_layers = set()
        self.optical_planes = {}
        effects = {motion.settings_for_shader(layer["emission"]) for layer in core.paint_layers(project)
                   if layer.get("weaponId") == project.get("activeWeaponId") and layer.get("enabled", True)
                   and layer.get("opacity", 1) > 0 and baker.is_animated(layer)}
        effects = {effect for effect in effects if not motion.constant_effect(effect)}
        self.common_effect = next(iter(effects)) if len(effects) == 1 else None
        self.repair_collapsed_uv = False
        self.quality = "2k"

    def source_path(self, identity, kind):
        return self.pack / "native" / kind / f"{identity:016x}.{kind}.main"

    def source(self, identity, kind):
        key = (identity, kind)
        if key in self.source_resources:
            return self.source_resources[key]
        path = self.source_path(identity, kind)
        if not path.is_file():
            raise ValueError(f"资产包缺少原生{kind}依赖 {identity:016x}")
        result = []
        for suffix in ("main", "gpu", "stream"):
            source = path.with_suffix("." + suffix)
            exists = source.is_file()
            raw = source.read_bytes() if exists else b""
            result.append(raw)
            if exists:
                target = self.root / "source/extracted/Raw" / f"{identity:016x}.{kind}.{suffix}"
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists():
                    if target.read_bytes() != raw:
                        raise ValueError(f"已有的原生来源副本发生变化 {target.name}")
                else:
                    with target.open("xb") as stream:
                        stream.write(raw)
                self.hashes.append(dict(source=str(source), copy=str(target.relative_to(self.root)), sha256=hashlib.sha256(raw).hexdigest()))
        self.source_resources[key] = tuple(result)
        return self.source_resources[key]

    def add(self, identity, kind, main, gpu=b"", stream=b""):
        key = (identity, kind)
        resource = dict(id=identity, type=kind, main=bytes(main), gpu=bytes(gpu), stream=bytes(stream))
        if key in self.resources and self.resources[key] != resource:
            raise ValueError(f"同一原生资源包含不同内容 {identity:016x}")
        self.resources[key] = resource
        if kind == MATERIAL:
            self.exported_materials.add(int(identity))
        return identity

    def texture(self, pixels, template_id, label, *, resident_size=0, emission_tile=0, artwork_samples=None,
                artwork_colors=False, encode_sqrt=False, quality="2k"):
        self.cancel()
        tier = QUALITY_TIERS[quality]
        solid = pixels if pixels.ndim == 1 else pixels[0, 0] if pixels.strides[:2] == (0, 0) else None
        if solid is None and not emission_tile:
            first = pixels[0, 0]
            probe = pixels[::max(1, pixels.shape[0] // 32), ::max(1, pixels.shape[1] // 32)]
            if np.all(probe == first) and all(np.all(pixels[..., i] == value) for i, value in enumerate(first)):
                solid = first
        values = pixels if solid is None else solid
        opaque_mra = label == "material_data" and (values.shape[-1] == 3 or np.all(values[..., 3] == 1))
        sample_key = array_digest(artwork_samples) if artwork_samples is not None and solid is None else None
        memory_key = (template_id, pixels.shape, resident_size, emission_tile, opaque_mra, array_digest(values),
                      sample_key, artwork_colors, encode_sqrt, quality)
        if memory_key in self.texture_cache:
            return self.texture_cache[memory_key]
        main, original_gpu, original_stream = self.source(template_id, "texture")
        if len(main) != 340 or main[192:196] != b"DDS ":
            raise ValueError("纹理模板头部无效")
        height, width = struct.unpack_from("<II", main, 204)
        count = struct.unpack_from("<I", main, 220)[0]
        template_format = struct.unpack_from("<I", main, 320)[0]
        # BC3 stores a BC1 color block plus an alpha block. Generated opaque MRA
        # needs only the color block. Animated atlas alpha carries the flow phase.
        fmt = 71 if opaque_mra and template_format == 77 else template_format
        bc7 = (tier["bc7"] and solid is None and not emission_tile
               and label in ("base_color_linear", "material_data") and template_format in (71, 77))
        if bc7:
            fmt = 98
        streamed_mips = struct.unpack_from("<I", main, 8)[0] if original_stream else 0
        resident_mips = count - streamed_mips
        solid_side = max(4, 1 << (resident_mips - 1))
        dims = (solid_side, solid_side) if solid is not None else tuple(
            min(tier["atlas"], 1 << (length - 1).bit_length()) for length in (pixels.shape[1], pixels.shape[0]))
        if dims != (width, height) or fmt != template_format:
            width, height = dims
            count = max(dims).bit_length()
            if count < resident_mips:
                raise ValueError("无法保留原生常驻 MIP 的数量")
            streamed_mips = count - resident_mips if original_stream else 0
            layout = mip_layout(width, height, count, fmt)
            main = texture_header(main, layout, fmt, streamed_mips)
        else:
            layout = mip_layout(width, height, count, fmt)
        if original_stream:
            if resident_size:
                streamed_mips = min(streamed_mips, residency_limit(emission_tile or min(width, height), resident_size))
            header = bytearray(main)
            struct.pack_into("<I", header, 8, streamed_mips)
            main = bytes(header)
        if solid is not None:
            if len(solid) == 3:
                solid = np.append(solid, 1.)
            pixels = np.clip(solid.astype(np.float32), 0, 1)
        else:
            if pixels.shape[2] == 3:
                pixels = np.concatenate((pixels, np.ones((*pixels.shape[:2], 1), dtype=np.float32)), axis=2)
            source = pixels.astype(np.float32, copy=False)
            if source.shape[:2] == (height, width):
                pixels = np.clip(source, 0, 1)
            else:
                resized = list(worker_pool().map(lambda channel: np.asarray(
                    Image.fromarray(source[:, :, channel]).resize((width, height), Image.Resampling.BILINEAR)), range(4)))
                pixels = np.clip(np.stack(resized, axis=2), 0, 1)
        digest = hashlib.sha256(main)
        digest.update(memoryview(np.ascontiguousarray(pixels, dtype="<f4")))
        digest.update(b"weapon-encoder-4-area-emission" if emission_tile else
                      b"weapon-encoder-1" if solid is None else b"weapon-encoder-1-solid")
        if artwork_colors:
            digest.update(b"decal-bc1-palette-1")
        if encode_sqrt:
            digest.update(b"flipbook-color-sqrt-1")
        if bc7:
            digest.update(f"original-quality-bc7-{quality}-1".encode("ascii"))
        cache_key = digest.hexdigest()
        cache = core.DATA / "cache/dds" / (cache_key + ".dds")
        meta = cache.with_suffix(".json")
        cached = False
        dds = None
        if cache.is_file() and meta.is_file():
            try:
                candidate = cache.read_bytes()
                if hashlib.sha256(candidate).hexdigest() == json.loads(meta.read_text(encoding="utf-8")).get("sha256"):
                    dds = candidate
                    cached = True
            except (OSError, ValueError, TypeError):
                cached = False
        if not cached:
            self.cancel()
            if solid is not None:
                block = encode_mip(np.broadcast_to(pixels, (4, 4, 4)), fmt)
                buffers = [block * (length // len(block)) for _, _, length in layout]
            else:
                pool = worker_pool()
                if emission_tile:
                    mips = emission_mips(pixels, count)
                    # Keep mip filtering linear. Compand only the albedo just
                    # before RGB565 quantization, retaining more dark shades.
                    if encode_sqrt:
                        for level in mips:
                            np.sqrt(level[..., :3], out=level[..., :3])
                else:
                    planes = channel_planes(pixels)
                    mips = [pixels] + list(pool.map(lambda level: build_mip(planes, level[:2]), layout[1:]))
                if bc7:
                    buffers = encode_bc7_mips(mips)
                else:
                    buffers = encode_mips(mips, fmt, artwork=artwork_colors)
            dds = main[192:340] + b"".join(buffers)
            try:
                core.atomic_write(cache, dds)
                core.atomic_write(meta, core.json_bytes(dict(sha256=hashlib.sha256(dds).hexdigest())))
            except PermissionError as error:
                # An open Windows reader can briefly deny replacement of a
                # content-addressed cache entry. The verified in-memory DDS is complete.
                if getattr(error, "winerror", None) not in (5, 32, 33):
                    raise
        self.cancel()
        if 148 + sum(length for _, _, length in layout) != len(dds):
            raise ValueError("DDS MIP 长度错误")
        top = 0
        if sample_key and streamed_mips and not tier["keep_mips"]:
            # The full DDS is identical for all streaming splits. Check decoded
            # colors before assigning the native resource ID and GPU payload.
            if label != "material_data":
                streamed_mips = decal_resident_mip(dds, layout, streamed_mips, artwork_samples)
            top = min(streamed_mips, compact_artwork_mips(dds, layout, artwork_samples, solid_side, label == "material_data"))
            skip = sum(length for _, _, length in layout[:top])
            layout = layout[top:]
            width, height, _ = layout[0]
            count = len(layout)
            streamed_mips -= top
            main = texture_header(main, layout, fmt, streamed_mips)
            if top:
                dds = main[192:340] + dds[148 + skip:]
        dds_hash = hashlib.sha256(dds).hexdigest()
        native_digest = hashlib.sha256(main + bytes.fromhex(dds_hash)).hexdigest()
        identity = hash64("content/mods/weaponpaint/texture/" + native_digest)
        body = dds[148:]
        resident_bytes = sum(length for _, _, length in layout[streamed_mips:])
        gpu = (body[-resident_bytes:] if original_stream else body) if original_gpu else b""
        stream = body if original_stream else b""
        if not stream and len(gpu) != len(body):
            raise ValueError("纹理模板的常驻 MIP 长度不匹配")
        self.add(identity, TEXTURE, main, gpu, stream)
        self.texture_reports.append(dict(id=f"0x{identity:016x}", label=label, mipCount=count, format=fmt,
                                         width=width, height=height, residentMip=streamed_mips,
                                         decodedAllMips=False, cacheHit=cached, sha256=dds_hash))
        self.texture_cache[memory_key] = identity
        return identity

    def original_texture(self, identity):
        if (identity, TEXTURE) in self.resources:
            return
        main, gpu, stream = self.source(identity, "texture")
        self.add(identity, TEXTURE, main, gpu, stream)

    def original_material(self, identity):
        if not identity or (identity, MATERIAL) in self.resources:
            return
        main, gpu, stream = self.source(identity, "material")
        self.add(identity, MATERIAL, main, gpu, stream)
        parent = struct.unpack_from("<Q", main, 24)[0]
        self.original_material(parent)
        self.original_material_textures(main)

    def original_material_textures(self, main):
        count = struct.unpack_from("<I", main, 64)[0]
        for texture in struct.unpack_from("<" + "Q" * count, main, 136 + count * 4):
            if texture:
                self.original_texture(texture)

    def _stock_material(self, identity):
        root = getattr(self, "_stock_root_cache", None)
        if root is None:
            root = core.BUILTIN
            self._stock_root_cache = root
        return bool(root) and (root / "native/material" / f"{identity:016x}.material.main").is_file()

    def preserve_pack_material(self, identity):
        """Ship a patch-local material byte-for-byte with the textures the
        imported pack carries.

        Materials imported from an external patch are the author's own work.
        They must not be rebuilt from workbench previews: doing so replaces
        their authored colour, MRA and normal maps and breaks untouched faces
        still bound to them. Parent materials and textures the pack does not
        carry are game-stock references, so their IDs stay untouched and are
        resolved from the base game.
        """
        if (identity, MATERIAL) in self.resources:
            return
        main, gpu, stream = self.source(identity, "material")
        self.add(identity, MATERIAL, main, gpu, stream)
        self.preserved_materials.add(identity)
        parent = struct.unpack_from("<Q", main, 24)[0]
        if parent and self.source_path(parent, "material").is_file():
            self.preserve_pack_material(parent)
        count = struct.unpack_from("<I", main, 64)[0]
        if 136 + count * 12 <= len(main):
            textures = struct.unpack_from("<" + "Q" * count, main, 136 + count * 4)
            for texture in textures:
                if texture and (texture, TEXTURE) not in self.resources and \
                        self.source_path(texture, "texture").is_file():
                    tmain, tgpu, tstream = self.source(texture, "texture")
                    self.add(texture, TEXTURE, tmain, tgpu, tstream)
                    self.preserved_textures.add(texture)

    def preserve_pack_materials(self, binding_map, unit_id=None):
        """Keep imported patch materials instead of rebuilding them.

        Imported material bindings are neither game stock nor produced by this
        export. Earlier code rebuilt such material from the workbench preview,
        which discarded the author's colour, MRA and normal maps. Preserve the
        material and its pack-local textures unchanged instead, so untouched
        faces keep the exact authored look.
        """
        stale = {slot: material for slot, material in binding_map.items()
                 if material and material not in self.exported_materials
                 and not self._stock_material(material)
                 and self.source_path(material, "material").is_file()}
        for slot, material in sorted(stale.items()):
            self.preserve_pack_material(material)

    def empty_unit(self, output_id, template_id):
        main, gpu, stream = self.source(int(template_id, 16), "unit")
        parsed = native.parse(main, gpu)
        if parsed["meshes"] or gpu:
            raise ValueError("空配件模板包含可绘制几何")
        self.add(int(output_id, 16), UNIT, main, gpu, stream)
        self.source_units.append(dict(id=output_id, role="removed_attachment", path=template_id[2:]))
        self.unit_reports.append(dict(unitId=output_id, sourceUnitId=template_id, emptyAttachment=True,
                                      originalGpuAbsent=True, originalHeaderPreserved=True, meshes=[]))

    def private_defaults(self, main):
        """Keep a private parent's fallback textures out of the original namespace."""
        result = bytearray(main)
        for index, tex in highpower.texture_offsets(main):
            if not tex:
                continue
            key = highpower.default_texture_id(tex)
            if (key, TEXTURE) not in self.resources:
                header, gpu, stream = self.source(tex, "texture")
                self.add(key, TEXTURE, header, gpu, stream)
            struct.pack_into("<Q", result, index, key)
        return bytes(result)

    def material(self, surface, source_material, emission):
        base_pixels = surface["base"]
        clip = surface.get("flipbook")
        frame_side = surface.get("frameSide",0)
        samples = surface.get("artworkSamples")
        resident_size = artwork_resident_size(base_pixels.shape[0]) if surface.get("artwork") and samples is None else 0
        if surface.get("brushPaint") or surface.get("nativeBrushUV"):
            resident_size = max(resident_size, 512)
        light_size = max(motion.MIN_LIGHT_TILE, surface.get("lightResidentSize", 0))
        # Keep the image behind a fine mask sharp before the streaming mip
        # arrives. Leave unlit neighbours and the MRA map at their own sizes.
        color_size = resident_size
        if surface.get("foldedArtwork"):
            color_size = max(color_size, min(1024, base_pixels.shape[0]))
        if surface.get("artwork") and (surface.get("texturedEmission") or surface.get("animated")):
            color_size = max(color_size, min(1024, light_size))
        if clip:
            # Box-filter exactly within each power-of-two cell at every sampled level.
            # Even a fully transparent first cell can hide narrow moving
            # silhouettes. Retain 512 texels per tile when available.
            color_size = min(frame_side,512)
        base = self.texture(base_pixels, 0xad342ea1a6c63069, "base_color_linear", resident_size=color_size,
                            artwork_samples=samples, artwork_colors=bool(clip or surface.get("sharedDecal")),
                            emission_tile=frame_side, encode_sqrt=bool(clip and native_flipbook.companded_color(clip)),
                            quality=self.quality)
        normal = self.texture(np.array([.5, .5, 1., 1.]), 0x3b0e8a63c4d525ee, "clean_normal")
        mra = self.texture(surface["parameters"], 0x151f34f6d35f3ee6, "material_data", artwork_samples=samples,
                           emission_tile=frame_side, resident_size=color_size if clip else (
                               resident_size if surface.get("brushPaint") or surface.get("nativeBrushUV") else 0),
                           quality=self.quality)
        bindings = {thin("albedo"): base, thin("normal"): normal, thin("mra"): mra}
        emission_texture = None
        animated = surface.get("animated")
        emission_parent = None
        chart = surface.get("lightChart")
        plane = self.optical_planes.get(surface.get("unitId"))
        if surface.get("unitId") == highpower.UNIT:
            highpower.require_plane(source_material, plane)
        steady_tag = False
        if clip or animated or chart or surface.get("texturedEmission") or plane:
            template, _, _ = self.source(motion.EMISSION_TEMPLATE, "material")
            parent = struct.unpack_from("<Q", template, 24)[0]
            if clip:
                recipe = clip
                light = surface["emission"]
                strength = float((light[0,0,:3] if light.strides[:2] == (0,0) else light[...,:3]).max())
                pixels = surface["emission"].copy() if strength > 0 else np.zeros(3,np.float32)
                if strength:
                    pixels[...,:3] /= strength
                has_phase = any(effect[0]=="flow" for effect in native_flipbook.tracks(clip))
                template_id = 0x151f34f6d35f3ee6 if has_phase else 0xad342ea1a6c63069
                emission_texture = self.texture(pixels, template_id, "flipbook_light",
                    resident_size=color_size, emission_tile=frame_side if strength else 0,
                    artwork_colors=bool(strength))
                self.motion_layers.update(surface["flipLayers"])
            elif animated:
                atlas, strength, recipe = motion.atlas_for(surface)
                emission_texture = self.texture(atlas, 0x151f34f6d35f3ee6, "animated_emission_rgba",
                                                resident_size=light_size, emission_tile=recipe[-2])
                self.motion_layers.update(identity for identity, _, _ in animated)
            elif surface.get("positionDecal") or (plane and not surface.get("texturedEmission")):
                solid = np.zeros(3) if surface.get("positionDecal") else np.asarray(emission)
                strength, recipe = float(solid.max()), (1, 64, ())
                emission_texture = self.texture(solid / max(strength, 1e-10), 0xad342ea1a6c63069, "emission_linear")
            else:
                strength = float(surface["emission"].max())
                pixels = surface["emission"] / strength if strength > 0 else surface["emission"]
                recipe = (1, pixels.shape[0], ())
                emission_texture = self.texture(pixels, 0xad342ea1a6c63069, "emission_linear",
                                                resident_size=light_size, emission_tile=recipe[-2])
            # One single-sample shader can safely serve both kinds of mask.
            # Texture dimensions must not create duplicate shader identities.
            if not clip and not animated and not chart and not plane and self.common_effect:
                recipe = (1, motion.MIN_LIGHT_TILE, (self.common_effect,))
                steady_tag = True
            emission_parent = self.emission_parent(parent, recipe, chart, plane)
            template = bytearray(template)
            struct.pack_into("<Q", template, 24, emission_parent)
            bindings[thin("emissive_color")] = emission_texture
            fields = {thin("emissive_power"): [strength], thin("basecoloremissive_intensity"): [1.],
                      thin("emissive_color_contrast"): [1.], thin("emissive_color_power"): [1.],
                      thin("resolution_setting"): [3.]}
        else:
            template, _, _ = self.source(0x84a638f2e5acf1a6, "material")
            strength = float(np.max(emission))
            tint = (np.asarray(emission) / max(strength, 1e-10)).tolist()
            fields = {thin("emissive_color"): tint, thin("emissive_intensity"): [strength],
                      thin("emissive_enabled"): [float(strength > 0)], thin("emissive_amount"): [float(strength > 0)]}
        raw = patch_material(template, bindings, fields)
        identity = hash64("content/mods/weaponpaint/material/" + hashlib.sha256(raw).hexdigest())
        self.add(identity, MATERIAL, raw)
        if identity not in self.material_cache:
            self.profiles.append(dict(id=f"0x{identity:016x}", fields={str(key): values for key, values in fields.items()},
                                      surfaceRole=surface["surfaceRole"], sourceMaterial=f"0x{source_material:016x}",
                                      emissionMode="texture" if emission_texture else "uniform", emissionScale=strength,
                                      emissionTexture=f"0x{emission_texture:016x}" if emission_texture else None,
                                      emissionParent=f"0x{emission_parent:016x}" if emission_parent else None,
                                      animatedParent=f"0x{emission_parent:016x}" if animated or clip else None,
                                      steadyTag=steady_tag, aperture=plane,
                                      animatedLayers=surface.get("flipLayers") or ([row[0] for row in animated] if animated else []),
                                      surfaceKey=surface.get("key")))
            if clip:
                self.profiles[-1].update(flipbook=clip, frameSide=frame_side,
                    frameBindings={str(k):f"0x{v:016x}" for k,v in bindings.items()})
            self.material_cache[identity] = raw
        return identity

    def emission_parent(self, parent, recipe, chart=None, plane=None):
        if len(recipe) == 3 and recipe[0] == 1 and len(recipe[-1]) <= 1:
            # Equal breathe limits collapse to a constant. The compiler can
            # eliminate the time branch entirely, so use the stock sampler.
            effects = tuple(s for s in recipe[-1] if not motion.constant_effect(s))
            recipe = (1, motion.MIN_LIGHT_TILE, effects)
        if chart is None and not recipe[-1] and not plane:
            # Static masks are ordinary native emissive textures. Use the
            # shipping parent, including its skinning and armory programs.
            if (parent, MATERIAL) not in self.resources:
                self.original_material(parent)
                code = self.resources[parent, MATERIAL]["gpu"]
                digest = hashlib.sha256(code).hexdigest()
                groups = list(native_shader.programs(code))
                shared = (native_shader.verify_compact_links(code, groups)
                          if digest == motion.COMPACT_SURFACE_SHA256 else 0)
                profile = dict(originalSha256=digest, sharedStages=shared, boundedSampling="native_uv0",
                               positionProjection=None, projectedPasses=0, stockParent=True)
                self.profiles.append(dict(id=f"0x{parent:016x}", fields={}, shaderProfile=profile,
                                          shaderSha256=digest))
            return parent
        key = parent, recipe, chart, plane
        if key not in self.motion_parents:
            original, gpu, stream = self.source(parent, "material")
            if stream or parent != motion.SURFACE_PARENT:
                raise ValueError("原生动画父材质与内置适配不符")
            identity, main, code, profile = motion.specialize_parent(original, gpu, recipe, chart, aperture=plane)
            self.add(identity, MATERIAL, self.private_defaults(main), code)
            self.profiles.append(dict(id=f"0x{identity:016x}", fields={}, shaderProfile=profile,
                                      shaderSha256=hashlib.sha256(code).hexdigest()))
            self.motion_parents[key] = identity
        return self.motion_parents[key]

    def reproject_lods(self, parsed, skeleton, raw_coverage, parts, layers, assignments):
        """Evaluate spatial layers on every drawn mesh, including low-only hits."""
        active = {role: part for role, part in parts.items() if reprojects_part(part, layers.get(role, ()))}
        geometry = defaultdict(list)
        for (mesh_id, group_id), coverage in raw_coverage.items():
            roles = set(coverage["roles"]) & active.keys()
            selected = {role: [i for i, value in enumerate(coverage["roles"])
                               if value == role and (mesh_id, group_id, i) not in assignments] for role in roles}
            if not any(selected.values()):
                continue
            mesh = parsed["meshes"][mesh_id]
            positions, uvs, _ = read_group(parsed, mesh, group_id, skeleton, skin_names=False)
            for role, indices in selected.items():
                if indices:
                    refs = np.column_stack((np.full(len(indices), mesh_id), np.full(len(indices), group_id), indices))
                    batch = None if baker.shared_decal_uvs(layers[role]) else mesh_id
                    geometry[(batch, role)].append((positions[indices], uvs[indices], refs, coverage["material"]))
        for (mesh_id, role), rows in geometry.items():
            self.cancel()
            part = active[role]
            positions, uvs, refs = (np.concatenate([row[axis] for row in rows]) for axis in range(3))
            original_materials = {group["material"]: group.get("previewMaterial", group["material"])
                                  for group in part.get("materialGroups", ())}
            groups, start = [], 0
            for points, _, _, material in rows:
                count = len(points) * 3
                groups.append(dict(start=start, count=count, material=material,
                                   previewMaterial=original_materials.get(material, material)))
                start += count
            fitted = dict(part, materialGroups=groups)
            shared_uv = mesh_id is None
            # The imported mesh can have UV islands far smaller than the
            # projected artwork, so the baked atlas is what caps the in-game
            # texel density. The quality tier raises the shared projected-decal
            # atlas (4K by default, 8K on request) so those faces get enough texels.
            atlas = 2048 if shared_uv else 512
            if shared_uv and QUALITY_TIERS[self.quality]["atlas"] > atlas:
                atlas = QUALITY_TIERS[self.quality]["atlas"]
            baked = baker.surfaces(fitted, self.project, atlas, self.cancel,
                                   native_motion=True, native_unit=parsed, geometry=(positions, uvs, refs), shared_uv=shared_uv,
                                   repair_collapsed_uv=self.repair_collapsed_uv, frame_cache=self.frame_cache)
            for ref in refs:
                assignments[tuple(map(int, ref))] = None
            for surface in baked:
                drawn = [tri for tri in surface["triangles"] if tri not in surface.get("untouchedTriangles", ())]
                if not drawn:
                    continue
                pixels = surface["emission"]
                surface["texturedEmission"] = pixels.strides[:2] != (0, 0) and bool(np.any(np.ptp(pixels, axis=(0, 1)) > 1e-6))
                if not shared_uv:
                    surface["key"] += f"/lod-{mesh_id}"
                ref = refs[surface["triangles"][0]]
                material = int(raw_coverage[(int(ref[0]), int(ref[1]))]["material"], 16)
                uniform = pixels[0, 0] if not surface["texturedEmission"] else np.zeros(3)
                identity = self.material(surface, material, uniform)
                for triangle in drawn:
                    assignments[tuple(map(int, refs[triangle]))] = identity
        return sum(len({int(row[2][0, 0]) for row in rows}) for rows in geometry.values())

    def build_unit(self, unit_id, parts, output_id=None):
        self.cancel()
        output_id = output_id or unit_id
        original_main, original_gpu, original_stream = self.source(int(unit_id, 16), "unit")
        parsed = native.parse(original_main, original_gpu)
        descriptor = core.model(unit_id, self.project)
        if (hashlib.sha256(original_main).hexdigest() != descriptor["sourceHashes"]["main"] or
                original_gpu and hashlib.sha256(original_gpu).hexdigest() != descriptor["sourceHashes"]["gpu"]):
            raise ValueError("原生资源与资产版本哈希不匹配")
        if parsed["geometry"]:
            raise ValueError("共享 geometry_group 需要独立适配")
        optical_materials = sorted({int(row["material"], 16) for row in descriptor["coverage"] if "lens" in row["roles"]})
        bone_list = bones(original_main, {})
        keep_optics = protected_optics(parsed, descriptor, bone_list)
        if keep_optics:
            self.optical_planes[unit_id] = optical_plane(self.pack, descriptor["coverage"])
        unique = {}
        for part in parts:
            previous = unique.get(part["componentId"])
            if previous and previous["instanceId"] != part["instanceId"]:
                signatures = []
                for candidate in (previous, part):
                    signature = hashlib.sha256()
                    for surface in baker.surfaces(candidate, self.project, 512, self.cancel, native_motion=True, native_unit=parsed):
                        if surface.get("flipbook"):
                            signature.update(core.json_bytes(surface["flipbook"]))
                        for channel in ("base", "emission", "parameters"):
                            signature.update(surface[channel].tobytes())
                        for _, settings, pixels in surface.get("animated", ()):
                            signature.update(core.json_bytes(settings))
                            signature.update(pixels.tobytes())
                    signatures.append(signature.hexdigest())
                if signatures[0] != signatures[1]:
                    raise ValueError("同一原生 Unit 的部件实例具有不同涂装，请分别导出当前装配。冲突实例为 " + previous["instanceId"] + " 与 " + part["instanceId"])
            unique[part["componentId"]] = part
        unit_role = "ejected_casing" if any(part.get("ejectedCasing") for part in parts) else "weapon"
        native_coverage = {(row["mesh"], row["group"]): row for row in descriptor["coverage"]}
        high_rows = []
        high_refs = {}
        panel_layers = {}
        panel_sources = {}
        effective_layers = {}
        solid_materials = {}
        no_emission = np.zeros(3)
        for part in unique.values():
            layers = baker.layers_for(part, self.project, native_lods=True)
            if not layers:
                continue
            effective_layers[part["componentId"]] = layers
            # A legacy partial quad can force this stack onto the nearest-
            # material path. A panel still has exact representative links.
            restricted = {layer["layerId"] for layer in layers if layer.get("coverageMode") == "faces"}
            panel_rows = {}
            if restricted and not reprojects_part(part, layers):
                panel_layers[part["componentId"]] = restricted
            self.progress("baking", "正在生成涂装 · " + part["label"], None)
            # A migrated whole-region fill can occupy only part of a new component.
            # Resolve the last opaque color per native face without allocating UV atlases.
            if any("_linkedFaces" in layer for layer in layers) and all(
                    layer["kind"] in ("fill", "brush") and layer.get("opacity", 1) == 1
                    and not layer.get("imageHash") and not baker.has_stamps(layer)
                    and not layer.get("emission", {}).get("enabled") for layer in layers
                    ) and baker.supports_projection(layers):
                by_layer = []
                for layer in layers:
                    surface = dict(surfaceRole=part["surfaceRole"], unitId=unit_id, key=part["instanceId"] + "/" + layer["layerId"],
                                   base=baker.color(layer.get("color", "#ffffff")),
                                   parameters=np.array([layer.get("metalness", .2), layer.get("roughness", .65), 1., 1.]))
                    material = self.material(surface, int(part["materialGroups"][0]["material"], 16), no_emission)
                    by_layer.append((layer.get("_linkedFaces"), material))
                for (mesh_id, group_id), entry in native_coverage.items():
                    faces = np.flatnonzero(np.asarray(entry["roles"]) == part["componentId"])
                    if not len(faces):
                        continue
                    numbers = (mesh_id << 48) | (group_id << 32) | faces.astype(np.int64)
                    for selected, material in by_layer:
                        hits = faces if selected is None else faces[np.isin(numbers, selected, kind="sort")]
                        high_refs.update(((mesh_id, group_id, int(face)), material) for face in hits)
                effective_layers.pop(part["componentId"])
                continue
            if (part["componentId"] != "ammo" or baker.single_magazine_sample(part)) and baker.shared_decal_uvs(layers):
                continue
            fills = all(layer["kind"] in ("fill", "brush") and layer.get("coverageMode") != "quads" and
                        not layer.get("imageHash") and not layer.get("emission", {}).get("enabled") for layer in layers)
            if fills and any(layer.get("opacity", 1) == 1 for layer in layers):
                surface = next(baker.surfaces(part, self.project, 512, self.cancel))
                mesh, group, _ = surface["refs"][0]
                source_material = int(native_coverage[(mesh, group)]["material"], 16)
                solid_materials[part["componentId"]] = self.material(surface, source_material, no_emission)
                continue
            positions, uvs, refs = baker.part_arrays(part, self.project)
            matrix = np.asarray(part["assembledTransform"])
            local_centers = positions.mean(1)
            uv_centers = uvs.mean(1)
            assembled_centers = local_centers @ matrix[:3, :3].T + matrix[:3, 3]
            world_normals = np.cross(positions[:, 1] - positions[:, 0], positions[:, 2] - positions[:, 0]) @ np.linalg.inv(matrix[:3, :3])
            world_normals /= np.maximum(np.linalg.norm(world_normals, axis=1, keepdims=True), 1e-20)
            baker.bind_geometry(layers, refs)
            masks = baker.paint_masks(part, positions, layers, refs=refs)
            if keep_optics:
                locked = baker.protected_refs(refs, keep_optics)
                for mask in masks.values():
                    mask[locked] = False
            full_wrap = any(layer.get("imageHash") and layer.get("projection", {}).get("wrap", True) for layer in layers)
            affected = np.logical_or.reduce(list(masks.values())) if masks else np.zeros(len(positions),dtype=bool)
            if not np.any(affected):
                continue
            for triangle in np.flatnonzero(~affected):
                high_refs[tuple(int(value) for value in refs[triangle])] = None
                high_rows.append(dict(center=local_centers[triangle], uv=uv_centers[triangle],
                                      role=part["componentId"], material=None, normal=world_normals[triangle], layer_ids=frozenset()))
            baked = baker.surfaces(part, self.project, 512, self.cancel, masks=masks, native_motion=True,
                                   native_unit=parsed, frame_cache=self.frame_cache)
            images = baker.source_images(layers)
            emissive = any(layer["kind"] == "emission" or layer.get("emission", {}).get("enabled") for layer in layers)
            brush_data = {layer["layerId"]: baker.prepare_brush(layer, part) for layer in layers if baker.has_stamps(layer)}
            motion_slots = {layer["layerId"]: i for i, layer in enumerate(filter(baker.is_animated, layers), 1)}
            for surface in baked:
                emission_pixels = surface["emission"]
                surface["texturedEmission"] = emissive and emission_pixels.strides[:2] != (0, 0) and bool(
                    np.any(np.ptp(emission_pixels, axis=(0, 1)) > 1e-6))
                material_ids = {}
                surface_layer_ids=frozenset(layer["layerId"] for layer in layers if np.any(masks[layer["layerId"]][surface["triangles"]]))
                for triangle in surface["triangles"]:
                    normal = world_normals[triangle]
                    if triangle in surface.get("untouchedTriangles", ()):
                        ref = tuple(map(int, refs[triangle]))
                        high_refs[ref] = None
                        high_rows.append(dict(center=local_centers[triangle], uv=uv_centers[triangle], role=part["componentId"],
                                              material=None, normal=normal, layer_ids=frozenset()))
                        continue
                    if surface.get("flipbook") or surface.get("animated") or surface.get("lightChart") or surface["texturedEmission"]:
                        emission_key = ("texture",)
                        emission = no_emission
                    elif emissive:
                        triangle_layers = [layer for layer in layers if masks[layer["layerId"]][triangle]]
                        _, evaluated, _ = baker.evaluate(assembled_centers[triangle:triangle + 1], normal[None],
                                                        np.array([[1 / 3] * 3]), triangle, part, triangle_layers, images,
                                                        stock_uv=uv_centers[triangle:triangle + 1],
                                                        animated_slots=motion_slots, prepared_brushes=brush_data)
                        emission = evaluated[0, 0] if motion_slots else evaluated[0]
                        emission_key = tuple(np.round(emission, 6))
                    else:
                        emission_key = ()
                        emission = no_emission
                    if emission_key not in material_ids:
                        ref = refs[triangle]
                        source_material = native_coverage[(int(ref[0]), int(ref[1]))]["material"]
                        material_ids[emission_key] = self.material(surface, int(source_material, 16), emission)
                    material_id = material_ids[emission_key]
                    high_refs[tuple(int(value) for value in refs[triangle])] = material_id
                    triangle_layer_ids = surface_layer_ids
                    if full_wrap or restricted:
                        # A baked UV partition can contain both side-facing and front-facing triangles.
                        triangle_layer_ids = frozenset(layer["layerId"] for layer in layers if masks[layer["layerId"]][triangle])
                    if part["componentId"] in panel_layers and restricted.intersection(triangle_layer_ids):
                        panel_rows[triangle] = len(high_rows)
                    high_rows.append(dict(center=local_centers[triangle], uv=uv_centers[triangle], role=part["componentId"],
                                          material=material_id, normal=normal, layer_ids=triangle_layer_ids))
            if panel_rows:
                path = self.pack / "models" / (unit_id[2:] + ".npz")
                _, links = baker.panel_links(self.pack, unit_id, part["componentId"], path.stat().st_mtime_ns)
                panel_sources.update(((m, g, i), panel_rows[source]) for m, g, i, source in links if source in panel_rows)
        reprojected = self.reproject_lods(parsed, bone_list, native_coverage, unique, effective_layers, high_refs)
        if not high_rows and not solid_materials and not any(value is not None for value in high_refs.values()):
            if output_id == unit_id:
                return
            # Only a model moved into another Unit can require dependencies
            # from outside the original package. Same-Unit lenses keep their
            # stock references without publishing the shared materials.
            for material in optical_materials:
                self.original_material(material)
            self.add(int(output_id, 16), UNIT, original_main, original_gpu, original_stream)
            self.source_units.append(dict(id=output_id, role=unit_role, path=unit_id[2:]))
            self.unit_reports.append(dict(unitId=output_id, sourceUnitId=unit_id, originalGpuPreserved=True,
                                          originalHeaderPreserved=True, originalTrianglesExactlyOnce=True,
                                          originalUVsPreserved=True, unchangedMaterialsPreserved=True, meshes=[],
                                          protectedOpticalMaterials=[f"0x{value:016x}" for value in optical_materials]))
            return
        centers = np.asarray([row["center"] for row in high_rows])
        high_uvs = np.asarray([row["uv"] for row in high_rows])
        high_roles = np.asarray([row["role"] for row in high_rows])
        high_indices = {role: np.flatnonzero(high_roles == role) for role in unique}
        high_normals = np.asarray([row["normal"] for row in high_rows])
        layer_signatures=list(dict.fromkeys(row["layer_ids"] for row in high_rows))
        signature_indices={signature:index for index,signature in enumerate(layer_signatures)}
        high_signatures=np.asarray([signature_indices[row["layer_ids"]] for row in high_rows])
        facing_rules = {}
        for role,part in unique.items():
            normal_matrix = np.linalg.inv(np.asarray(part["assembledTransform"])[:3,:3])
            rules=[]
            for layer in effective_layers.get(role, ()):
                directions,cutoffs = [],[]
                whole_surface = False
                if layer.get("imageHash") and layer["kind"] != "baseImage":
                    projection = layer["projection"]
                    if projection.get("type") == "surface":
                        # Adjacent sides are valid, but an opposite-facing LOD
                        # cannot inherit this layer from a nearby painted face.
                        directions.append(projection["normal"]); cutoffs.append(-.2)
                    elif projection.get("type") == "cylinder" or projection.get("wrap", True):
                        whole_surface = True
                    else:
                        directions.append(projection["normal"]); cutoffs.append(projection.get("cutoff",.001))
                elif layer["kind"]=="stroke":
                    for stamp in layer["brush"]["stamps"]:
                        if baker.stamp_targets(stamp, part):
                            normal = np.asarray(stamp["normal"])@normal_matrix
                            normal /= max(float(np.linalg.norm(normal)),1e-20)
                            directions.append(normal); cutoffs.append(.05)
                else:
                    whole_surface = True
                rules.append((layer["layerId"],whole_surface,np.asarray(directions).reshape(-1,3),np.asarray(cutoffs)))
            facing_rules[role]=(normal_matrix,rules)
        main, gpu = bytearray(original_main), bytearray(original_gpu)
        layouts = copy.deepcopy(parsed["layouts"])
        meshes = copy.deepcopy(parsed["meshes"])
        skeletons = copy.deepcopy(parsed["skeletons"])
        binding_map = dict(parsed["materials"])
        # Imported patch materials are the author's own assets. Ship them with
        # their pack-local textures unchanged so untouched faces keep their
        # authored colour, MRA and normal maps; only painted faces receive new
        # private materials from the bake below.
        self.preserve_pack_materials(binding_map, unit_id)
        # The LAS-22 rapid heatsink names its first four shadow-only meshes
        # m_shadow1 without binding that slot. Keep their original mesh data
        # and reuse the native shadow material from the other four shadow LODs.
        if (unit_id == "0x925b08e8fad4b36b" and 0xad78bb0c not in binding_map and
                binding_map.get(0x63f5aacd) == 0x5990e5efbca8ae21 and
                [m["index"] for m in meshes if 0xad78bb0c in m["slots"]] == [0, 1, 2, 3] and
                all(mid >= 4 for mid, group in native_coverage)):
            binding_map[0xad78bb0c] = binding_map[0x63f5aacd]
        slot_cache = {}
        proof = []
        for mesh in meshes:
            if mesh["layout"] < 0 or not mesh["groups"]:
                continue
            layout = layouts[mesh["layout"]]
            old_skeleton = parsed["skeletons"][mesh["skeleton"]] if mesh["skeleton"] >= 0 else None
            new_groups, new_slots, new_maps, new_indices = [], [], [], []
            if keep_optics:
                # Original slot numbers can have a first-person override.
                # Add painted exterior slots after them.
                new_slots = list(mesh["slots"])
            modified = False
            for group_index, group in enumerate(mesh["groups"]):
                source_slot = mesh["slots"][group[0]]
                coverage = native_coverage.get((mesh["index"], group_index))
                index_bytes = 2 if layout["indexType"] == 0 else 4
                triangles = np.frombuffer(original_gpu, dtype="<u2" if index_bytes == 2 else "<u4",
                                           count=group[4], offset=layout["iOff"] + group[3] * index_bytes).reshape(-1, 3)
                partitions = defaultdict(list)
                protected = keep_optics.get((mesh["index"], group_index))
                blocked_images = {}
                if coverage and any(len(high_indices[role]) for role in set(coverage["roles"]) & high_indices.keys()):
                    positions, uvs, _ = read_group(parsed, parsed["meshes"][mesh["index"]], group_index, bone_list)
                    for role in set(coverage["roles"]) & high_indices.keys():
                        window = unique[role].get("opticWindow")
                        decals = {layer["layerId"] for layer in effective_layers.get(role, ())
                                  if layer.get("imageHash") and layer["kind"] != "baseImage"}
                        if window and decals:
                            blocked_images[role] = (baker.surface_fit.optic_interior(window, positions), decals)
                for index in range(len(triangles)):
                    if index % 256 == 0:
                        self.cancel()
                    reference = (mesh["index"], group_index, index)
                    identity = high_refs.get(reference)
                    role = coverage["roles"][index] if coverage else None
                    if role in solid_materials:
                        identity = solid_materials[role]
                    elif reference not in high_refs and role in high_indices and len(high_indices[role]):
                        eligible = high_indices[role]
                        if role != "ammo":
                            normal_matrix,rules = facing_rules[role]
                            normal = np.cross(positions[index,1]-positions[index,0],positions[index,2]-positions[index,0])@normal_matrix
                            normal /= max(float(np.linalg.norm(normal)),1e-20)
                            eligible = eligible[high_normals[eligible]@normal > .1]
                            allowed_layers={identity for identity,whole_surface,directions,cutoffs in rules
                                            if whole_surface or bool(np.any(directions@normal > cutoffs))}
                            if role in blocked_images and blocked_images[role][0][index]:
                                allowed_layers.difference_update(blocked_images[role][1])
                            if role in panel_layers:
                                linked = panel_sources.get(reference)
                                if (linked is not None and linked in eligible and
                                        high_rows[linked]["layer_ids"].issubset(allowed_layers)):
                                    eligible = np.asarray([linked])
                                else:
                                    allowed_layers.difference_update(panel_layers[role])
                            allowed_signatures=np.asarray([signature.issubset(allowed_layers) for signature in layer_signatures])
                            eligible=eligible[allowed_signatures[high_signatures[eligible]]]
                        distance = np.linalg.norm((high_uvs[eligible] - uvs[index].mean(0)) if role == "ammo" else (centers[eligible] - positions[index].mean(0)), axis=1)
                        if len(eligible):
                            identity = high_rows[int(eligible[int(np.argmin(distance))])]["material"]
                    if protected is not None and protected[index]:
                        identity = None
                    slot = source_slot
                    if identity is not None:
                        if identity not in slot_cache:
                            candidate = thin("weaponpaint_slot_" + f"{identity:016x}")
                            while candidate in binding_map and binding_map[candidate] != identity:
                                candidate = (candidate + 1) & 0xffffffff
                            slot_cache[identity] = candidate
                            binding_map[candidate] = identity
                        slot = slot_cache[identity]
                        modified = True
                    partitions[slot].append(index)
                if keep_optics and source_slot in partitions:
                    partitions = {source_slot: partitions.pop(source_slot), **partitions}
                for slot, selection in partitions.items():
                    if slot not in new_slots:
                        new_slots.append(slot)
                    remap_index = len(new_groups) if old_skeleton else group[5]
                    selected = triangles[selection].reshape(-1).tolist()
                    new_groups.append([new_slots.index(slot), group[1], group[2], len(new_indices), len(selected), remap_index])
                    new_indices.extend(selected)
                    if old_skeleton:
                        new_maps.append(old_skeleton["maps"][group[5]])
            if not modified:
                continue
            if len(new_indices) != sum(group[4] for group in mesh["groups"]):
                raise ValueError("原生三角形覆盖发生变化")
            native.pad(gpu, 64)
            index_offset = len(gpu)
            encoded = np.asarray(new_indices, dtype="<u2" if layout["indexType"] == 0 else "<u4").tobytes()
            gpu.extend(encoded)
            new_layout = copy.deepcopy(layout)
            new_layout["raw"] = bytearray(layout["raw"])
            struct.pack_into("<I", new_layout["raw"], 392, len(new_indices))
            struct.pack_into("<II", new_layout["raw"], 424, index_offset, len(encoded))
            layouts.append(new_layout)
            mesh["layout"] = len(layouts) - 1
            mesh["slots"], mesh["groups"] = new_slots, new_groups
            if old_skeleton:
                new_skeleton = copy.deepcopy(old_skeleton)
                new_skeleton["maps"] = new_maps
                skeletons.append(new_skeleton)
                mesh["skeleton"] = len(skeletons) - 1
            proof.append(dict(mesh=mesh["index"], triangles=len(new_indices) // 3, partitions=len(new_groups)))
        if not proof and output_id == unit_id:
            return
        if output_id != unit_id:
            for material in optical_materials:
                self.original_material(material)
        for offset, items in ((88, [native.skeleton_bytes(item) for item in skeletons]), (92, [item["raw"] for item in layouts])):
            native.pad(main)
            struct.pack_into("<I", main, offset, len(main))
            main.extend(native.table(items))
        native.pad(main)
        struct.pack_into("<I", main, 100, len(main))
        table = bytearray(struct.pack("<I", len(meshes)) + bytes(len(meshes) * 8))
        for index, (mesh, bone) in enumerate(zip(meshes, parsed["bones"])):
            struct.pack_into("<I", table, 4 + index * 4, len(table))
            struct.pack_into("<I", table, 4 + len(meshes) * 4 + index * 4, bone)
            table.extend(native.mesh_bytes(mesh))
        main.extend(table)
        native.pad(main)
        struct.pack_into("<I", main, 112, len(main))
        slots = sorted(binding_map)
        main.extend(struct.pack("<I", len(slots)) + struct.pack("<" + "I" * len(slots), *slots) +
                    struct.pack("<" + "Q" * len(slots), *(binding_map[slot] for slot in slots)))
        if bytes(gpu[:len(original_gpu)]) != original_gpu:
            raise ValueError("原始顶点与索引数据发生变化")
        allowed = set(range(88, 96)) | set(range(100, 104)) | set(range(112, 116))
        if any(a != b and index not in allowed for index, (a, b) in enumerate(zip(original_main, main))):
            raise ValueError("原始 Unit 的保护字段发生变化")
        self.add(int(output_id, 16), UNIT, main, gpu, original_stream)
        self.source_units.append(dict(id=output_id, role=unit_role, path=unit_id[2:]))
        self.unit_reports.append(dict(unitId=output_id, sourceUnitId=unit_id, originalGpuPreserved=True, originalHeaderPreserved=True,
                                      reprojectedLodParts=reprojected,
                                      originalTrianglesExactlyOnce=True, originalUVsPreserved=True, meshes=proof,
                                      protectedOpticalTriangles=sum(int(mask.sum()) for mask in keep_optics.values()),
                                      protectedOpticalMaterials=[f"0x{value:016x}" for value in optical_materials]))

    def archive(self, *, reuse_segments=False):
        resources = sorted(self.resources.values(), key=lambda item: (item["type"], item["id"]))
        types = sorted({item["type"] for item in resources})
        counts = Counter(item["type"] for item in resources)
        start = 72 + len(types) * 32
        pm, ps, pg, rm, rg = native.align(start + len(resources) * 80), 0, 0, 0, 0
        rows = []
        for index, item in enumerate(resources):
            pm, ps, pg = native.align(pm), native.align(ps, 64), native.align(pg, 64)
            row = [item["id"], item["type"], pm, ps, pg, rm, rg, len(item["main"]), len(item["stream"]), len(item["gpu"]), 16, 64, index + 1]
            rows.append(row)
            pm, ps, pg = pm + row[7], ps + row[8], pg + row[9]
            rm, rg = rm + native.align(row[7], 256), rg + native.align(row[9], 256)
        main = bytearray(native.align(pm))
        main[:72] = gzip.decompress((core.APP / "engine/boot_header.gz").read_bytes())
        struct.pack_into("<II", main, 4, len(types), len(resources))
        struct.pack_into("<QQ", main, 32, rm, rg)
        for index, kind in enumerate(types):
            block = bytearray(gzip.decompress((core.APP / "engine/texture_type.gz").read_bytes()))
            struct.pack_into("<Q", block, 8, kind)
            struct.pack_into("<I", block, 16, counts[kind])
            main[72 + index * 32:104 + index * 32] = block
        for index, (resource, row) in enumerate(zip(resources, rows)):
            struct.pack_into("<7Q6I", main, start + index * 80, *row)
            main[row[2]:row[2] + len(resource["main"])] = resource["main"]
        package = self.root / "package"
        package.mkdir(exist_ok=True)
        core.atomic_write(package / PATCH, main)
        for key, column, suffix in (("stream", 3, ".stream"), ("gpu", 4, ".gpu_resources")):
            # A model-emitter patch adds only main data. The verified stream
            # and GPU payloads can be reused if all offsets and hashes match.
            if reuse_segments:
                continue
            with (package / (PATCH + suffix)).open("wb") as target:
                for resource, row in zip(resources, rows, strict=True):
                    self.cancel()
                    target.write(bytes(row[column] - target.tell()))
                    target.write(resource[key])
        report = validate_archive(main, (package / (PATCH + ".stream")).stat().st_size,
                                  (package / (PATCH + ".gpu_resources")).stat().st_size)
        core.atomic_write(self.root / "reports/archive_layout.json", core.json_bytes(report))
        return package


def mirror_reports(folder, identity):
    """Keep the small JSON reports and the worker log for later diagnosis; only bulky artifacts stay temporary."""
    if not isinstance(identity, str) or len(identity) != 32 or any(character not in "0123456789abcdef" for character in identity):
        return
    try:
        for path in sorted(Path(folder).glob("*.json")):
            core.atomic_write(core.DATA / "reports" / identity / path.name, path.read_bytes())
    except OSError:
        pass


def execute(request, root, progress, cancel):
    root = Path(root).resolve()
    if root != core.export_staging(request["jobId"]):
        raise ValueError("导出作业的临时路径无效")
    reports = root / "reports"
    try:
        cancel()
        plan = export_plan(request["project"], request.get("scope", "current"), request.get("excludedSharedUnits", ()),
                           request.get("repairCollapsedUV", False), request.get("originalQuality", False),
                           request.get("quality"))
        if not plan["canExport"]:
            raise ValueError("\n".join(issue["message"] for issue in plan["issues"]) or "请选择导出部件")
        return build(request, root, core.EXPORT_ROOT, plan, progress, cancel)
    finally:
        mirror_reports(reports, request.get("jobId"))
        shutil.rmtree(root, ignore_errors=True)


def build(request, root, destination, plan, progress, cancel, *, output_factory=NativeOutput):
    project = request["project"]
    for directory in ("source", "reports", "work", "textures", "package"):
        (root / directory).mkdir(parents=True, exist_ok=True)
    progress("inputs", "核对工程版本与图片素材", .05)
    for identity in core.project_image_hashes(project):
        cancel()
        if core.file_hash(core.image_path(identity)) != identity:
            raise ValueError("工程引用的图片哈希不一致，请重新导入该素材")
    core.atomic_write(root / "reports/export_plan.json", core.json_bytes(plan))
    preview = request.get("preview") or ""
    import base64
    if not preview or request.get("previewRevision") != project["revision"]:
        raise ValueError("请从当前工程重新生成装配预览")
    preview = base64.b64decode(preview.split(",")[-1], validate=True)
    with Image.open(io.BytesIO(preview)) as image:
        image.load()
        if image.format != "PNG" or image.width < 320 or image.height < 200:
            raise ValueError("请从当前工程重新生成装配预览")
    target_ids = {part["instanceId"] for part in plan["parts"]}
    native_output = output_factory(root, project, progress, cancel)
    native_output.repair_collapsed_uv = plan.get("repairCollapsedUV", False)
    native_output.quality = plan.get("quality", "2k")
    for item in plan["removedAttachments"]:
        native_output.empty_unit(item["exportUnitId"], item["templateUnitId"])
    units = defaultdict(list)
    for part in core.assembly(project)["parts"]:
        if part["instanceId"] in target_ids:
            units[part["exportUnitId"]].append(part)
    for index, (output_id, parts) in enumerate(units.items()):
        cancel()
        sources = {part["unitId"] for part in parts}
        if len(sources) != 1:
            raise ValueError("关联装备的共享配件款式冲突，请为两者选择相同款式")
        unit_id = next(iter(sources))
        progress("baking", f"正在处理模型 {index + 1}/{len(units)}", .08 + .67 * index / max(len(units), 1))
        native_output.build_unit(unit_id, parts, output_id)
    written = {row["unitId"] for row in native_output.unit_reports}
    if not written:
        raise ValueError("当前涂装未覆盖可绘制的表面，也没有需要替换的配件。")
    if written != set(plan["nativeUnits"]):
        plan["nativeUnits"] = sorted(written)
        plan["sharedImpact"] = core.shared_impact(written, project)
        plan["ejectedCasings"] = [item for item in plan["ejectedCasings"] if item["unitId"] in written]
        plan["ammoTargets"] = [item for item in plan.get("ammoTargets", []) if item["unitId"] in written]
        plan["parts"] = [item for item in plan["parts"] if item["exportUnitId"] in written]
        core.atomic_write(root / "reports/export_plan.json", core.json_bytes(plan))
    effects = casing_effects.patches(native_output, plan["ejectedCasings"])
    progress("native", "正在写入补丁", .79)
    native_output.archive()
    plan["exportedAnimations"] = [dict(layerId=identity, mode=mode) for identity, mode in plan["animatedLayers"].items()
                                  if identity in native_output.motion_layers]
    plan["uncoveredAnimations"] = sorted(set(plan["animatedLayers"]) - native_output.motion_layers)
    for name, data in (("source_units", native_output.source_units), ("material_profiles", native_output.profiles),
                       ("texture_encoding", native_output.texture_reports), ("unit_replacement", native_output.unit_reports),
                       ("source_manifest", native_output.hashes)):
        core.atomic_write(root / "reports" / (name + ".json"), core.json_bytes(data))
    plan["nativeUnitHashes"] = {f"0x{identity:016x}": unit_fingerprint(row[key] for key in ("main", "stream", "gpu"))
                                for (identity, kind), row in native_output.resources.items() if kind == UNIT}
    plan["importedMaterials"] = [f"0x{value:016x}" for value in sorted(native_output.preserved_materials)]
    plan["importedTextures"] = [f"0x{value:016x}" for value in sorted(native_output.preserved_textures)]
    # Materials imported from an external patch keep their original bytes and
    # may still reference base-game textures that the patch never carried (the
    # author's patch worked because the game supplies them). The standalone
    # verifier cannot resolve those references, so it is run once with
    # temporary stand-ins for exactly those missing ids, then the real package
    # is restored before it is zipped. Only the reference-existence check is
    # affected; every unit, material and shipped texture is still verified.
    external_textures = []
    for key, row in native_output.resources.items():
        if key[1] != MATERIAL:
            continue
        for texture in material_texture_bindings(row["main"]):
            if texture and (texture, TEXTURE) not in native_output.resources and texture not in external_textures:
                external_textures.append(texture)
    plan["externalTextureReferences"] = [f"0x{texture:016x}" for texture in external_textures]
    placeholder_keys = []
    if external_textures:
        template = min((row for key, row in native_output.resources.items() if key[1] == TEXTURE),
                       key=lambda row: len(row["gpu"]) + len(row["stream"]))
        for texture in external_textures:
            key = (texture, TEXTURE)
            native_output.resources[key] = dict(id=texture, type=TEXTURE, main=template["main"],
                                                 gpu=template["gpu"], stream=template["stream"])
            placeholder_keys.append(key)
        native_output.archive()
    cancel()
    progress("readback", "正在检查模型和贴图", .86)
    verifier = core.APP / "engine/verify_weapon.exe"
    process = subprocess.Popen([str(verifier), str(root)], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        while process.poll() is None:
            cancel()
            time.sleep(.1)
        stdout, stderr = process.communicate()
    except Exception:
        process.kill()
        process.communicate()
        raise
    if process.returncode:
        raise ValueError("原生独立回读失败 " + stderr.decode("utf-8", "replace")[-3000:])
    if placeholder_keys:
        for key in placeholder_keys:
            native_output.resources.pop(key, None)
        native_output.archive()
    if not effects:
        native_output.resources.clear()
    if effects:
        # The bundled verifier supports Unit, material and texture only.
        # Verify those first, then compare every verified payload in the
        # expanded archive and follow the emitter bindings in the final ZIP.
        cancel()
        progress("effects", "核对抛壳特效与材质引用", .92)
        package = root / "package"
        before = (package / PATCH).read_bytes()
        segments = [package / (PATCH + suffix) for suffix in (".gpu_resources", ".stream")]
        fingerprints = [core.file_hash(path) for path in segments]
        for pid, raw in effects.items():
            native_output.add(pid, casing_effects.PARTICLES, raw)
        native_output.archive(reuse_segments=True)
        native_output.resources.clear()
        casing_effects.check_preserved(before, (package / PATCH).read_bytes())
        if fingerprints != [core.file_hash(path) for path in segments]:
            raise ValueError("抛壳特效写入后贴图或模型数据发生变化")
    for item in native_output.texture_reports:
        item["decodedAllMips"] = True
    core.atomic_write(root / "reports/texture_encoding.json", core.json_bytes(native_output.texture_reports))
    cancel()
    progress("packaging", "校验预览、来源和安装包", .95)
    return package_verified_export(request, root, destination, plan, preview, native_output.hashes, cancel,
                                   profiles=native_output.profiles)


def publish_archive(pending, destination, name, cancel):
    # Keep the handoff on the destination volume so the final ZIP appears in one step.
    destination.mkdir(parents=True, exist_ok=True)
    handoff = destination / ("." + pending.parent.name + ".pending")
    output = handoff.open("xb")
    try:
        with output, pending.open("rb") as source:
            for chunk in iter(lambda: source.read(1 << 22), b""):
                cancel()
                output.write(chunk)
            output.flush()
            os.fsync(output.fileno())
        for index in count(1):
            cancel()
            suffix = "" if index == 1 else f"_{index}"
            final = destination / (name + suffix + ".zip")
            try:
                if os.name == "nt":
                    handoff.rename(final)
                else:
                    os.link(handoff, final)
            except FileExistsError:
                continue
            return final
    finally:
        handoff.unlink(missing_ok=True)


def verify_optical_faces(raw, unit, guards, target):
    """Verify protected faces including duplicate indices and original slot/material ownership."""
    total = 0
    for mid in {key[0] for key in guards}:
        before, after = raw["meshes"][mid], unit["meshes"][mid]
        if after["slots"][:len(before["slots"])] != before["slots"]:
            raise ValueError("瞄具原始材质槽顺序发生变化")
        expected, drawn = Counter(), Counter()
        for parsed, mesh, counter in ((raw, before, expected), (unit, after, drawn)):
            for i, group in enumerate(mesh["groups"]):
                slot = mesh["slots"][group[0]]
                material = parsed["materials"][slot]
                if parsed is raw:
                    selected = guards.get((mid, i))
                    if selected is None or not selected.any():
                        continue
                elif slot not in before["slots"]:
                    continue
                indices = group_indices(parsed, mesh, i).astype(np.int64) + group[1]
                if parsed is raw:
                    indices = indices[selected]
                counter.update((slot, material, *tri) for tri in indices.tolist())
        if expected - drawn:
            raise ValueError(f"导出的瞄具视窗被涂装材质覆盖 {target}，网格 {mid}")
        total += sum(expected.values())
    return total


def verify_optics(archive, project, parts, cancel):
    """Match every protected face to its source slot in the shipped index buffer."""
    sources = {q["exportUnitId"]: q["unitId"] for q in parts if q.get("role") == "optic"}
    if not sources:
        return []
    main = archive.read(PATCH)
    rows = casing_effects.index(main)
    checked = []
    with archive.open(PATCH + ".gpu_resources") as gpu:
        for target, source in sources.items():
            cancel()
            path = core.pack_for(project) / "native/unit" / (source[2:] + ".unit.main")
            source_main = path.read_bytes()
            raw = native.parse(source_main, path.with_suffix(".gpu").read_bytes())
            descriptor = core.model(source, project)
            coverage = descriptor["coverage"]
            guards = protected_optics(raw, descriptor, bones(source_main, {}))
            if not guards:
                continue
            row = rows[int(target, 16), UNIT]
            gpu.seek(row[4])
            unit = native.parse(main[row[2]:row[2]+row[7]], gpu.read(row[9]))
            plane = optical_plane(core.pack_for(project), coverage)
            parents = set()
            if source == highpower.UNIT:
                highpower.require_plane(highpower.HOUSING, plane)
            if plane:
                for mid in {r["mesh"] for r in coverage if "optic" in r["roles"]}:
                    mesh = unit["meshes"][mid]
                    for group in mesh["groups"]:
                        child = unit["materials"][mesh["slots"][group[0]]]
                        if child in raw["materials"].values() or not group[4]:
                            continue
                        child_row = rows.get((child, MATERIAL))
                        if not child_row or child_row[7] < 32:
                            raise ValueError("安装包缺少瞄具外壳材质")
                        child_main = main[child_row[2]:child_row[2]+child_row[7]]
                        bound = highpower.paint_bindings(child_main, emissive=True)
                        if any((tex, TEXTURE) not in rows for tex in bound.values()):
                            raise ValueError("瞄具外壳材质缺少涂装贴图")
                        parent = struct.unpack_from("<Q", child_main, 24)[0]
                        if parent in parents:
                            continue
                        parent_row = rows.get((parent, MATERIAL))
                        if not parent_row or not parent_row[9]:
                            raise ValueError("安装包缺少瞄具视窗裁剪程序")
                        gpu.seek(parent_row[4])
                        code = gpu.read(parent_row[9])
                        programs = list(native_shader.programs(code))
                        native_shader.verify_compact_links(code, programs)
                        native_optics.verify(programs, plane)
                        parents.add(parent)
            total = verify_optical_faces(raw, unit, guards, target)
            checked.append(dict(unit=target, source=source, protectedFaces=total, aperture=plane,
                                clippedParents=[f"0x{key:016x}" for key in sorted(parents)]))
    return checked


def verify_frame_bindings(item, material, parents, payload):
    """Trace each child back to its exact frame recipe and texture sizes."""
    parent = struct.unpack_from("<Q", material, 24)[0]
    expected = item["flipbook"]
    layout=native_flipbook.detail_layout(expected)
    if layout and layout[0]!=item["frameSide"]:
        raise ValueError("动图精细图集分辨率与材质不一致")
    if parent not in parents or parents[parent]["shaderProfile"].get("profile") != expected:
        raise ValueError("动图帧表和父材质不一致")
    light_values = native_flipbook.read_light_fields(material)
    if (parent != int(item["animatedParent"],16) or
            light_values != dict(zip(native_flipbook.LIGHT_FIELDS,
                (float(np.float32(item["emissionScale"])),1.,1.,1.,3.),strict=True))):
        raise ValueError("动图子材质的父级、发光倍率或采样设置不匹配")
    for slot, texture in highpower.paint_bindings(material, emissive=True).items():
        if texture != int(item["frameBindings"][str(slot)], 16):
            raise ValueError("动图贴图引用不匹配")
        header = payload(texture, TEXTURE)
        if len(header) != 340 or header[192:196] != b"DDS ":
            raise ValueError("动图贴图头部损坏")
        if slot == thin("normal") or (slot == motion.LIGHT_TEXTURE and not item["emissionScale"]):
            continue
        side = item["frameSide"]
        cols, rows = flipbook_detail.grid_size(expected[1:3],layout)
        width,height = flipbook_detail.cell_size(side,layout)
        if slot == native_flipbook.MRA and native_flipbook.shared_mra(expected):
            cols = rows = 1
        nx,ny = native_flipbook.light_layout(expected) if slot == motion.LIGHT_TEXTURE else (1,1)
        if (struct.unpack_from("<II", header, 204) != (rows*height*ny, cols*width*nx)
                or (min(width,height) >> native_shader.u32(header,8)) < 4):
            raise ValueError("动图常驻层或图集尺寸错误")


def verify_lighting(archive, profiles, cancel):
    """Follow the final ZIP's draw slots, child bindings and shared shader records."""
    parents = {int(p["id"], 16): p for p in profiles if "shaderProfile" in p}
    if not parents:
        return []
    main = archive.read(PATCH)
    rows = casing_effects.index(main)

    def payload(identity, kind):
        row = rows.get((identity, kind))
        if not row or not row[7]:
            raise ValueError(f"安装包缺少光效依赖 {identity:016x}")
        return main[row[2]:row[2] + row[7]]

    drawn = set()
    for identity, kind in rows:
        if kind == UNIT:
            unit = native.parse(payload(identity, kind), b"")
            drawn.update(unit["materials"][mesh["slots"][group[0]]] for mesh in unit["meshes"]
                         for group in mesh["groups"] if group[4])
    children = Counter()
    for item in profiles:
        if not item.get("emissionParent"):
            continue
        identity = int(item["id"], 16)
        material = payload(identity, MATERIAL)
        parent = struct.unpack_from("<Q", material, 24)[0]
        count = native_shader.u32(material, 64)
        keys = struct.unpack_from(f"<{count}I", material, 136)
        textures = struct.unpack_from(f"<{count}Q", material, 136 + count * 4)
        light = textures[keys.index(motion.LIGHT_TEXTURE)]
        if item.get("flipbook"):
            verify_frame_bindings(item, material, parents, payload)
        if item.get("emissionScale", 0) > 0 and parent in parents:
            profile = parents[parent]["shaderProfile"]
            if profile.get("positionProjection") is not None:
                raise ValueError("发光图层意外替换了原生底色坐标")
            if not item.get("animatedParent") and parent != motion.SURFACE_PARENT:
                if item.get("steadyTag") and profile.get("steadyTag"):
                    if native_shader.u32(payload(light, TEXTURE), 320) != 71:
                        raise ValueError("常亮遮罩必须使用不透明的 BC1 纹理")
                elif not (profile.get("aperture") and not profile["profile"][-1]):
                    raise ValueError("静态发光缺少独立常亮程序")
        if (identity not in drawn or parent not in parents or parent != int(item["emissionParent"], 16)
                or light != int(item["emissionTexture"], 16) or payload(light, TEXTURE)[192:196] != b"DDS "):
            raise ValueError(f"安装包光效材质与模型或贴图不匹配 {identity:016x}")
        children[parent] += 1

    checked = []
    with archive.open(PATCH + ".gpu_resources") as gpu:
        for identity in sorted(parents, key=lambda key: rows[key, MATERIAL][4]):
            cancel()
            row = rows[identity, MATERIAL]
            material = payload(identity, MATERIAL)
            gpu.seek(row[4])
            raw = gpu.read(row[9])
            info = parents[identity]
            profile = info["shaderProfile"]
            if (not children[identity] or native_shader.u32(material, 16) != len(raw)
                    or hashlib.sha256(raw).hexdigest() != info["shaderSha256"]
                    or native_shader.u32(raw, 4) != identity >> 32):
                raise ValueError(f"安装包光效程序回读不一致 {identity:016x}")
            groups = list(native_shader.programs(raw))
            shared = 0
            native_uv = 0
            aperture_passes = native_optics.verify(groups) if profile.get("aperture") else 0
            steady_passes = motion.verify_steady_tag(groups) if profile.get("steadyTag") else 0
            if profile.get("stockParent") and info["shaderSha256"] != profile["originalSha256"]:
                raise ValueError("原生静态发光程序已被改写")
            if profile["originalSha256"] == motion.COMPACT_SURFACE_SHA256:
                shared = native_shader.verify_compact_links(raw, groups)
                if profile.get("positionProjection") is None:
                    native_uv = motion.verify_native_coordinates(groups)
            checked.append(dict(parent=info["id"], materials=children[identity], programs=len(groups),
                                sharedStages=shared, sampling=profile["boundedSampling"], nativeUVPasses=native_uv,
                                aperturePasses=aperture_passes, steadyPasses=steady_passes,
                                stockParent=bool(profile.get("stockParent"))))
    return checked


def package_verified_export(request, root, destination, plan, preview, source_hashes, cancel, *, profiles=()):
    project = request["project"]
    package = root / "package"
    patches = (PATCH, PATCH + ".stream", PATCH + ".gpu_resources")
    patch_hashes = {name: core.file_hash(package / name) for name in patches}
    core.atomic_write(package / "preview.png", preview)
    manifest = dict(format="HD2WeaponPaintMod", softwareVersion=core.VERSION, projectId=project["projectId"],
                    revision=project["revision"], assetLocks=project["assetLocks"], scope=plan["scope"],
                    nativeUnits=plan["nativeUnits"], sharedImpact=plan["sharedImpact"], ejectedCasings=plan["ejectedCasings"],
                    ammoTargets=plan.get("ammoTargets", []),
                    selectedAttachments=plan["selectedAttachments"], patchHashes=patch_hashes,
                    previewSource="离线工作台预览", validation="independent_native_readback", gameTested=False,
                    editableProjectIncluded=False)
    manifest["nativeUnitHashes"] = plan.get("nativeUnitHashes", {})
    manifest["excludedSharedUnits"] = plan.get("excludedSharedUnits", [])
    if plan.get("repairCollapsedUV"):
        manifest["repairCollapsedUV"] = True
    if plan.get("nativeTrial"):
        manifest["nativeTrial"] = plan["nativeTrial"]
    if plan["animatedLayers"]:
        manifest["lightingExport"] = dict(mode="native", gameplayClock="global_viewport.time",
                                          armoryPreview="first_frame" if "flipbook" in plan["animatedLayers"].values() else "lit",
                                          animationLayers=plan["exportedAnimations"], uncoveredLayers=plan["uncoveredAnimations"])
    core.atomic_write(package / "mod_manifest.json", core.json_bytes(manifest))
    instructions = "武器涂装工具生成的 MOD\n\n退出游戏后，用 MOD 管理器导入本压缩包。如有旧版，请用本包替换。\n"
    if plan["selectedAttachments"]:
        instructions += "本工程使用的配件有" + "、".join(item["label"] for item in plan["selectedAttachments"]) + "。\n"
    if len(plan["sharedImpact"]) > 1:
        instructions += "其他装备使用同一模型时，也会显示该部件的涂装。\n"
    if manifest["excludedSharedUnits"]:
        instructions += "此次导出省略了下列共享模型，由原装或其他已启用的 MOD 提供。预览图展示完整工程。\n" + "、".join(manifest["excludedSharedUnits"]) + "\n"
    if plan.get("nativeTrial"):
        instructions += "此包用于 SMG-32 训斥的后握把发光测试。对照包与呼吸包应轮流启用。预览展示亮灯时的部件与颜色。\n"
    if "flipbook" in plan["animatedLayers"].values():
        instructions += "动图按场景时钟播放，军械库与预览采用首帧。有限循环可能在装备出现前已播完。\n"
    elif plan["exportedAnimations"]:
        instructions += "军械库和预览图显示常亮效果，任务中播放灯光动画。\n"
    instructions += "预览图由工作台生成。此包经过离线检查，未在游戏内验证。\n"
    core.atomic_write(package / "使用说明.txt", instructions.encode("utf-8-sig"))
    stem = package_name(request.get("packageName")) or core.safe_name(project["name"])
    pending = root / "verified.zip.pending"
    members = (*patches, "preview.png", "mod_manifest.json", "使用说明.txt")
    with zipfile.ZipFile(pending, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=3, allowZip64=True) as archive:
        for name in sorted(members):
            cancel()
            path = package / name
            info = zipfile.ZipInfo(name, core.ZIP_TIME)
            info.file_size = path.stat().st_size
            info.compress_type = zipfile.ZIP_DEFLATED
            info._compresslevel = 3
            info.external_attr = 0o644 << 16
            with archive.open(info, "w", force_zip64=info.file_size > zipfile.ZIP64_LIMIT) as target, path.open("rb") as source:
                for chunk in iter(lambda: source.read(1 << 22), b""):
                    cancel()
                    target.write(chunk)
    with zipfile.ZipFile(pending) as archive:
        isolation = highpower.verify_package(archive, PATCH, core.pack_for(project), plan, profiles, cancel)
        checked_lighting = verify_lighting(archive, profiles, cancel)
        checked_optics = verify_optics(archive, project, plan.get("parts", ()), cancel)
        checked_effects = casing_effects.verify_package(archive.read(PATCH), plan["ejectedCasings"],
                                                       core.pack_for(project)) if plan["ejectedCasings"] else []
        if sorted(archive.namelist()) != sorted(members):
            raise ValueError("安装包文件清单不一致")
        with Image.open(io.BytesIO(archive.read("preview.png"))) as preview_image:
            preview_image.load()
            if preview_image.format != "PNG":
                raise ValueError("安装包预览格式不一致")
        for member in members:
            cancel()
            if member in patch_hashes:
                with archive.open(member) as handle:
                    if hashlib.file_digest(handle, "sha256").hexdigest() != patch_hashes[member]:
                        raise ValueError("打包后补丁哈希不一致")
            elif member != "preview.png":
                archive.read(member)
    for row in source_hashes:
        if core.file_hash(row["source"]) != row["sha256"] or core.file_hash(root / row["copy"]) != row["sha256"]:
            raise ValueError("制作来源哈希发生变化")
    final = publish_archive(pending, destination, stem, cancel)
    pending.unlink()
    report = dict(status="passed", zipPath=str(final), pngDecoded=True, patchHashesPreserved=True,
                  verifiedCasingEffects=checked_effects, verifiedLighting=checked_lighting, verifiedOptics=checked_optics,
                  armoryIsolation=isolation,
                  uncoveredAnimations=plan.get("uncoveredAnimations", []),
                  projectIncluded=False, sourceHashesUnchanged=True, gameTested=False,
                  patchBytes=sum((package / member).stat().st_size for member in patches), zipBytes=final.stat().st_size)
    # ZIPs in the export folder are historical copies, not an installation list.
    core.atomic_write(root / "reports/delivery_audit.json", core.json_bytes(report))
    return dict(path=str(final), relativePath=final.relative_to(core.INSTALL).as_posix(),
                revision=project["revision"], audit=report)
