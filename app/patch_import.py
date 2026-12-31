"""Import external (partial) HD2 patch containers as a merged workbench asset pack.

An external patch only contains the resources the author changed.  Everything
else (stock materials, stock textures, stock parent materials, sockets) is
resolved from the installed stock pack at runtime.  This module merges the two
into a full, immutable workbench asset pack and creates a project locked to it.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
import shutil
import struct
import subprocess
import tempfile
import uuid
from collections import Counter
from pathlib import Path

from compute_runtime import np
import studio_core as core
import native_writer as native
from weapon_assets import bones, read_group, read_group_normals, make_quads

UNIT = 0xE0A48D0BE9A7453F
MATERIAL = 0xEAC0B497876ADEDF
TEXTURE = 0xCD4238C6A0C69E32
BONES = 0x18DEAD01056B72E9
STATE_MACHINE = 0xA486D4045106165C
PATCH_MAGIC = bytes.fromhex("110000f0")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file_sha(path: Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def parse_container(main: bytes, gpu: bytes = b"", stream: bytes = b"") -> dict:
    """Parse a `.patch_0` container (same layout as `archive_layout.py`)."""
    if len(main) < 72 or main[:4] != PATCH_MAGIC:
        raise ValueError("不支持的补丁容器版本")
    nt, nf = struct.unpack_from("<II", main, 4)
    if not (0 < nt <= 1024 and 0 < nf <= 1000000):
        raise ValueError("补丁容器资源计数无效")
    table_end = 72 + nt * 32 + nf * 80
    if table_end > len(main):
        raise ValueError("补丁容器文件表不完整")
    types = [struct.unpack_from("<IIQ4I", main, 72 + i * 32) for i in range(nt)]
    rows = [struct.unpack_from("<7Q6I", main, 72 + nt * 32 + i * 80) for i in range(nf)]
    resources = {}
    for row in rows:
        rid, rtype, off_m, off_s, off_g, _, _, len_m, len_s, len_g, _, _, order = row
        pieces = (
            main[off_m:off_m + len_m] if len_m else b"",
            stream[off_s:off_s + len_s] if len_s else b"",
            gpu[off_g:off_g + len_g] if len_g else b"",
        )
        if tuple(map(len, pieces)) != (len_m, len_s, len_g):
            raise ValueError(f"补丁资源数据越界 {rid:016x}")
        resources[(rid, rtype)] = dict(main=pieces[0], stream=pieces[1], gpu=pieces[2], order=order)
    return dict(types=types, rows=rows, resources=resources)


def read_patch_files(files: dict[str, bytes]) -> dict:
    """`files` maps base file name to raw bytes (primary, .gpu_resources, .stream)."""
    main_name = next((name for name in files if not name.endswith((".gpu_resources", ".stream"))), None)
    if main_name is None:
        raise ValueError("补丁缺少 .patch_0 主文件")
    gpu = files.get(main_name + ".gpu_resources", b"")
    stream = files.get(main_name + ".stream", b"")
    return parse_container(files[main_name], gpu, stream)


def read_patch_path(path) -> dict:
    path = Path(path)
    files = {path.name: path.read_bytes()}
    for suffix in (".gpu_resources", ".stream"):
        side = path.with_name(path.name + suffix)
        if side.is_file():
            files[side.name] = side.read_bytes()
    return read_patch_files(files)


def _copy_hardlink(src: str, dst: str):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _clone_pack(source: Path, target: Path):
    if target.exists():
        shutil.rmtree(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, target, copy_function=_copy_hardlink)


def _replace_file(path: Path, data: bytes):
    """Replace a hard-linked file without touching the original stock inode."""
    path.parent.mkdir(parents=True, exist_ok=True)
    core.atomic_write(path, data)


def _remove_file(path: Path):
    try:
        path.unlink()
    except FileNotFoundError:
        pass


def _shader_name(catalog, key_int):
    names = catalog.get("shaderVariables", {})
    return names.get(str(int(key_int))) or names.get(str(int(key_int) & 0xFFFFFFFF))


def _material_texture_slots(main: bytes):
    """Return [(shader_key, texture_id)] for a material's texture binding table."""
    if len(main) < 136:
        return []
    nt = struct.unpack_from("<I", main, 64)[0]
    if nt > 4096 or 136 + nt * 12 > len(main):
        return []
    return [(struct.unpack_from("<I", main, 136 + i * 4)[0],
             struct.unpack_from("<Q", main, 136 + nt * 4 + i * 8)[0]) for i in range(nt)]


def _texture_info(main: bytes):
    if len(main) < 340 or main[192:196] != b"DDS ":
        return None
    height, width = struct.unpack_from("<II", main, 204)
    count = struct.unpack_from("<I", main, 220)[0]
    fmt = struct.unpack_from("<I", main, 320)[0]
    return dict(width=width, height=height, count=count, format=fmt)


def _texture_dds(entry: dict) -> bytes:
    """Assemble a plain DDS from the patch texture resource."""
    main, gpu, stream = entry["main"], entry["gpu"], entry["stream"]
    if len(main) < 340 or main[192:196] != b"DDS ":
        raise ValueError("补丁中的纹理模板头部无效")
    body = stream if stream else gpu
    return main[192:340] + body


class _TexDecoder:
    def __init__(self):
        self._dir = None
        self._cache = {}

    def __enter__(self):
        self._dir = Path(tempfile.mkdtemp(dir=core.DATA / "tmp", prefix="patch-tex-"))
        return self

    def __exit__(self, *exc):
        if self._dir:
            shutil.rmtree(self._dir, ignore_errors=True)

    def decode(self, entry: dict) -> bytes:
        """Decode a patch texture resource into PNG bytes (BC7 via texconv)."""
        key = (_sha256(entry["main"]), _sha256(entry["gpu"]), _sha256(entry["stream"]))
        if key in self._cache:
            return self._cache[key]
        dds = _texture_dds(entry)
        stem = uuid.uuid4().hex
        dds_path = self._dir / (stem + ".dds")
        dds_path.write_bytes(dds)
        exe = core.APP / "engine/texconv.exe"
        result = subprocess.run([str(exe), "-ft", "png", "-y", "-o", str(self._dir), str(dds_path)],
                                env={**os.environ, "TEMP": str(self._dir), "TMP": str(self._dir)},
                                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        png_path = self._dir / (stem + ".png")
        if result.returncode or not png_path.is_file():
            raise ValueError("补丁纹理解码失败 " + result.stderr.decode("utf-8", "replace")[-300:])
        data = png_path.read_bytes()
        self._cache[key] = data
        return data


def _pick_preview_channels(material_main: bytes, catalog: dict, patch_textures: set[int]):
    """Choose base/normal/data textures among the local (patched) textures."""
    local = [(key, tex) for key, tex in _material_texture_slots(material_main) if tex in patch_textures]
    chosen = {}
    for key, tex in local:
        name = (_shader_name(catalog, key) or "").lower()
        if "normal" in name or name == "nar":
            chosen.setdefault("normal", tex)
        elif "albedo" in name or "diffuse" in name or "base" in name:
            chosen.setdefault("base", tex)
        elif "illuminate" in name or "mra" in name or "metal" in name or "rough" in name or "mask" in name:
            chosen.setdefault("mra", tex)
    rest = [tex for _, tex in local if tex not in chosen.values()]
    for name in ("base", "normal", "mra"):
        if name not in chosen and rest:
            chosen[name] = rest.pop(0)
    return chosen


def write_preview_material(pack: Path, catalog: dict, preview_manifest: dict, unit_id: str,
                           material_id: str, material_main: bytes, patch_textures: dict,
                           decoder: _TexDecoder):
    """Create preview/materials.json entry + PNGs for a patched material."""
    key = f"{unit_id[2:]}_{material_id}"
    chosen = _pick_preview_channels(material_main, catalog, set(patch_textures))
    if not chosen:
        return None
    files = {}
    size = 1024
    for channel in ("base", "normal", "mra"):
        tex = chosen.get(channel)
        if tex is None:
            continue
        entry = patch_textures.get(tex)
        if entry is None:
            continue
        png = decoder.decode(entry)
        name = f"{key}_{channel}.png"
        _replace_file(pack / "preview" / name, png)
        files[channel] = name
        info = _texture_info(entry["main"])
        if info:
            size = max(size, info["width"])
        catalog.setdefault("previewMaterialHashes", {})[name] = _sha256(png)
    # Fill missing channels with a small neutral texture so live-surfaces.js always has all keys.
    if set(files) != {"base", "normal", "mra"}:
        neutral = _neutral_png_bytes()
        for channel in ("base", "normal", "mra"):
            if channel not in files:
                name = f"{key}_{channel}.png"
                _replace_file(pack / "preview" / name, neutral)
                files[channel] = name
                catalog.setdefault("previewMaterialHashes", {})[name] = _sha256(neutral)
    preview_manifest[key] = dict(files=files, size=size,
                                 sourceMaterial=f"HD2 Mat imported 0x{material_id}",
                                 originalShader=True, normalEncodingCorrect=True, wrappedUVIsolated=True)
    return key


def _neutral_png_bytes() -> bytes:
    from PIL import Image
    import io
    image = Image.new("RGBA", (4, 4), (128, 128, 255, 255))
    buf = io.BytesIO()
    image.save(buf, "PNG")
    return buf.getvalue()


def _write_model_files(pack: Path, unit_id: str, descriptor: dict, parts_arrays: dict):
    unit_hex = unit_id[2:]
    json_bytes = core.json_bytes(descriptor)
    bin_bytes = bytearray()
    arrays = {}
    for part in descriptor["parts"]:
        key = part["componentId"]
        info = parts_arrays[key]
        arrays[key + "_positions"] = info["positions"]
        arrays[key + "_uvs"] = info["uvs"]
        arrays[key + "_refs"] = info["refs"]
        arrays[key + "_representative"] = info["representative"]
        positions = info["positions"][info["representative"]].reshape(-1, 3)
        normals = info["normals"][info["representative"]].reshape(-1, 3)
        uvs = info["uvs"][info["representative"]].reshape(-1, 2)
        render = np.concatenate((positions, normals, uvs), axis=1).astype("<f4", copy=False)
        if len(render) * 8 != part["count"] * 8:
            raise ValueError("预览顶点缓冲长度不一致")
        bin_bytes.extend(render.tobytes())
    _replace_file(pack / "models" / (unit_hex + ".json"), json_bytes)
    _replace_file(pack / "models" / (unit_hex + ".bin"), bytes(bin_bytes))
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    npz_bytes = buf.getvalue()
    _replace_file(pack / "models" / (unit_hex + ".npz"), npz_bytes)
    return {"json": _sha256(json_bytes), "bin": _sha256(bytes(bin_bytes)), "npz": _sha256(npz_bytes)}


def _build_unit_descriptor(parsed: dict, unit_id: str, source_main: bytes, source_gpu: bytes,
                           stock_descriptor: dict | None, preview_manifest: dict,
                           preview_key_for, builder_revision: str):
    """Create a single-part descriptor covering the patched unit's high mesh.

    `preview_key_for(material_hex)` returns the preview material key for the
    workbench (stock preview key or the imported preview key).
    """
    unit_hex = unit_id[2:]
    bone_list = bones(source_main, {})
    meshes = parsed["meshes"]
    if not meshes:
        raise ValueError("补丁 Unit 没有网格")
    # Prefer the stock high mesh when the unit is a stock weapon, else the
    # mesh with the largest triangle count.
    def triangle_count(mesh):
        if mesh["layout"] < 0:
            return 0
        return sum(group[4] for group in mesh["groups"]) // 3
    high_index = None
    if stock_descriptor:
        candidate = stock_descriptor.get("highMesh")
        if isinstance(candidate, int) and 0 <= candidate < len(meshes) and triangle_count(meshes[candidate]) > 0:
            high_index = candidate
    if high_index is None:
        high_index = max(range(len(meshes)), key=lambda i: triangle_count(meshes[i]))
    high_mesh = meshes[high_index]

    slot_to_material = {slot: f"{mat:016x}" for slot, mat in parsed["materials"].items()}
    parts = []
    arrays = {}
    offset = 0
    material_groups = []
    all_positions, all_normals, all_uvs, all_refs = [], [], [], []
    for group_index, group in enumerate(high_mesh["groups"]):
        if group[4] <= 0:
            continue
        positions, uvs, _ = read_group(parsed, high_mesh, group_index, bone_list, skin_names=False)
        normals = read_group_normals(parsed, high_mesh, group_index, bone_list)
        tri_count = len(positions)
        all_positions.append(positions)
        all_normals.append(normals)
        all_uvs.append(uvs)
        all_refs.append(np.column_stack((np.full(tri_count, high_index), np.full(tri_count, group_index),
                                         np.arange(tri_count))).astype(np.int32))
        material = slot_to_material.get(high_mesh["slots"][group[0]], "0000000000000000")
        material_groups.append(dict(start=offset, count=tri_count * 3, material=material,
                                    previewMaterial=preview_key_for(material)))
        offset += tri_count * 3
    if not all_positions:
        raise ValueError("补丁 Unit 的高模网格为空")
    positions = np.concatenate(all_positions).astype(np.float32)
    normals = np.concatenate(all_normals).astype(np.float32)
    uvs = np.concatenate(all_uvs).astype(np.float32)
    refs = np.concatenate(all_refs).astype(np.int32)
    representative = np.arange(len(positions), dtype=np.int32)
    count = len(positions) * 3
    flat = positions.reshape(-1, 3)
    bounds = [flat.min(0).tolist(), flat.max(0).tolist()]
    quads, regions, report = make_quads(positions)
    # Build one import component.  Fine-grained face links are not present in
    # an external patch; quads are used only for workbench selection geometry.
    part = dict(componentId="body", role="receiver", label="导入模型", offset=0, count=count,
                materialGroups=material_groups, quads=quads, regions=regions,
                ammoInstances=[], surfaceRole="opaque", bounds=bounds, quadReport=report,
                lodLinks=False)
    parts.append(part)
    arrays["body"] = dict(positions=positions, normals=normals, uvs=uvs, refs=refs,
                          representative=representative)

    # Coverage rows for all drawn meshes that carry visible materials.  Use the
    # single "body" role so reprojection and export can map every LOD.
    coverage = []
    for mesh_index, mesh in enumerate(meshes):
        if mesh["layout"] < 0 or not mesh["groups"]:
            continue
        tris = sum(group[4] for group in mesh["groups"]) // 3
        # The two 12-triangle helper meshes (shadow/collision) keep original slots.
        if tris <= 24 and mesh["skeleton"] < 0:
            continue
        for group_index, group in enumerate(mesh["groups"]):
            if group[4] <= 0:
                continue
            tri_count = group[4] // 3
            material = slot_to_material.get(mesh["slots"][group[0]], "0000000000000000")
            coverage.append(dict(mesh=mesh_index, group=group_index, material=material,
                                 roles=["body"] * tri_count, bones=[], ammoLabels=[]))
    sockets = dict((stock_descriptor or {}).get("sockets", {}))
    descriptor = dict(unitId=unit_id, path=unit_hex, assetRevision=builder_revision, builderVersion=1,
                      highMesh=high_index, highMeshes=[high_index], parts=parts, sockets=sockets,
                      sourceHashes=dict(main=_sha256(source_main),
                                        gpu=_sha256(source_gpu) if source_gpu else ""),
                      coverage=coverage, meshProofs=[], previewNormals=None,
                      paintPartition=dict(build=27243501, method="imported_patch"))
    return descriptor, arrays


def import_patch_bytes(files: dict[str, bytes], *, label: str | None = None) -> dict:
    """Merge a partial patch into a workbench asset pack and return a project."""
    with core.LOCK:
        patch = read_patch_files(files)
        resources = patch["resources"]
        units = [(rid, entry) for (rid, rtype), entry in resources.items() if rtype == UNIT]
        materials = {(f"0x{rid:016x}"): entry for (rid, rtype), entry in resources.items() if rtype == MATERIAL}
        textures = {rid: entry for (rid, rtype), entry in resources.items() if rtype == TEXTURE}
        if not units:
            raise ValueError("补丁中没有 Unit 资源")
        if not materials:
            raise ValueError("补丁中没有材质资源")

        stock_root = core.BUILTIN
        if not stock_root.is_dir():
            raise ValueError("请先准备本机游戏资源")

        # Pick a stable identity for the imported pack.
        unit_ids = [f"0x{rid:016x}" for rid, _ in units]
        primary_unit = unit_ids[0]
        pack_id = "imported" + primary_unit[2:10]
        existing = [p for p in (core.DATA / "assets/installed" / pack_id).glob("*") if p.is_dir()] \
            if (core.DATA / "assets/installed" / pack_id).is_dir() else []
        version = "1"
        if existing:
            nums = [int(p.name) for p in existing if p.name.isdigit()]
            version = str(max(nums) + 1 if nums else 1)
        # Build in a private staging directory on the same volume as DATA.
        staging = core.DATA / "tmp" / ("patch-import-" + uuid.uuid4().hex)
        pack = staging / "pack"
        staging.mkdir(parents=True)
        try:
            _clone_pack(stock_root, pack)
            stock_catalog = json.loads((pack / "catalog.json").read_text(encoding="utf-8"))
            stock_manifest = json.loads((pack / "asset_manifest.json").read_text(encoding="utf-8"))
            preview_manifest = json.loads((pack / "preview/materials.json").read_text(encoding="utf-8"))

            changed_files = {}
            deleted_files = []

            # 1. Overlay native resources from the patch.
            for (rid, rtype), entry in resources.items():
                if rtype == UNIT:
                    folder, stem = pack / "native/unit", f"{rid:016x}.unit"
                elif rtype == MATERIAL:
                    folder, stem = pack / "native/material", f"{rid:016x}.material"
                elif rtype == TEXTURE:
                    folder, stem = pack / "native/texture", f"{rid:016x}.texture"
                else:
                    continue
                for suffix, data in (("main", entry["main"]), ("gpu", entry["gpu"]), ("stream", entry["stream"])):
                    target = folder / f"{stem.split('.')[0]}.{stem.split('.')[1]}.{suffix}"
                    rel = target.relative_to(pack).as_posix()
                    if data:
                        _replace_file(target, data)
                        changed_files[rel] = _sha256(data)
                    else:
                        if target.exists():
                            _remove_file(target)
                            deleted_files.append(rel)

            # 2. Overlay patch textures and decode them for preview materials.
            catalog = stock_catalog
            preview_materials = {}
            preview_files = {}
            with _TexDecoder() as decoder:
                for material_hex, entry in materials.items():
                    material_main = entry["main"]
                    unit_for_preview = primary_unit
                    key = write_preview_material(pack, catalog, preview_materials, unit_for_preview,
                                                 material_hex[2:], material_main, textures, decoder)
                    if key:
                        for channel, name in preview_materials[key]["files"].items():
                            data = (pack / "preview" / name).read_bytes()
                            preview_files[name] = data
                            changed_files["preview/" + name] = _sha256(data)
            if preview_materials:
                preview_manifest.update(preview_materials)
                _replace_file(pack / "preview/materials.json", core.json_bytes(preview_manifest))
                changed_files["preview/materials.json"] = _sha256(core.json_bytes(preview_manifest))

            # 3. Generate model descriptors for each patched unit, resolving
            #    stock descriptor (sockets, high mesh) where possible.
            unit_results = []
            for rid, entry in units:
                unit_id = f"0x{rid:016x}"
                parsed = native.parse(entry["main"], entry["gpu"])
                stock_descriptor = None
                stock_path = stock_root / "models" / (unit_id[2:] + ".json")
                if stock_path.is_file():
                    try:
                        stock_descriptor = json.loads(stock_path.read_text(encoding="utf-8"))
                    except OSError:
                        stock_descriptor = None
                def preview_key_for(material_hex: str, _unit=unit_hex_of(unit_id)):
                    key = f"{_unit}_{material_hex}"
                    return key
                descriptor, arrays = _build_unit_descriptor(
                    parsed, unit_id, entry["main"], entry["gpu"], stock_descriptor,
                    preview_manifest, preview_key_for, f"{pack_id}.{version}")
                hashes = _write_model_files(pack, unit_id, descriptor, arrays)
                for name, digest in hashes.items():
                    rel = f"models/{unit_id[2:]}.{name}"
                    changed_files[rel] = digest
                catalog.setdefault("modelHashes", {})[unit_id] = hashes
                unit_results.append(dict(unit_id=unit_id, parts=[part["componentId"] for part in descriptor["parts"]],
                                         triangles=sum(part["count"] for part in descriptor["parts"]) // 3,
                                         materials=[g["material"] for g in descriptor["parts"][0]["materialGroups"]]))

            # 4. Update catalog hashes and manifest.
            for rel, digest in changed_files.items():
                if rel.startswith("native/"):
                    catalog.setdefault("nativeResourceHashes", {})[rel] = digest
                if rel.startswith("preview/") and rel != "preview/materials.json":
                    catalog.setdefault("previewMaterialHashes", {})[rel.split("/", 1)[1]] = digest
            for rel in deleted_files:
                catalog.get("nativeResourceHashes", {}).pop(rel, None)
            # Add new native resources to portableResources when present.
            portable = catalog.get("portableResources")
            if isinstance(portable, list):
                for rel in changed_files:
                    if rel.startswith(("native/material/", "native/texture/")) and rel not in portable:
                        portable.append(rel)
            weapon_id = primary_unit
            weapon_row = next((row for row in catalog["weapons"] if row.get("unitId") == primary_unit), None)
            if weapon_row is None:
                weapon_row = dict(weaponId=primary_unit, entityId=primary_unit, unitId=primary_unit,
                                  label=f"导入补丁 {label or primary_unit[2:10]}",
                                  englishName="Imported Patch", category="primary", status="ready",
                                  attachments=[], magazines=[])
                catalog["weapons"].append(weapon_row)
            catalog["packId"] = pack_id
            catalog["version"] = version
            catalog["assetRevision"] = f"{pack_id}.{version}"
            catalog["validation"] = "imported_patch_merged_with_stock"
            catalog["gameValidated"] = False
            catalog_bytes = core.json_bytes(catalog)
            catalog_hash = _sha256(catalog_bytes)
            _replace_file(pack / "catalog.json", catalog_bytes)
            changed_files["catalog.json"] = catalog_hash

            stock_manifest = dict(stock_manifest)
            stock_manifest["packId"] = pack_id
            stock_manifest["version"] = version
            stock_manifest["catalogHash"] = catalog_hash
            stock_manifest["validation"] = "imported_patch_merged_with_stock"
            stock_manifest["displayName"] = (label or "").strip() or pack_id
            from datetime import datetime, timezone
            stock_manifest["importedAt"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            files_map = dict(stock_manifest.get("files", {}))
            for rel in deleted_files:
                files_map.pop(rel, None)
            files_map.update(changed_files)
            # Recompute hashes for files whose content changed or was added and
            # remove any manifest entries that do not exist.
            actual = set()
            for path in pack.rglob("*"):
                if path.is_file() and path != pack / "asset_manifest.json":
                    actual.add(path.relative_to(pack).as_posix())
            for rel in list(files_map):
                if rel not in actual:
                    files_map.pop(rel, None)
            for rel in sorted(actual - set(files_map)):
                files_map[rel] = _file_sha(pack / rel)
            stock_manifest["files"] = files_map
            _replace_file(pack / "asset_manifest.json", core.json_bytes(stock_manifest))

            # 5. Publish: imported pack folder + content-addressed recovered copy.
            installed = core.DATA / "assets/installed" / pack_id / version
            if installed.exists():
                shutil.rmtree(installed)
            installed.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(pack, installed, copy_function=_copy_hardlink)
            recovered = core.DATA / "assets/recovered" / catalog_hash
            if recovered.exists():
                shutil.rmtree(recovered)
            recovered.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(pack, recovered, copy_function=_copy_hardlink)

            # 6. The active weapon row was resolved before the catalog was written.

            # 7. Create a project locked to the merged pack.
            active_key = f"{pack_id}.{version}"
            first = weapon_row
            project = dict(
                format=core.FORMAT, schemaVersion=core.SCHEMA_VERSION, projectId=uuid.uuid4().hex,
                revision=0, name=(label or "导入的补丁涂装"), activePackKey=active_key,
                assetLocks={active_key: catalog_hash}, activeWeaponId=first["weaponId"],
                weapons={}, layers=[], colors=[], links=[],
                viewState=dict(exploded=False, distance=0, selected=[], selectedQuads={}, camera=None,
                               environment="neutral", mode="select", selectionMode="component",
                               paintScope="selection", hiddenParts=[], restoredParts=[]))
            core.validate_project(project)
            report = dict(packId=pack_id, version=version, catalogHash=catalog_hash,
                          displayName=stock_manifest.get("displayName"),
                          importedAt=stock_manifest.get("importedAt"),
                          units=unit_results, materials=len(materials), textures=len(textures),
                          resources=dict(Counter(f"0x{rtype:016x}" for (_, rtype) in resources)),
                          ignored=[hex(rtype) for (_, rtype) in resources if rtype not in (UNIT, MATERIAL, TEXTURE)],
                          patchMainSize=len(files.get(next(iter(files)), b"")))
            return dict(project=project, catalog=catalog, report=report,
                        packId=pack_id, version=version, packHash=catalog_hash)
        finally:
            shutil.rmtree(staging, ignore_errors=True)


def unit_hex_of(unit_id: str) -> str:
    return unit_id[2:]


def import_patch_path(path, label=None):
    return import_patch_bytes({Path(path).name: Path(path).read_bytes(),
                               **({Path(path).name + ".gpu_resources": Path(path + ".gpu_resources").read_bytes()}
                                  if Path(path + ".gpu_resources").is_file() else {}),
                               **({Path(path).name + ".stream": Path(path + ".stream").read_bytes()}
                                  if Path(path + ".stream").is_file() else {})}, label=label)


def import_patch_data(data):
    """Service entry: accept `{files: [{name, data(DataURL|base64)}], label}`.
    A single ZIP that holds the patch trio is unpacked first."""
    rows = data.get("files") if isinstance(data, dict) else None
    if not isinstance(rows, list) or not rows:
        raise ValueError("请选择外部补丁文件")
    files = {}
    for row in rows:
        name = Path(str(row.get("name", ""))).name
        raw = row.get("data")
        if not name or not isinstance(raw, str):
            raise ValueError("补丁文件内容无效")
        files[name] = base64.b64decode(raw.split(",")[-1])
    if len(files) == 1:
        (only_name, only_raw), = files.items()
        if only_name.lower().endswith(".zip"):
            import zipfile
            with zipfile.ZipFile(io.BytesIO(only_raw)) as archive:
                for member in archive.namelist():
                    base = Path(member).name
                    if base.endswith((".gpu_resources", ".stream")) or base.endswith(".zip") or not base:
                        continue
                    files[base] = archive.read(member)
                    for suffix in (".gpu_resources", ".stream"):
                        side = next((n for n in archive.namelist() if Path(n).name == base + suffix), None)
                        if side is not None:
                            files[base + suffix] = archive.read(side)
    return import_patch_bytes(files, label=data.get("name") or data.get("label"))

