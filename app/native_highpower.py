"""Isolation checks for the armory and the standard 10x (build 27243501).

The original lens is resolved by the game's existing Unit. Never specialize
weapon_customization_simple or use its dirt/blood/mud inputs for paint.
Validate the actual archive, including parents with no matching profile.
"""

import hashlib
import json
import struct

import casing_effects
import native_motion as motion
import native_optics
import native_shader as shader
from hashing import murmur32_hash
from weapon_assets import hash64, thin


UNIT = "0x6d54652ee217d712"
HOUSING = 0x20CAB97A40D12B05
PARENT = 0x2659A0B89D51D5A8
CUSTOMIZATION = {PARENT, 0x6B9F33361B025760}
SKINNED = 0x2F9C50D9129837FE
MATERIAL, TEXTURE, MODEL = (hash64(s) for s in ("material", "texture", "unit"))
PAINT_SLOTS = frozenset(thin(name) for name in ("albedo", "normal", "mra"))


def require_plane(material, plane):
    if material != HOUSING or not plane or tuple(plane) != native_optics.HIGH_POWER_PLANE:
        raise ValueError("标准十倍镜缺少匹配的原装视窗参数")


def texture_offsets(main):
    count = shader.u32(main, 64)
    first = 136 + 4 * count
    for index in range(first, first + 8 * count, 8):
        yield index, struct.unpack_from("<Q", main, index)[0]


def default_texture_id(original):
    return hash64(f"content/mods/weaponpaint/27243501/default/{original:016x}")


def paint_bindings(main, *, emissive):
    count = shader.u32(main, 64)
    keys = struct.unpack_from(f"<{count}I", main, 136)
    expected = PAINT_SLOTS | {motion.LIGHT_TEXTURE} if emissive else PAINT_SLOTS
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError("涂装使用了非标准贴图槽，可能影响军械库共享材质")
    return dict(zip(keys, (value for _, value in texture_offsets(main)), strict=True))


def _freeze(value):
    return tuple(map(_freeze, value)) if isinstance(value, (tuple, list)) else value


def verify_package(archive, patch, pack, plan, profiles, cancel):
    """Only planned Units/effects, content-addressed paint and known shaders."""
    main = archive.read(patch)
    rows = casing_effects.index(main)
    if len(rows) != shader.u32(main, 8):
        raise ValueError("安装包中有重复资源标识")
    ordered = sorted(rows, key=lambda key: rows[key][4])
    sizes = {key: rows[key][8:10] for key in ordered}
    with archive.open(patch + ".gpu_resources") as gpu:
        def read(key, segment):
            row = rows[key]
            if segment == "main":
                return main[row[2]:row[2] + row[7]]
            gpu.seek(row[4])
            return gpu.read(row[9])
        return verify_resources(sizes, read, pack, plan, profiles, cancel)


def verify_resources(sizes, read, pack, plan, profiles, cancel):
    """Apply the same stock isolation checks before or after serialization.
    sizes maps (identity, kind) to the stream and GPU byte lengths.
    read fetches main or GPU bytes only for the resources being checked.
    """
    allowed_units = {int(value, 16) for value in plan["nativeUnits"]}
    allowed_effects = {int(item["particleId"], 16) for item in plan["ejectedCasings"]}
    if ({v for v, kind in sizes if kind == MODEL} != allowed_units or
            {v for v, kind in sizes if kind == casing_effects.PARTICLES} != allowed_effects):
        raise ValueError("安装包中存在计划外的模型或特效替换")
    if any((key, MATERIAL) in sizes for key in CUSTOMIZATION | {HOUSING, SKINNED}):
        raise ValueError("禁止发布军械库共享武器材质或十倍镜原装外壳")
    catalog = json.loads((pack / "catalog.json").read_bytes())["nativeResourceHashes"]
    parents = {int(p["id"], 16): p["shaderProfile"] for p in profiles if "shaderProfile" in p}
    stock = pack / "native/material" / f"{motion.SURFACE_PARENT:016x}.material.main"
    fallback = {}
    original_main = original_gpu = None
    if parents:
        original_main = stock.read_bytes()
        original_gpu = stock.with_suffix(".gpu").read_bytes()
        for _, tex in texture_offsets(original_main):
            if tex:
                fallback[default_texture_id(tex)] = tex
    original_defaults = set(fallback.values()) if motion.SURFACE_PARENT in parents else set()
    imported_materials = {int(value, 16) for value in plan.get("importedMaterials", ())}
    imported_textures = {int(value, 16) for value in plan.get("importedTextures", ())}
    stage_names = {}
    template_keys = set(shader.paint_variants(original_gpu)) if parents else set()
    private_keys = set()
    private = ordinary = static = checked_defaults = imported = 0
    seen = set()
    for (identity, kind), (stream_size, gpu_size) in sizes.items():
        cancel()
        if kind in (MODEL, casing_effects.PARTICLES):
            continue
        if kind not in (MATERIAL, TEXTURE):
            raise ValueError("安装包包含计划外的资源类型")
        raw = read((identity, kind), "main")
        if kind == TEXTURE:
            original = fallback.get(identity, identity if identity in original_defaults else None)
            if original is not None:
                # The pinned template uses only tiny resident defaults.
                path = pack / "native/texture" / f"{original:016x}.texture.main"
                if (stream_size or raw != path.read_bytes() or
                        read((identity, kind), "gpu") != path.with_suffix(".gpu").read_bytes()):
                    raise ValueError("涂装默认贴图内容发生变化")
                checked_defaults += 1
            elif identity in imported_textures:
                # Author textures carried unchanged from an imported patch are
                # not stock replacements. Check they are byte-identical to the
                # imported pack instead of the stock isolation rule.
                path = pack / "native/texture" / f"{identity:016x}.texture.main"
                if (not path.is_file() or raw != path.read_bytes()
                        or read((identity, kind), "gpu") != path.with_suffix(".gpu").read_bytes()):
                    raise ValueError("导入资产贴图内容发生变化")
                imported += 1
            elif f"native/texture/{identity:016x}.texture.main" in catalog:
                raise ValueError("禁止替换军械库的原装贴图")
            continue
        parent = struct.unpack_from("<Q", raw, 24)[0]
        if identity in imported_materials:
            path = pack / "native/material" / f"{identity:016x}.material.main"
            if not path.is_file() or raw != path.read_bytes() or stream_size or gpu_size:
                raise ValueError("导入资产材质内容发生变化")
            imported += 1
            continue
        if parent in CUSTOMIZATION:
            raise ValueError("自定义涂装引用了军械库共享武器材质")
        if stream_size:
            raise ValueError("涂装材质包含意外的数据段")
        if not gpu_size:
            expected = hash64("content/mods/weaponpaint/material/" + hashlib.sha256(raw).hexdigest())
            if (identity != expected or f"native/material/{identity:016x}.material.main" in catalog
                    or (parent != SKINNED and parent not in parents)):
                raise ValueError("涂装材质标识或来源不符合隔离要求")
            textures = paint_bindings(raw, emissive=parent != SKINNED)
            if any((t, TEXTURE) not in sizes or t in fallback or t in original_defaults for t in textures.values()):
                raise ValueError("涂装引用了非独立贴图")
            ordinary += 1
            continue
        profile = parents.get(identity)
        if not profile or profile.get("nativeHighPower") or parent:
            raise ValueError("发现未授权的着色程序或旧版十倍镜共享材质副本")
        seen.add(identity)
        code = read((identity, kind), "gpu")
        if identity == motion.SURFACE_PARENT:
            if not profile.get("stockParent") or raw != original_main or code != original_gpu:
                raise ValueError("常亮原装程序被改写")
            static += 1
        else:
            # Rebuild from the allowed source, independently of the packed
            # shader's self-reported digest, name and binding list.
            if (profile.get("originalSha256") != motion.COMPACT_SURFACE_SHA256 or
                    f"native/material/{identity:016x}.material.main" in catalog):
                raise ValueError("涂装父材质来源不属于独立涂装模板")
            if len(code) < 8 or shader.u32(code, 4) != identity >> 32:
                raise ValueError("安装包中的涂装程序与独立模板重建结果不符")
            keys = shader.paint_variants(code).keys()
            if template_keys.intersection(keys) or private_keys.intersection(keys):
                raise ValueError("涂装绘制变体与原装或其他部件共用编号")
            private_keys.update(keys)
            expected, header, program, _ = motion.specialize_parent(
                original_main, original_gpu, _freeze(profile["profile"]),
                _freeze(profile.get("positionProjection")), _freeze(profile.get("aperture")))
            header = bytearray(header)
            for at, tex in texture_offsets(header):
                if tex:
                    struct.pack_into("<Q", header, at, default_texture_id(tex))
            if identity != expected or code != program or raw != header:
                raise ValueError("安装包中的涂装程序与独立模板重建结果不符")
            private += 1
        if any(tex and (tex, TEXTURE) not in sizes for _, tex in texture_offsets(raw)):
            raise ValueError("涂装父材质缺少默认贴图")
        for group in shader.programs(code):
            for stage in group.values():
                if stage.name not in stage_names:
                    if murmur32_hash(stage.raw) != stage.name:
                        raise ValueError("着色程序标识与内容不符")
                    stage_names[stage.name] = stage.raw
                elif stage_names[stage.name] != stage.raw:
                    raise ValueError("同一着色程序标识指向不同内容")
    if seen != set(parents):
        raise ValueError("着色程序清单与安装包不一致")
    return dict(status="passed", plannedUnits=len(allowed_units), plannedEffects=len(allowed_effects),
                privateMaterials=ordinary, privateParents=private, stockLightingParents=static,
                checkedDefaults=checked_defaults, importedResources=imported,
                distinctStages=len(stage_names), privateVariants=len(private_keys),
                customizationParents=0, customizationClones=0, changedStockTextures=0)
