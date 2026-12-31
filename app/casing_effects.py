"""Local extraction and verification of the editor's model-emitter materials."""

import hashlib
from pathlib import Path
import struct

from weapon_assets import hash64, thin
import native_writer


PARTICLES = hash64("particles")
CHUNK = struct.Struct("<QQIIBB6x")
MAX_BYTES = 64 * 1024


def decode_block(raw, size):
    """Decode a small standalone LZ4 block with a strict output bound."""
    if not 0 < size <= MAX_BYTES:
        raise ValueError("抛壳特效数据长度无效")
    at = 0
    out = bytearray()

    def run(count):
        nonlocal at
        if count == 15:
            while at < len(raw):
                extra = raw[at]
                at += 1
                count += extra
                if extra != 255:
                    return count
            raise ValueError("特效压缩长度字段被截断")
        return count

    while at < len(raw):
        token = raw[at]
        at += 1
        count = run(token >> 4)
        if at + count > len(raw) or len(out) + count > size:
            raise ValueError("特效压缩块数据不完整")
        out.extend(raw[at:at + count])
        at += count
        if at == len(raw):
            break
        if at + 2 > len(raw):
            raise ValueError("特效压缩块偏移被截断")
        back = int.from_bytes(raw[at:at + 2], "little")
        at += 2
        length = run(token & 15) + 4
        if back < 1 or back > len(out) or len(out) + length > size:
            raise ValueError("特效压缩块引用无效")
        while length:
            take = min(back, length)
            start = len(out) - back
            out.extend(out[start:start + take])
            length -= take
    if len(out) != size:
        raise ValueError("特效解压长度与清单不一致")
    return bytes(out)


def extract(game, stage, rows):
    """Resolve only recipe-sized resources. Require a byte-for-byte SHA match."""
    remaining = {}
    sizes = set()
    for row in rows:
        size = row["particleSize"]
        if not 0 < size <= MAX_BYTES:
            raise ValueError("抛壳特效长度超出有效范围")
        sizes.add(size)
        remaining.setdefault(row["particleSHA256"], set()).add(int(row["particleId"], 16))
    if not remaining:
        return
    dest = stage / "native/particles"
    dest.mkdir(parents=True, exist_ok=True)
    for path in sorted((Path(game) / "data").glob("bundles.*.nxa")):
        with path.open("rb") as archive:
            header = archive.read(32)
            if header[:4] != b"DSAR":
                continue
            count = struct.unpack_from("<I", header, 8)[0]
            if count > 1_000_000:
                raise ValueError("游戏资源块数量异常")
            table = archive.read(CHUNK.size * count)
            if len(table) != count * CHUNK.size:
                raise ValueError("游戏资源块目录被截断")
            for _, offset, size, compressed, mode, flags in CHUNK.iter_unpack(table):
                if size not in sizes or flags != 2 or mode not in (0, 3) or not 0 < compressed <= MAX_BYTES:
                    continue
                archive.seek(offset)
                raw = archive.read(compressed)
                if mode == 3:
                    raw = decode_block(raw, size)
                digest = hashlib.sha256(raw).hexdigest()
                for identity in remaining.pop(digest, ()):
                    (dest / f"{identity:016x}.particles.main").write_bytes(raw)
                if not remaining:
                    return
    ids = sorted(f"{identity:016x}" for values in remaining.values() for identity in values)
    raise ValueError("没有找到当前构建的抛壳特效 " + "、".join(ids))


def binding(raw, effect):
    offset = effect["referenceOffset"]
    if offset < 4 or offset + 24 > len(raw) or len(raw) != effect["particleSize"]:
        raise ValueError("抛壳特效数据被截断")
    kind, model, _, material = struct.unpack_from("<IQQQ", raw, offset - 4)
    if kind != 2 or model != int(effect["unitId"], 16) or not effect["modelEmitter"]:
        raise ValueError("抛壳特效引用的模型与目录不一致")
    return material


def rebind(raw, effect, material):
    if hashlib.sha256(raw).hexdigest() != effect["particleSHA256"]:
        raise ValueError("抛壳特效源文件校验失败")
    previous = binding(raw, effect)
    if previous != int(effect["particleMaterialId"], 16) or previous == material:
        raise ValueError("抛壳特效未正确替换原装材质")
    patched = bytearray(raw)
    struct.pack_into("<Q", patched, effect["referenceOffset"] + 16, material)
    return bytes(patched)


def draw_material(main, gpu):
    unit = native_writer.parse(main, gpu)
    used = {unit["materials"][mesh["slots"][group[0]]] for mesh in unit["meshes"] if mesh["layout"] >= 0
            for group in mesh["groups"] if group[4]}
    if len(used) != 1:
        raise ValueError("抛壳特效需要一份覆盖完整模型的材质")
    return used.pop()


def patches(output, effects):
    """Preserve all other emitters and never replace a shared original material globally."""
    result = {}
    for effect in effects:
        pid = int(effect["particleId"], 16)
        source, gpu, stream = output.source(pid, "particles")
        if gpu or stream:
            raise ValueError("抛壳特效包含意外的数据段")
        unit = output.resources[int(effect["unitId"], 16), hash64("unit")]
        material = draw_material(unit["main"], unit["gpu"])
        patched = rebind(source, effect, material)
        if pid in result and result[pid] != patched:
            raise ValueError("同一抛壳特效收到冲突的涂装")
        result[pid] = patched
        effect.update(exportMaterialId=f"0x{material:016x}", exportSHA256=hashlib.sha256(patched).hexdigest())
    return result


def index(main):
    types, count = struct.unpack_from("<II", main, 4)
    start = 72 + 32 * types
    return {(row[0], row[1]): row for row in struct.iter_unpack("<7Q6I", main[start:start + 80 * count])}


def check_preserved(before, after):
    # Both archives have passed the layout check. Stream and GPU files are
    # compared separately. Offsets within the expanded main file may move.
    rows = index(before)
    updated = {key: row for key, row in index(after).items() if key[1] != PARTICLES}
    if rows.keys() != updated.keys():
        raise ValueError("添加抛壳特效时原生资源清单发生变化")
    for key, row in rows.items():
        new = updated[key]
        if (row[3:5] != new[3:5] or row[7:12] != new[7:12] or
                before[row[2]:row[2] + row[7]] != after[new[2]:new[2] + new[7]]):
            raise ValueError("添加抛壳特效时已校验的资源发生变化")


def verify_package(main, effects, source_root):
    """Resolve the model, material and albedo directly in the packed resource table."""
    rows = index(main)
    if {i for i, kind in rows if kind == PARTICLES} != {int(row["particleId"], 16) for row in effects}:
        raise ValueError("安装包抛壳特效清单不完整")

    def read(identity, kind):
        row = rows.get((identity, kind))
        if row is None or not row[7]:
            raise ValueError(f"抛壳特效缺少依赖 {identity:016x}")
        return main[row[2]:row[2] + row[7]]

    checked = []
    for effect in effects:
        pid = int(effect["particleId"], 16)
        raw = read(pid, PARTICLES)
        material = binding(raw, effect)
        source = (source_root / "native/particles" / f"{pid:016x}.particles.main").read_bytes()
        expected = int(effect["exportMaterialId"], 16)
        if (material != expected or raw != rebind(source, effect, expected) or
                hashlib.sha256(raw).hexdigest() != effect["exportSHA256"]):
            raise ValueError("安装包内的抛壳材质引用不匹配")
        # The mesh slots and material table are in the main Unit segment.
        model = read(int(effect["unitId"], 16), hash64("unit"))
        if draw_material(model, b"") != material:
            raise ValueError("安装包内抛壳模型和特效使用了不同的材质")
        data = read(material, hash64("material"))
        count = struct.unpack_from("<I", data, 64)[0]
        slots = struct.unpack_from(f"<{count}I", data, 136)
        textures = struct.unpack_from(f"<{count}Q", data, 136 + 4 * count)
        albedo = textures[slots.index(thin("albedo"))]
        texture = read(albedo, hash64("texture"))
        if texture[192:196] != b"DDS ":
            raise ValueError("抛壳贴图回读失败")
        checked.append(dict(particleId=effect["particleId"], unitId=effect["unitId"],
                            materialId=effect["exportMaterialId"], albedoId=f"0x{albedo:016x}"))
    return checked
