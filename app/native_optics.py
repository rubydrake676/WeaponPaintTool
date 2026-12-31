"""Optical cutout for the stock 27243501 paint shader.

The native tube material discards *fragments* behind a mask in local space.
Changing a whole triangle to its original material cannot implement that
operation for the other triangles behind it. Forward homogeneous mask
coordinates for the same world-space surface used by the stock draw.
"""

from functools import lru_cache
import math
import struct

import native_shader as shader

MASK = 0x89BBCEC2
ROUND_MASK = 0x79588351561116CA
ENABLE, CENTER, SIZE = 0x92A26701, 0x269D4C7E, 0xEECE6AA3
CHANNEL = ("TEXCOORD", 14)
REGISTER = 11
# Unique local plane of the standard 10x on 27243501. Keep the lookup in
# the same float32 representation as the parameters serialized in the asset.
HIGH_POWER_PLANE = struct.unpack("<5f", struct.pack("<5f", 0, -.036, 0, .036, .036))
# Two of the 27243501 tubes have separate glass and housing materials.
# Older portable snapshots retained just the glass. Match the omitted
# material's SHA-256 from the locked catalog before restoring its diameter.
PORTABLE_HOUSINGS = {
    0x6FF3F052C46BCF22: ("594b1600da8e10c409143d037bc0a50c95a10811ce0d4b0cf461f574a263c221", .036),
    0x8396669F68390F85: ("9891923883b1ac282552807cf8496e25ab6092d46e3d89685a1e4c467d75bfb9", .038),
}


def portable_aperture(key, catalog):
    digest, diameter = PORTABLE_HOUSINGS[key]
    name = f"native/material/{key:016x}.material.main"
    if catalog.get("nativeResourceHashes", {}).get(name) != digest:
        return None
    size = struct.unpack("<f", struct.pack("<f", diameter))[0]
    return 0., 0., 0., size, size


def aperture(main):
    """Read the optical plane in the original mesh frame, not the Unit frame."""
    nt, nv = shader.u32(main, 64), shader.u32(main, 104)
    names = struct.unpack_from(f"<{nt}I", main, 136)
    if MASK not in names:
        return None
    texture = struct.unpack_from("<Q", main, 136 + nt * 4 + names.index(MASK) * 8)[0]
    fields = {}
    start = 136 + nt * 12
    for i in range(nv):
        kind, _, key, offset, _ = struct.unpack_from("<5I", main, start + i * 20)
        if key in (ENABLE, CENTER, SIZE):
            fields[key] = struct.unpack_from(f"<{kind+1}f", main, start + nv * 20 + offset)
    if fields.get(ENABLE, (0,))[0] < .51:
        return None
    if texture != ROUND_MASK or len(fields.get(CENTER, ())) != 3 or len(fields.get(SIZE, ())) != 2:
        raise ValueError("未适配的原装视窗遮罩，无法安全导出此瞄具")
    plane = (*fields[CENTER], *fields[SIZE])
    if not all(math.isfinite(x) for x in plane) or min(plane[3:]) <= 0:
        raise ValueError("瞄具视窗参数无效")
    return plane


def _signature(raw, vertex):
    # Append one linearly interpolated float4. Reuse the semantic string and
    # relocate all string offsets. Existing semantics and registers stay put.
    table = shader.signature(raw)
    if CHANNEL in table or max(v[0] for v in table.values()) >= REGISTER:
        raise ValueError("视窗插值通道被占用")
    count = shader.u32(raw, 0)
    semantic_name = None
    out = bytearray(struct.pack("<II", count + 1, 8))
    for i in range(count):
        name, *spec = struct.unpack_from("<6I", raw, 8 + i * 24)
        if shader.cstring(raw, name) == CHANNEL[0]:
            semantic_name = name + 24
        out.extend(struct.pack("<6I", name + 24, *spec))
    if semantic_name is None:
        raise ValueError("视窗程序缺少纹理坐标语义")
    out.extend(struct.pack("<6I", semantic_name, CHANNEL[1], 0, 3, REGISTER, 15 if vertex else 0x0f0f))
    out.extend(raw[8 + count * 24:])
    return bytes(out)


@lru_cache(maxsize=24)
def _snippet(plane, vertex):
    if vertex:
        x, y, z, width, height = plane
        # The compressed mask falls off slightly inside the nominal disk.
        # Cover the last pixel of radius for the standard 10x only. Do not
        # expand the nominal opening or discard the housing in side views.
        diameter_ratio = 2.0 if tuple(plane) == HIGH_POWER_PLANE else 512 / 255
        source = f"""
        cbuffer View : register(b0) {{ float4 view[3]; }};
        Buffer<float4> instance : register(t0);
        float4 main(float3 world : POSITION, uint base : TEXCOORD15) : TEXCOORD14 {{
            float3 origin = instance[base+5].xyz;
            // A transpose only inverts a rigid transform. With scale it
            // would scale the mask coordinates twice, shrinking the opening.
            float3 right = instance[base+2].xyz;
            float3 forward = instance[base+3].xyz;
            float3 up = instance[base+4].xyz;
            float3 row0 = cross(forward, up);
            float det = dot(right, row0);
            float3x3 axes = float3x3(row0, cross(up, right), cross(right, forward))
                            * (abs(det) > 1e-12 ? rcp(det) : 0);
            float3 center = float3({x:.10e}, {y:.10e}, {z:.10e});
            float3 eye = mul(axes, view[2].xyz - origin) - center;
            float3 p = mul(axes, world - origin) - center;
            float3 d = p - eye;
            float2 invRadius = float2({(diameter_ratio / width):.10e}, {(diameter_ratio / height):.10e});
            float2 ray = (eye.xz * d.y - eye.y * d.xz) * invRadius;
            // A few models have a lip on the camera side of the mask.
            // Include it only when looking into the opening from behind.
            float2 offset = eye.xz * invRadius;
            bool aligned = eye.y < 0 && dot(offset, offset) < 1;
            return float4(ray, d.y, aligned ? 0 : p.y);
        }}
        """
        return shader.compile_shader(source, b"vs_5_0")
    return shader.compile_shader("""
        void main(float4 q : TEXCOORD14) {
            if (q.z > 0 && q.w >= 0 && q.w < q.z && dot(q.xy, q.xy) < q.z * q.z)
                discard;
        }""")


def _move(dest, mask, source):
    return shader.mov([2 | mask << 4 | 1 << 20, dest], source)


def _extra(plane, vertex, first, temp):
    blocks = shader.chunks(_snippet(plane, vertex))
    args = shader.signature(blocks[b"ISGN"])
    remap = ({args[("POSITION", 0)][0]: first, args[("TEXCOORD", 15)][0]: first+1}
             if vertex else {args[CHANNEL][0]: REGISTER})
    output = []
    for op, line in shader.instructions(blocks[b"SHEX"]):
        if op == 104:
            total = temp + line[1]
        if 88 <= op <= 106 or op == 62:
            continue
        for start, _, kind, indices in shader.operands(line):
            if kind == 0:
                line[indices[0]] += temp
            elif kind == 1:
                if vertex:
                    line[start] &= ~(255 << 12)
                line[indices[0]] = remap[line[indices[0]]]
            elif kind == 2 and vertex:
                line[indices[0]] = REGISTER
            elif kind not in (4, 7, 8):
                raise ValueError("视窗程序中出现未验证的寄存器")
        output.append(line)
    return output, total


def patch(raw, plane, vertex):
    """Extend the exact stock vertex and pixel stages after optional motion."""
    blocks = shader.chunks(raw)
    code = blocks[b"SHEX"]
    program = list(shader.instructions(code))
    temps = next(line for op, line in program if op == 104)
    first = temps[1]
    extra, temps[1] = _extra(plane, vertex, first, first + (2 if vertex else 0))
    decl = [50331749, 0x1020f2, REGISTER] if vertex else [50335842, 0x1010f2, REGISTER]
    result = []
    base = world = False
    for op, line in program:
        if op == 104:
            result.append(decl)
        if vertex and op == 62:
            result.extend(extra)
        result.append(line)
        if not vertex:
            if op == 104:
                result.extend(extra)
            continue
        # The final instance-buffer base has the per-draw offset added.
        if op == 30 and len(line) == 8 and (line[-3] >> 12) & 255 == 8 and line[-1] in (4, 8):
            component = ((line[1] >> 4) & 15).bit_length() - 1
            result.append(_move(first+1, 1, [0x10000a | component << 4, line[2]]))
            base = True
        # All twelve gameplay stages first write world.xyz after projection.
        # Use the skinned result, never the untransformed input position.
        if op == 54 and len(line) == 5 and line[1] == 0x102072 and line[3] == 0x100246 and not world:
            result.append(_move(first, 7, line[3:]))
            world = True
    if vertex and not (base and world):
        raise ValueError("无法识别瞄具的世界坐标与实例参数")
    slot = b"OSGN" if vertex else b"ISGN"
    blocks[slot] = _signature(blocks[slot], vertex)
    blocks[b"SHEX"] = shader.code_with(code, result)
    return shader.make_container(blocks, len(raw) % 8)


def verify(groups, plane=None):
    count = 0
    for group in groups:
        vs, ps = group[0], group[4]
        expected = (816, 0, 1) in [b[1:] for b in vs.buffers]
        for stage, key in ((vs, b"OSGN"), (ps, b"ISGN")):
            sig = shader.signature(shader.chunks(stage.raw)[key])
            if (sig.get(CHANNEL) == (REGISTER, 15)) != expected:
                raise ValueError("视窗裁剪程序与绘制通道不一致")
        if expected:
            pixel = [line for _, line in shader.instructions(shader.chunks(ps.raw)[b"SHEX"])]
            temp_at = next(i for i, line in enumerate(pixel) if line[0] & 2047 == 104)
            _, extra_count = _extra(None, False, 0, 0)
            extra, _ = _extra(None, False, 0, pixel[temp_at][1] - extra_count)
            if pixel[temp_at + 1:temp_at + 1 + len(extra)] != extra:
                raise ValueError("视窗像素裁剪与预期条件不一致")
            if plane:
                # Check the constants against the source material, even when
                # a different optic's program also has a valid signature.
                code = list(shader.instructions(shader.chunks(vs.raw)[b"SHEX"]))
                temps = next(line[1] for op, line in code if op == 104)
                _, required = _extra(plane, True, 0, 2)
                first = temps - required
                extra, _ = _extra(plane, True, first, first + 2)
                if [line for _, line in code[-len(extra)-1:-1]] != extra:
                    raise ValueError("视窗裁剪位置与原装瞄具不匹配")
            count += 1
    if count != 12:
        raise ValueError("视窗裁剪通道数量不匹配")
    return count

