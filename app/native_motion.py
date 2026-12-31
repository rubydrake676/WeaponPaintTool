"""Runtime lighting on the game's existing character-emission material.

The gameplay vertex programs already receive global_viewport from the engine.
They carry its time through the emissive-power interpolant in the cloned
material. The original power multiplier is replaced with the exported value 1.
The armory programs retain their normal vertex inputs and display the mask.
Brush and image lighting share the stock UV0 used by the base color.
Position projection is reserved for explicit degenerate decal repair.
"""

import hashlib
import json
import math
import struct

from PIL import Image
from compute_runtime import np
from hashing import murmur32_hash, murmur64_hash
import native_optics
from weapon_assets import thin
from native_shader import (chunks, code_with, compact_stage_links, compile_shader, cstring, instructions,
                           make_container, mov, operands, paint_variants, programs, reflection, signature, u32,
                           verify_compact_links)


SURFACE_PARENT = 0x87da288c087e87e2
EMISSION_TEMPLATE = 0x6135204a71fd3f47
CLOCK = "global_viewport"
# Build 27243501 omits DXBC reflection. Bind the verified time layout only
# to this exact material. A different build must prove its own buffer layout.
COMPACT_SURFACE_SHA256 = "12f7b6a5c2729f4e7ea777c2f764aa25513f1a55f3ff875235a6d652011b135a"
LIGHT_TEXTURE = thin("emissive_color")
PROJECTED_TEXTURES = {LIGHT_TEXTURE, thin("albedo"), thin("mra"), thin("normal")}
ANIMATED = {"flow", "breathe"}
PIXEL_CLOCK_WORD = 43
TILE_PAD = 4
MAX_SIZE = 4096
MIN_LIGHT_TILE = 512
# An opaque BC1 image is ALWAYS constant light, even if the same program
# serves a moving BC3 mask. Leave three quantization steps below that tag.
PHASE_START = 128 / 255
PHASE_SPAN = 124 / 255
STEADY_LIMIT = 254 / 255

TEMP, INPUT, OUTPUT, SAMPLER, RESOURCE = 0, 1, 2, 6, 7
LOG, MUL, RET, SAMPLE, DCL_CB, DCL_TEMPS = 47, 56, 62, 69, 89, 104


def settings_for_shader(settings):
    if settings["mode"] == "flow":
        return ("flow", float(settings["speed"]), float(settings["width"]), float(settings.get("phase", 0)))
    maximum = settings.get("maximum", 4)
    return ("breathe", float(settings["period"]), settings.get("phase", 0), settings.get("minimum", .2) / maximum if maximum else 0.)


def constant_effect(effect):
    return effect[0] == "breathe" and np.float32(effect[3]) == 1


def atlas_for(surface):
    static = surface["emission"]
    moving = surface["animated"]
    # Matching sweeps (e.g. a separate brush stroke on either side) need
    # only one mask. Keep both the RGB and the native RGB * alpha view
    # meaningful, so the armory can use its unmodified vertex/pixel programs.
    if surface.get("nativeBrushUV") and not np.any(static):
        def motion_key(settings):
            return settings_for_shader(settings), settings.get("direction"), settings.get("range")

        key = motion_key(moving[0][1])
        if all(motion_key(settings) == key for _, settings, _ in moving):
            image = moving[0][2].copy()
            for _, _, layer in moving[1:]:
                image[..., :3] += layer[..., :3]
                selected = layer[..., :3].max(axis=2) > 0
                image[..., 3][selected] = layer[..., 3][selected]
            if key[0][0] == "flow":
                image[..., 3] = PHASE_START + PHASE_SPAN * np.clip(image[..., 3], 0, 1)
            else:
                image[..., 3] = 192 / 255
            image[..., :3] /= image[..., 3:]
            strength = float(image[..., :3].max())
            image[..., :3] /= strength
            return image, strength, (1, image.shape[0], (key[0],))
    slots = len(moving) + 1
    columns = 1 << math.ceil(math.log2(math.sqrt(slots)))
    rows = 1 << (math.ceil(slots / columns) - 1).bit_length()
    tile = min(static.shape[0], MAX_SIZE // columns)
    if tile <= 2 * TILE_PAD:
        raise ValueError("同一绘制表面的动画图层超出原生纹理容量")
    inner = tile - TILE_PAD * 2
    strength = max(float(static.max()), *(float(image[..., :3].max()) for _, _, image in moving))
    atlas = np.zeros((rows * tile, columns * tile, 4), dtype=np.float32)
    for index, image in enumerate([static, *(pixels for _, _, pixels in moving)]):
        x, y = (index % columns) * tile, (index // columns) * tile
        channels = [np.asarray(Image.fromarray(np.ascontiguousarray(image[..., channel], dtype=np.float32)).resize(
            (inner, inner), Image.Resampling.BILINEAR)) for channel in range(image.shape[2])]
        if len(channels) == 3:
            channels.append(np.ones((inner, inner), dtype=np.float32))
        interior = np.stack(channels, axis=-1)
        interior[..., :3] /= strength
        atlas[y:y + tile, x:x + tile] = np.pad(interior, ((TILE_PAD, TILE_PAD), (TILE_PAD, TILE_PAD), (0, 0)), mode="wrap")
    profile = tuple(settings_for_shader(settings) for _, settings, _ in moving)
    recipe = (columns, tile, profile) if rows == columns else (columns, rows, tile, profile)
    return atlas, strength, recipe


def _float(value):
    return f"{float(value):.9e}"


def atlas_shader(recipe, gameplay):
    if len(recipe) == 3:
        rows, tile, effects = recipe
        columns = rows
    else:
        columns, rows, tile, effects = recipe
    direct = columns == 1 and len(effects) == 1
    if direct and not gameplay:
        return None  # The native armory pass already multiplies RGB by alpha.
    pad = TILE_PAD if effects else 0
    uv_scale = _float((tile - 2 * pad) / (columns * tile))
    if rows != columns:
        uv_scale = f"float2({uv_scale}, {_float((tile - 2 * pad) / (rows * tile))})"
    lines = [
        "Texture2D<float4> atlas : register(t0);",
        "SamplerState surfaceSampler : register(s0);",
        "float4 loadTile(float2 uv, int2 cell, int2 size, int mip) {",
        "    float2 pixel = uv * size - 0.5;",
        "    int2 q = int2(floor(pixel));",
        "    float2 weight = frac(pixel);",
        "    int2 start = cell * size;",
        "    int2 a = start + clamp(q, 0, size - 1);",
        "    int2 b = start + clamp(q + 1, 0, size - 1);",
        "    float4 top = lerp(atlas.Load(int3(a, mip)), atlas.Load(int3(b.x, a.y, mip)), weight.x);",
        "    float4 bottom = lerp(atlas.Load(int3(a.x, b.y, mip)), atlas.Load(int3(b, mip)), weight.x);",
        "    return lerp(top, bottom, weight.y);",
        "}",
        "float4 main(float3 source : TEXCOORD0) : SV_Target {",
        f"    float2 unwrapped = source.xy * {uv_scale};",
        "    float2 localUV = frac(source.xy);",
        "    uint width, height, levels;",
        "    atlas.GetDimensions(0, width, height, levels);",
        f"    float tileSize = min((float)width / {columns}.0, (float)height / {rows}.0);",
        f"    float maxLod = log2(max(1.0, tileSize / {MIN_LIGHT_TILE}.0));",
        "    float lod = clamp(atlas.CalculateLevelOfDetail(surfaceSampler, unwrapped), 0.0, min(maxLod, (float)(levels - 1u)));",
        "    int lo = (int)floor(lod), hi = (int)ceil(lod);",
        f"    int2 loSize = max(int2((uint2(width, height) >> lo) / uint2({columns}, {rows})), 1);",
        f"    int2 hiSize = max(int2((uint2(width, height) >> hi) / uint2({columns}, {rows})), 1);",
        f"    float2 tileUV = localUV * {_float(1 - 2 * pad / tile)} + {_float(pad / tile)};",
    ]
    if direct:
        lines.extend(("    float4 s1 = atlas.Sample(surfaceSampler, source.xy);",
                      "    s1.rgb *= s1.a;",
                      f"    bool steady = s1.a >= {_float(STEADY_LIMIT)};",
                      f"    s1.a = saturate((s1.a - {_float(PHASE_START)}) / {_float(PHASE_SPAN)});"))
    else:
        for i in range(len(effects) + 1):
            x, y = i % columns, i // columns
            lines.extend((f"    float4 s{i} = loadTile(tileUV, int2({x}, {y}), loSize, lo);",
                          f"    [branch] if (hi != lo) s{i} = lerp(s{i}, loadTile(tileUV, int2({x}, {y}), hiSize, hi), frac(lod));"))
    lines.append("    float3 result = 0;" if direct else "    float3 result = s0.rgb;")
    for i, values in enumerate(effects, 1):
        if not gameplay:
            lines.append(f"    result += s{i}.rgb;")
        elif values[0] == "flow":
            _, speed, width, phase = values
            width, start, scale, phase = map(_float, (width, width * .2, 1 + width, phase / math.tau))
            lines.append(f"    float d{i} = frac(source.z * {_float(speed)} + {phase}) * {scale} - s{i}.a;")
            lines.append(f"    result += s{i}.rgb * smoothstep(0.0, {start}, d{i}) * (1.0 - smoothstep({start}, {width}, d{i}));")
        else:
            _, period, phase, minimum = values
            radians = _float(math.tau / max(.1, period))
            lines.append(f"    float b{i} = (1.0 - cos(source.z * {radians} + {_float(phase)})) * .5;")
            lines.append(f"    result += s{i}.rgb * lerp({_float(minimum)}, 1.0, b{i});")
    if direct:
        lines.append("    result = steady ? s1.rgb : result;")
    lines.append("    return float4(result, 1.0); }")
    return compile_shader("\n".join(lines))


def _register(kind, index, mask):
    return [2 | mask << 4 | kind << 12 | 1 << 20, index]


def _scalar(kind, index, lane):
    return [2 | 2 << 2 | lane << 4 | kind << 12 | 1 << 20, index]


def _operands(instruction):
    return [(start, end, kind, [instruction[index] for index in indexes])
            for start, end, kind, indexes in operands(instruction)]


def _connect(snippet, temp_offset, sample, time):
    code = chunks(snippet)[b"SHEX"]
    source_instructions = list(instructions(code))
    temp_total = next(line[1][1] for line in source_instructions if line[0] == DCL_TEMPS)
    coordinate_temp = temp_offset + temp_total
    _, coordinate, texture, sampler = sample
    target = sample[0][3][0]
    coordinate_operand, signed_time = time
    output = [mov(_register(TEMP, coordinate_temp, 3), coordinate_operand[coordinate[0]:coordinate[1]])]
    if signed_time is not None:
        output.append(mov(_register(TEMP, coordinate_temp, 4), signed_time))
    replacements = {INPUT: (TEMP, coordinate_temp), OUTPUT: (TEMP, target),
                    RESOURCE: (RESOURCE, texture[3][0]), SAMPLER: (SAMPLER, sampler[3][0])}
    for opcode, line in source_instructions:
        if 88 <= opcode <= 106 or opcode == RET:
            continue
        for start, _, kind, indexes in operands(line):
            if kind == TEMP:
                line[indexes[0]] += temp_offset
            elif kind in replacements:
                dest, index = replacements[kind]
                line[start] = (line[start] & ~(255 << 12)) | (dest << 12)
                line[indexes[0]] = index
            elif kind not in (4, 13):
                raise ValueError("原生光效编译结果含未映射的寄存器")
        output.append(line)
    return output, coordinate_temp + 1


def patch_pixel(original, snippet, gameplay, texture_slot):
    blocks = chunks(original)
    code = blocks[b"SHEX"]
    program = list(instructions(code))
    temp_index = next(i for i, (opcode, _) in enumerate(program) if opcode == DCL_TEMPS)
    candidates = []
    for i, (opcode, word) in enumerate(program):
        if opcode == SAMPLE:
            operands_here = _operands(word)
            if operands_here[2][3] == [texture_slot]:
                candidates.append((i, operands_here))
    if len(candidates) != 1:
        raise ValueError("原生发光采样指令不匹配")
    sample_index, sample = candidates[0]
    time = None
    if gameplay:
        log_at = next(i for i in range(sample_index + 1, len(program)) if program[i][0] == LOG)
        opcode, power = program[log_at + 1]
        dest, tint, source = _operands(power)
        if opcode != MUL or source[2] != INPUT or dest[3] != tint[3] or source[3] == []:
            raise ValueError("原生发光输入布局不匹配")
        token = power[source[0]]
        if (token >> 4) & 255 != 255:
            raise ValueError("原生发光输入未使用 W 通道")
        varying = source[3][0]
        time = _scalar(INPUT, varying, 3)
        program[log_at + 1] = (54, mov(power[dest[0]:dest[1]], power[tint[0]:tint[1]]))
        clock_semantics = [key for key, reg in signature(blocks[b"ISGN"]).items() if reg[0] == varying and reg[1] & 8]
        if len(clock_semantics) != 1:
            raise ValueError("原生发光通道缺少输入语义")
    else:
        clock_semantics = [None]
    inserted, temps = _connect(snippet, program[temp_index][1][1], sample, (program[sample_index][1], time))
    program[temp_index][1][1] = temps
    updated = [line for _, line in program]
    updated[sample_index:sample_index + 1] = inserted
    blocks[b"SHEX"] = code_with(code, updated)
    return make_container(blocks, len(original) % 8), clock_semantics[0]


def patch_vertex(original, semantic, register):
    blocks = chunks(original)
    if b"RDEF" in blocks:
        variables, resources = reflection(blocks[b"RDEF"])
        if CLOCK not in resources or variables[CLOCK][3] < 704 or resources[CLOCK][5] != register:
            raise ValueError("原生顶点着色器缺少游戏时钟缓冲区")
        _, count, start, *_ = variables[CLOCK]
        declared_time = [u32(blocks[b"RDEF"], start + i * 40 + 4)
                         for i in range(count)
                         if cstring(blocks[b"RDEF"], u32(blocks[b"RDEF"], start + i * 40)) == "time"]
        if declared_time != [700]:
            raise ValueError("原生材质时间字段布局已变化")
    output, mask = signature(blocks[b"OSGN"])[semantic]
    if not mask & 8:
        raise ValueError("原生顶点着色器缺少所需发光输出")
    code = blocks[b"SHEX"]
    original_instructions = list(instructions(code))
    clock_src = [2 | 2 << 2 | 3 << 4 | 8 << 12 | 2 << 20, register, PIXEL_CLOCK_WORD]
    write_time = mov(_register(OUTPUT, output, 8), clock_src)
    updated, declared = [], False
    for opcode, line in original_instructions:
        if opcode == DCL_CB and line[2] == register:
            line[3] = max(line[3], PIXEL_CLOCK_WORD + 1)
            declared = True
        if opcode == RET:
            updated.append(write_time)
        updated.append(line)
    if not declared:
        raise ValueError("原生顶点着色器未绑定游戏时钟")
    blocks[b"SHEX"] = code_with(code, updated)
    return make_container(blocks, len(original) % 8)


def verify_steady_tag(groups):
    """Read back the alpha test and its conditional selection in each lit pass."""
    limit = struct.unpack("<I", struct.pack("<f", STEADY_LIMIT))[0]
    count = 0
    for group in groups:
        if LIGHT_TEXTURE not in group[4].textures or not any(b[1:] == (816, 0, 1) for b in group[0].buffers):
            continue
        condition = None
        for op, line in instructions(chunks(group[4].raw)[b"SHEX"]):
            if op == 29 and line[-2:] == [0x4001, limit]:  # ge alpha, threshold
                condition = line[2]
            if op == 55 and line[4] == condition:  # movc
                count += 1
                break
        else:
            raise ValueError("常亮遮罩缺少独立的透明度判断")
    if count != 5:
        raise ValueError("常亮遮罩程序数量不匹配")
    return count


def verify_native_coordinates(groups):
    """Check the actual texture coordinate outputs in compact surface programs."""
    checked = 0
    for index, group in enumerate(groups):
        if PROJECTED_TEXTURES.isdisjoint(group[4].textures):
            continue
        blocks = chunks(group[0].raw)
        uv = signature(blocks[b"ISGN"])[("TEXCOORD", 0)][0]
        outputs = {line[2] for op, line in instructions(blocks[b"SHEX"])
                   if op == 54 and len(line) == 5 and (line[1] >> 12) & 255 == OUTPUT
                   and (line[3] >> 12) & 255 == INPUT and (line[3] >> 4) & 255 == 0x44
                   and line[4] == uv}
        if len(outputs) != 2:
            raise ValueError(f"原生 UV0 传递异常，程序 {index}")
        checked += 1
    if checked != 22:
        raise ValueError("原生贴图程序数量不匹配")
    return checked


def project_vertex_uv(original, chart):
    """Replace only the two stock UV fan-outs, preserving position, skin and depth."""
    blocks = chunks(original)
    inputs = signature(blocks[b"ISGN"])
    position, position_mask = inputs[("POSITION", 0)]
    native_uv, _ = inputs[("TEXCOORD", 0)]
    u, v, scale_u, scale_v, offset_u, offset_v = chart
    if position_mask & 7 != 7:
        raise ValueError("原生投射材质缺少三维位置输入")
    # The sampled textures use the two packed xyxy copies of TEXCOORD0.
    def swizzle(first, second):
        lanes = first | second << 2 | first << 4 | second << 6
        return 2 | 1 << 2 | lanes << 4 | INPUT << 12 | 1 << 20

    def literal(*floats):
        return [0x4002, *struct.unpack("<4I", struct.pack("<4f", *floats))]

    code = blocks[b"SHEX"]
    updated, outputs = [], set()
    for opcode, line in instructions(code):
        if (opcode == 54 and len(line) == 5 and line[1] == _register(OUTPUT, 0, 15)[0]
                and line[3:] == [swizzle(0, 1), native_uv]):
            outputs.add(line[2])
            args = [*line[1:3], swizzle(u, v), position, *literal(scale_u, scale_v, scale_u, scale_v),
                    *literal(offset_u, offset_v, offset_u, offset_v)]
            line = [50 | (len(args) + 1) << 24, *args]  # mad
        updated.append(line)
    if len(outputs) != 2:
        raise ValueError("原生材质的绘图坐标输出与投射布局不匹配")
    blocks[b"SHEX"] = code_with(code, updated)
    return make_container(blocks, len(original) % 8)


def specialize_parent(main, gpu, recipe, chart=None, aperture=None):
    if recipe[0] == "flipbook-v1":
        if chart is not None:
            raise ValueError("动图必须使用原装 UV0")
        from native_flipbook import specialize
        return specialize(main, gpu, recipe, aperture)
    identity_key = json.dumps((recipe, chart, aperture), separators=(",", ":"), allow_nan=False)
    digest = hashlib.sha256(gpu).hexdigest()
    uses_clock = bool(recipe[-1])
    templates = ({False: None} if aperture and not chart and not uses_clock else
                 {value: atlas_shader(recipe, value) for value in ((False, True) if uses_clock else (False,))})
    edits = {}
    gameplay_passes = armory_passes = projected_passes = 0
    pixel_cache, vertex_cache = {}, {}
    groups = list(programs(gpu))
    compact = digest == COMPACT_SURFACE_SHA256
    shared = verify_compact_links(gpu, groups) if compact else 0
    for group in groups:
        pixel = group.get(4)
        if not pixel:
            continue
        lit = LIGHT_TEXTURE in pixel.textures
        project_uv = chart is not None and not PROJECTED_TEXTURES.isdisjoint(pixel.textures)
        if not (lit or project_uv):
            continue
        vertex = group.get(1, group[0])
        if compact:
            clock = next((slot for _, size, slot, count in vertex.buffers
                          if (size, slot, count) == (816, 0, 1)), None)
        else:
            block = chunks(vertex.raw).get(b"RDEF")
            if not block:
                raise ValueError("当前原生发光材质的时钟布局未经验证，请重新校验游戏资源")
            binding = reflection(block)[1].get(CLOCK)
            clock = binding[5] if binding else None
        gameplay = clock is not None
        semantic = None
        if lit:
            pass_clock = gameplay and uses_clock
            if templates[pass_clock] is not None:
                key = pixel.name, pass_clock, pixel.textures[LIGHT_TEXTURE]
                if key not in pixel_cache:
                    pixel_cache[key] = patch_pixel(pixel.raw, templates[pass_clock], pass_clock, pixel.textures[LIGHT_TEXTURE])
                patched, semantic = pixel_cache[key]
                edits[pixel.offset] = (pixel, patched)
            gameplay_passes += int(gameplay)
            armory_passes += int(not gameplay)
        if semantic or project_uv:
            key = vertex.name, semantic
            if key not in vertex_cache:
                code = project_vertex_uv(vertex.raw, chart) if project_uv else vertex.raw
                vertex_cache[key] = patch_vertex(code, semantic, clock) if semantic else code
            edits[vertex.offset] = (vertex, vertex_cache[key])
            projected_passes += int(project_uv)
    if gameplay_passes != (5 if compact else 10) or armory_passes != 10:
        raise ValueError("此资产版本的原生发光程序集合不匹配")
    if aperture:
        if not compact:
            raise ValueError("此版本未验证瞄具视窗程序")
        # Some stages are shared. Apply the cutout once, after lighting and
        # projection, including the non-emissive depth and surface passes.
        patched_offsets = set()
        for group in groups:
            if not any(b[1:] == (816, 0, 1) for b in group[0].buffers):
                continue
            for stage in (0, 4):
                record = group[stage]
                if record.offset in patched_offsets:
                    continue
                raw = edits.get(record.offset, (record, record.raw))[1]
                edits[record.offset] = (record, native_optics.patch(raw, aperture, stage == 0))
                patched_offsets.add(record.offset)
    identity, new_main, output, checked = rebuild_parent(
        main, gpu, groups, edits, SURFACE_PARENT, identity_key, shared if compact else None)
    direct = templates[False] is None
    aperture_passes = native_optics.verify(checked) if aperture else 0
    return identity, new_main, output, dict(gameplayPasses=gameplay_passes, armoryPasses=armory_passes,
                                           profile=recipe, originalSha256=digest, sharedStages=shared,
                                           aperture=aperture, aperturePasses=aperture_passes,
                                           steadyTag=uses_clock and direct,
                                           minimumSampledTile=None if direct else MIN_LIGHT_TILE,
                                           boundedSampling="native_uv0" if direct else "tile_trilinear",
                                           positionProjection=chart, projectedPasses=projected_passes)


def rebuild_parent(main, gpu, groups, edits, source_id, identity_key, shared):
    """Relocate a private copy of a program table, including shared stages."""
    digest = hashlib.sha256(gpu).hexdigest()
    bytecode = hashlib.sha256()
    for offset, (_, patched) in sorted(edits.items()):
        bytecode.update(struct.pack("<II", offset, len(patched)))
        bytecode.update(patched)
    if source_id != SURFACE_PARENT:
        raise ValueError("禁止从军械库的共享武器材质生成涂装程序")
    version = "v6" if shared is not None else "v5"
    identity = murmur64_hash((f"content/mods/weaponpaint/emission/{version}/" + digest + "/" + bytecode.hexdigest()
                             + "/" + identity_key).encode("ascii"))
    source = bytearray(gpu)
    root_name = u32(gpu, 4)
    if root_name != source_id >> 32:
        raise ValueError("原生父材质不匹配")
    name_at = u32(gpu, 28) + 4
    if u32(gpu, name_at) != root_name:
        raise ValueError("原生父材质记录不匹配")
    for offset in (4, name_at):
        struct.pack_into("<I", source, offset, identity >> 32)
    if shared is not None:
        # The same template can be used by the body and the optic. A new
        # parent ID alone leaves both sets of passes under identical keys.
        variants = paint_variants(gpu)
        private = {}
        for old, entry in variants.items():
            key = murmur32_hash(f"content/mods/weaponpaint/variant/{identity:016x}/{old:08x}".encode("ascii"))
            if not key or key in variants or key in private:
                raise ValueError("涂装绘制变体编号冲突")
            private[key] = entry
            for at in entry[:2]:
                struct.pack_into("<I", source, at, key)
    sections, start = [], 0
    # Change every header and name reference, but write shared bytecode once.
    references = {}
    for group in groups:
        for stage in group.values():
            references.setdefault(stage.offset, []).append(stage)
    # The stock stage name is the upper half of Murmur64(DXBC). Keep this
    # convention in both the definition and every compact reference.
    stage_names = {stage.name: stage.raw for group in groups for stage in group.values()}
    for at, (record, patched) in sorted(edits.items()):
        name = murmur64_hash(patched) >> 32
        if not name or stage_names.setdefault(name, patched) != patched:
            raise ValueError("生成的着色器标识与另一程序冲突")
        for reference in references[at]:
            struct.pack_into("<II", source, reference.header, len(patched), name)
            struct.pack_into("<I", source, reference.name_offset, name)
    for at, (record, patched) in sorted(edits.items()):
        sections.extend([source[start:at], patched])
        start = record.end
    sections.append(source[start:])
    output = bytearray(b"".join(sections))
    struct.pack_into("<I", output, 8, len(output) - 8)
    struct.pack_into("<I", output, 24, len(output) - 8 - u32(output, 20))
    if shared is not None:
        # Sizes and names alone are insufficient. Each insertion also moves
        # later shared records, even in passes whose shaders were not edited.
        relocated = list(programs(bytes(output)))
        for header, distance, _ in compact_stage_links(output, relocated):
            struct.pack_into("<Q", output, header, distance)
    new_main = bytearray(main)
    struct.pack_into("<I", new_main, 16, len(output))
    checked = list(programs(bytes(output)))
    if shared is not None and verify_compact_links(output, checked) != shared:
        raise ValueError("紧凑材质共享着色器数量发生变化")
    if shared is not None and (paint_variants(output) != private or
                               sum(entry[2] for entry in private.values()) != len(checked)):
        raise ValueError("涂装绘制变体回读不匹配")
    for before, after in zip(groups, checked, strict=True):
        if before.keys() != after.keys():
            raise ValueError("原生着色器阶段回读不一致")
        for key, stage in before.items():
            expected = edits[stage.offset][1] if stage.offset in edits else stage.raw
            if after[key].raw != expected or after[key].textures != stage.textures or after[key].buffers != stage.buffers:
                raise ValueError("原生着色器或材质绑定回读不一致")
    return identity, bytes(new_main), bytes(output), checked
