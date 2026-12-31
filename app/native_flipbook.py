"""Private 27243501 surface material. Leave the original weapon and variant IDs untouched."""
from functools import lru_cache
import hashlib
import json
import math
import struct

import native_motion as motion
import native_optics
import native_shader as dx
import flipbook_detail as detail
from weapon_assets import thin

TAG = "flipbook-v1"
COLOR, MRA = thin("albedo"), thin("mra")
SLOTS = {COLOR, MRA, motion.LIGHT_TEXTURE}
MAX_CELLS = 256
LIGHT_FIELDS = ("emissive_power", "basecoloremissive_intensity", "emissive_color_contrast",
                "emissive_color_power", "resolution_setting")


def read_light_fields(material):
    """Read the five scalar values of the pinned emissive child template."""
    if len(material) != 320 or dx.u32(material,64) != 4 or dx.u32(material,104) != len(LIGHT_FIELDS):
        raise ValueError("动图子材质参数布局与模板不一致")
    table = 136 + 12*4
    start = table + len(LIGHT_FIELDS)*20
    names = {thin(name):name for name in LIGHT_FIELDS}
    values = {}
    offsets = set()
    for i in range(len(names)):
        kind,count,key,offset,stride = struct.unpack_from("<5I",material,table+i*20)
        if (kind or count or stride or key not in names or names[key] in values or
                offset not in range(16,36,4) or offset in offsets):
            raise ValueError("动图子材质标量描述无效")
        offsets.add(offset)
        values[names[key]] = struct.unpack_from("<f",material,start+offset)[0]
    return values


def verify_clock_layout(gpu):
    # The material container retains the hashed descriptors even without RDEF.
    # Require time (700) and delta_time (704) consecutively, under the same
    # viewport tables audited in lab/native_clock.py for this build.
    begin = 16 * motion.PIXEL_CLOCK_WORD + 12
    marker = b"".join(struct.pack("<5I",0,0,thin(name),offset,4) for name,offset in
                      (("time",begin),("delta_time",begin+4)))
    metadata = gpu[:dx.u32(gpu,20)]
    viewport = struct.pack("<II",thin(motion.CLOCK),1)
    tables = metadata.split(viewport)[1:]
    if len(tables) != 7 or any(not 0 <= table.find(marker) < 512 for table in tables):
        raise ValueError("原生材质场景时间字段与已核对的版本不一致")
    return begin


def verify_selectors(original, private):
    """A copied program can change names and byte counts, but never when
    the renderer selects a technique, its conditions, or its binding layout.
    Compare all metadata before the actual shader records, byte for byte.
    """
    start = dx.u32(original,20)
    lookup = dx.u32(original,28)
    if (start,lookup) != (dx.u32(private,20),dx.u32(private,28)):
        raise ValueError("动图绘制选择表位置改变")
    refs = dx.paint_variants(original)
    if list(refs.values()) != list(dx.paint_variants(private).values()):
        raise ValueError("动图绘制变体的位置或通道数量改变")
    expected = bytearray(original[:start])
    # Parent name, container length, program length, lookup name.
    mutable = [4,8,24,lookup+4]
    for definition, reference, _ in refs.values():
        mutable.extend((definition,reference))
    for at in mutable:
        expected[at:at+4] = private[at:at+4]
    if expected != private[:start]:
        raise ValueError("动图改变了原有绘制条件或变量布局")


def profile(clip, cells=None):
    count = len(clip["durations"]) if cells is None else cells
    columns = 1 << math.ceil(math.log2(math.sqrt(count)))
    rows = 1 << (math.ceil(count / columns) - 1).bit_length()
    return (TAG, columns, rows, clip["speed"], clip["loops"], tuple(clip["durations"]))


def clock_phase(rate, cycle, intro):
    """Reduce whole time units modulo the repeating tail before multiplying.

    Mixed speeds can need millions of ticks per second. Converting the whole
    elapsed tick count to uint saturates after minutes, even on short clips.
    Split whole units into digits, with constant reduced multipliers. Select
    the widest digits for which the sum (including the tail offset and the
    fractional remainder) fits SM5's 32-bit uint. Do not require GPU doubles.
    """
    scale = 1 << max(0, math.ceil(math.log2(rate)) - 24)
    per_unit = rate / scale
    whole_rate = int(per_unit)
    bias = min(1., rate / 1000.) * .0001
    for bits in (32, 16, 12, 10, 8, 6, 5):
        digits = [(i, (1 << min(bits,32-i))-1, (whole_rate << i) % cycle)
                  for i in range(0,32,bits)]
        if sum(mask*k for _,mask,k in digits) + 2*cycle < 1 << 32:
            break
    terms = [f"(((whole >> {i}u) & {mask}u) * {k}u)" for i,mask,k in digits if k]
    terms.extend([f"(part % {cycle}u)", f"{(-intro) % cycle}u"])
    code = [f"float units = max(0.0, source.z) * {scale}.0;",
            "uint whole = (uint)units;",
            f"uint part = (uint)(frac(units) * {per_unit:.9e} + (float)whole * {per_unit - whole_rate:.9e} + {bias:.9e});",
            f"uint phase = {intro}u + ({' + '.join(terms)}) % {cycle}u;"]
    if intro:
        code.append(f"if (elapsed + {bias:.9e} < {intro}.0) phase = (uint)(elapsed + {bias:.9e});")
    return code


def frame_code(delays, speed, loops, intro=0, order=()):
    # Keep timing in integer ticks; no dynamic indexing, resource or CB added.
    duration = sum(delays)
    if duration > 16_777_215:
        raise ValueError("单轮时长超过原生毫秒精度范围")
    if intro and (loops or not 0 < intro < duration):
        raise ValueError("有限动图和循环动图的分界无效")
    lines = [f"float elapsed = max(0.0, source.z) * {speed * 1000:.9e};"]
    lines += clock_phase(speed * 1000, duration - intro, intro)
    if not order and len(set(delays)) == 1:
        lines.append(f"uint frame = phase / {delays[0]}u;")
    else:
        # Balanced decisions also work with D3DCompiler's register-only SM5 output.
        ends = [sum(delays[:i]) for i in range(len(delays))]
        def find(lo, hi):
            if hi == lo + 1:
                return f"{order[lo] if order else lo}u"
            mid = (lo + hi) // 2
            return f"(phase < {ends[mid]}u ? {find(lo,mid)} : {find(mid,hi)})"
        lines.append("uint frame = " + find(0, len(delays)) + ";")
    if loops:
        last = order[-1] if order else len(delays)-1
        lines.append(f"if (elapsed >= {float(duration * loops):.9e}) frame = {last}u;")
    return "\n".join(lines)


def tracks(recipe):
    return recipe[6] if len(recipe) >= 7 else ()


def shared_mra(recipe):
    return len(recipe) >= 8 and recipe[7] == "shared-mra"


def intro_ticks(recipe):
    return recipe[8] if len(recipe) > 8 else 0


def uv_repeat(recipe):
    # A compact cell covers one aligned fraction of the original UV0 tile.
    # All triangles in its draw group belong to this same fraction.
    repeat = recipe[9] if len(recipe) > 9 else 1
    if type(repeat) is not int or repeat not in (1,2,4,8):
        raise ValueError("动图局部图集参数无效")
    return repeat


def cell_order(recipe):
    return recipe[10] if len(recipe)>10 else ()


def detail_layout(recipe):
    if len(recipe)<=11:
        return None
    if len(recipe)!=12 or uv_repeat(recipe)!=1:
        raise ValueError("动图局部坐标与精细图集冲突")
    layout=detail.validate(recipe[11])
    detail.grid_size(recipe[1:3],layout)
    return layout


def cell_count(recipe):
    order = cell_order(recipe)
    if not order:
        return len(recipe[5])
    if (len(order) != len(recipe[5]) or order[0] != 0 or
            any(type(i) is not int or not 0 <= i < len(order) for i in order) or
            set(order) != set(range(max(order)+1))):
        raise ValueError("动图帧与图集格子的映射无效")
    return max(order)+1


def companded_color(recipe):
    """Rectangular atlases use sqrt-linear RGB in their albedo texture only."""
    layout=detail_layout(recipe)
    return bool(layout and len(layout)==4)


def light_layout(recipe):
    """Each lighting track has its own frame grid in the existing light slot."""
    cols, rows = recipe[1:3]
    x = y = 1
    while x*y < len(tracks(recipe)):
        if cols*x < rows*y:
            x *= 2
        else:
            y *= 2
    return x,y


def light_code(recipe, gameplay):
    columns,rows = detail.grid_size(recipe[1:3],detail_layout(recipe))
    nx,_ = light_layout(recipe)
    lines = ["float3 combined = 0;"]
    for i, effect in enumerate(tracks(recipe)):
        x,y = (i % nx)*columns,(i // nx)*rows
        lines.append(f"float4 s{i} = atlas.SampleLevel(surfaceSampler, (cell + float2({x},{y}) + local) / grid, lod);")
        if not gameplay or effect[0] == "steady":
            lines.append(f"combined += s{i}.rgb;")
        elif effect[0] == "flow":
            _, speed, width, phase = effect
            lines.append(f"float d{i} = frac(source.z * {speed:.9e} + {phase/math.tau:.9e}) * {1+width:.9e} - s{i}.a;")
            lines.append(f"combined += s{i}.rgb * smoothstep(0,{width*.2:.9e},d{i}) * (1-smoothstep({width*.2:.9e},{width:.9e},d{i}));")
        elif effect[0] == "breathe":
            _, period, phase, low = effect
            lines.append(f"float b{i} = (1-cos(source.z * {math.tau/max(.1,period):.9e} + {phase:.9e})) * .5;")
            lines.append(f"combined += s{i}.rgb * lerp({low:.9e},1.0,b{i});")
        else:
            raise ValueError("未知动图发光效果")
    return "\n".join(lines + ["return float4(combined,1.0);"])


def source_for(recipe, gameplay, light=False, shared=False, albedo=False):
    tag, cols, rows, speed, loops, delays = recipe[:6]
    if tag != TAG or not 2 <= len(delays) <= MAX_CELLS or recipe[:6] != profile(
            dict(speed=speed, loops=loops, durations=delays),cell_count(recipe)):
        raise ValueError("逐帧图集布局无效")
    layout=detail_layout(recipe)
    cols,rows=detail.grid_size((cols,rows),layout)
    if shared:
        if light or not shared_mra(recipe):
            raise ValueError("动图共用参数贴图配置无效")
        cols = rows = 1
    choose = frame_code(delays, speed, loops, intro_ticks(recipe),cell_order(recipe)) if gameplay and not shared else "uint frame = 0u;"
    nx,ny = light_layout(recipe) if light else (1,1)
    scale=layout[1] if layout else uv_repeat(recipe)
    scale_code=f"{scale}.0"
    limit_axis="size.x"
    footprint="max(dot(dx,dx), dot(dy,dy))"
    cell_width=layout[0] if layout else 0
    if layout and len(layout)==4:
        cell_width,cell_height=detail.cell_size(layout[0],layout)
        scale_code=f"float2({scale*layout[0]/cell_width:.1f},{scale*layout[0]/cell_height:.1f})"
        limit_axis="min(size.x,size.y)"
        # Skewed islands or a grazing camera magnify a single derivative.
        # Use projected texel area, bounded to a 4:1 reduction of the major
        # footprint, so a long edge does not blur the perpendicular strokes.
        footprint="max(abs(dx.x * dy.y - dx.y * dy.x), max(dot(dx,dx), dot(dy,dy)) * .0625)"
    # Offset selection must stay outside the derivatives. For 16-texel
    # aligned rectangles only the first three mips have independent BC blocks.
    map_uv=detail.hlsl(layout) if layout else ""
    limit=f"min(lod, max(0.0, 2.0 + log2(size.x / {cell_width}.0)))" if layout else "lod"
    sample = (light_code(recipe,gameplay) if light and tracks(recipe) else
              "return atlas.SampleLevel(surfaceSampler, (cell + local) / grid, lod);")
    if albedo and companded_color(recipe):
        sample = ("float4 value = atlas.SampleLevel(surfaceSampler, (cell + local) / grid, lod); "
                  "return float4(value.rgb * value.rgb, value.a);")
    # Make derivatives independent of the cell jump and of wrap seams.
    # Clamp to pixel centers at the coarser of the two trilinear levels.
    # Stop at a full BC block per cell, before mips can mix adjacent frames.
    return f"""
    Texture2D<float4> atlas : register(t0);
    SamplerState surfaceSampler : register(s0);
    float4 main(float3 source : TEXCOORD0) : SV_Target {{
        {choose}
        uint w, h;
        atlas.GetDimensions(w,h);
        float2 grid = float2({cols*nx}, {rows*ny});
        float2 cell = float2(frame % {cols}u, frame / {cols}u);
        float2 size = float2(w,h) / grid;
        float2 uv = source.xy * {scale_code};
        float2 dx = ddx(uv) * size;
        float2 dy = ddy(uv) * size;
        {map_uv}
        float lod = 0.5 * log2(max(1.0, {footprint}));
        lod = {limit};
        lod = min(lod, max(0.0, log2({limit_axis})-2.0));
        float2 edge = (0.5001 * exp2(ceil(lod))) / size;
        float2 local = clamp({"uv" if layout else "frac(uv)"}, edge, 1.0-edge);
        // A 4096-wide atlas then needs at most 24 significant bits even
        // after adding its cell offset. Keep derivatives unquantized.
        local = round(local * size * 4096.0) / (size * 4096.0);
        {sample}
    }}"""


@lru_cache(maxsize=16)
def snippet(recipe, gameplay, light=False, shared=False, albedo=False):
    return dx.compile_shader(source_for(recipe, gameplay, light, shared, albedo))


def surface_pixel(record, recipe, gameplay):
    """Only replace albedo, MRA and (in the non-mission pass) emission.
    Copy back through the original write mask so live packed channels survive.
    """
    blocks = dx.chunks(record.raw)
    instructions = list(dx.instructions(blocks[b"SHEX"]))
    slots = {slot for key, slot in record.textures.items() if key in SLOTS}
    temps = next(line for op,line in instructions if op == motion.DCL_TEMPS)
    scratch = temps[1]
    time = None
    if gameplay:
        if not any(op == motion.DCL_CB and line[2] == 0 and line[3] > 43 for op,line in instructions):
            raise ValueError("底色程序缺少场景时钟")
        time = [2 | 2 << 2 | 3 << 4 | 8 << 12 | 2 << 20, 0, 43]
    updated, found = [], []
    for op, line in instructions:
        if op == motion.SAMPLE:
            args = motion._operands(line)
            dest, coord, texture, sampler = args
            if texture[3][0] in slots:
                if dest[2] != motion.TEMP or ((line[texture[0]] >> 4) & 255) != 0xe4:
                    raise ValueError("逐帧贴图采样写入通道不匹配")
                found.append(texture[3][0])
                args[0] = (*dest[:3], [scratch])
                light = texture[3][0] == record.textures.get(motion.LIGHT_TEXTURE)
                shared = shared_mra(recipe) and texture[3][0] == record.textures.get(MRA)
                albedo = texture[3][0] == record.textures.get(COLOR)
                code = snippet(recipe,gameplay,light,shared,albedo)
                extra, total = motion._connect(code, scratch + 1, args, (line, time))
                temps[1] = max(temps[1], total)
                updated.extend(extra)
                updated.append(dx.mov(line[dest[0]:dest[1]], [0x100e46, scratch]))
                continue
        updated.append(line)
    if sorted(found) != sorted(slots):
        raise ValueError("逐帧材质的贴图槽未逐项替换")
    blocks[b"SHEX"] = dx.code_with(blocks[b"SHEX"], updated)
    return dx.make_container(blocks, len(record.raw) % 8)


def specialize(main, gpu, recipe, aperture=None):
    digest = hashlib.sha256(gpu).hexdigest()
    if digest != motion.COMPACT_SURFACE_SHA256:
        raise ValueError("动图只支持已核对的 27243501 武器材质")
    time_offset = verify_clock_layout(gpu)
    groups = list(dx.programs(gpu))
    shared = dx.verify_compact_links(gpu, groups)
    edits = {}
    armory = color = light = 0
    for group in groups:
        vs, ps = group[0], group[4]
        if SLOTS.isdisjoint(ps.textures):
            continue
        clock = any(binding[1:] == (816,0,1) for binding in vs.buffers)
        emission = clock and motion.LIGHT_TEXTURE in ps.textures
        if emission:
            light += 1
            patched, semantic = motion.patch_pixel(ps.raw, snippet(recipe, True, True), True, ps.textures[motion.LIGHT_TEXTURE])
            edits[vs.offset] = (vs, motion.patch_vertex(vs.raw, semantic, 0))
        else:
            if clock != any(binding[1:] == (816,0,1) for binding in ps.buffers):
                raise ValueError("动图顶点与像素时钟不匹配")
            color += int(clock)
            armory += int(not clock)
            if ps.offset in edits:
                continue
            patched = surface_pixel(ps, recipe, clock)
        if ps.offset in edits and edits[ps.offset][1] != patched:
            raise ValueError("动图共享绘制阶段冲突")
        edits[ps.offset] = (ps, patched)
    if (color,light,armory) != (7,5,10):
        raise ValueError("动图绘制通道数量不符")
    if aperture:
        seen = set()
        for group in groups:
            if any(b[1:] == (816,0,1) for b in group[0].buffers):
                for stage in (0,4):
                    record = group[stage]
                    if record.offset in seen:
                        continue
                    seen.add(record.offset)
                    raw = edits.get(record.offset,(None,record.raw))[1]
                    edits[record.offset] = (record, native_optics.patch(raw, aperture, stage == 0))
    key = json.dumps((recipe,None,aperture), separators=(",",":"), allow_nan=False)
    identity, header, output, checked = motion.rebuild_parent(
        main,gpu,groups,edits,motion.SURFACE_PARENT,key,shared)
    verify_selectors(gpu,output)
    uv = motion.verify_native_coordinates(checked)
    apertures = native_optics.verify(checked) if aperture else 0
    return identity, header, output, dict(originalSha256=digest, profile=recipe, colorPasses=color,
        gameplayPasses=light, armoryPasses=armory, sharedStages=shared, positionProjection=None,
        nativeUVPasses=uv, aperture=aperture, aperturePasses=apertures,
        boundedSampling="flipbook_uv0_trilinear_bc4x4", flipbook=True,
        clockField="global_viewport.time",clockOffset=time_offset,
        sharedMRA=shared_mra(recipe), uvRepeat=uv_repeat(recipe), gameValidated=False)

