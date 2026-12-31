"""DXBC containers and the material program table used by the baked surface shader."""

import ctypes
import math
import struct
from dataclasses import dataclass


def u32(data, offset):
    return struct.unpack_from("<I", data, offset)[0]


def words(data):
    return list(struct.unpack(f"<{len(data) // 4}I", data))


def pack_words(values):
    return struct.pack(f"<{len(values)}I", *values)


def cstring(data, offset):
    return data[offset:data.index(0, offset)].decode("ascii")


_MD5_SHIFTS = ((7, 12, 17, 22), (5, 9, 14, 20), (4, 11, 16, 23), (6, 10, 15, 21))
_MD5_CONSTANTS = [int(abs(math.sin(i)) * (1 << 32)) for i in range(1, 65)]
_MASK = 0xffffffff


def shader_digest(container):
    """DXBC uses the MD5 transform with its own length words and block layout."""
    payload = container[20:]
    bits = len(payload) * 8
    tail_at = len(payload) & ~63
    tail = payload[tail_at:]
    length = struct.pack("<I", bits)
    closing = struct.pack("<I", (bits >> 2) | 1)
    if len(tail) >= 56:
        ending = tail + b"\x80" + bytes(63 - len(tail)) + length + bytes(56) + closing
    else:
        ending = length + tail + b"\x80" + bytes(55 - len(tail)) + closing
    stream = payload[:tail_at] + ending
    state = [0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476]
    for offset in range(0, len(stream), 64):
        block = struct.unpack_from("<16I", stream, offset)
        a, b, c, d = state
        for i in range(64):
            round_id = i // 16
            if round_id == 0:
                f, j = (b & c) | (~b & d), i
            elif round_id == 1:
                f, j = (d & b) | (~d & c), (5 * i + 1) % 16
            elif round_id == 2:
                f, j = b ^ c ^ d, (3 * i + 5) % 16
            else:
                f, j = c ^ (b | ~d), (7 * i) % 16
            s = _MD5_SHIFTS[round_id][i % 4]
            n = (a + f + _MD5_CONSTANTS[i] + block[j]) & _MASK
            a, b, c, d = d, (b + ((n << s) | (n >> (32 - s)))) & _MASK, b, c
        state = [(x + y) & _MASK for x, y in zip(state, (a, b, c, d), strict=True)]
    return pack_words(state)


def chunks(shader):
    if shader[:4] != b"DXBC" or u32(shader, 24) != len(shader):
        raise ValueError("原生着色器容器格式无效")
    return {shader[at:at + 4]: shader[at + 8:at + 8 + u32(shader, at + 4)]
            for at in struct.unpack_from(f"<{u32(shader, 28)}I", shader, 32)}


def make_container(blocks, alignment=0):
    # A private chunk rounds out the record without moving subsequent GPU data across its alignment.
    blocks = dict(blocks)
    size = 32 + len(blocks) * 4 + sum(8 + len(raw) for raw in blocks.values())
    if size % 8 != alignment:
        blocks[b"PRIV"] = blocks.get(b"PRIV", b"") + (b"\0" * (0 if b"PRIV" not in blocks else 4))
    offset = 32 + len(blocks) * 4
    positions, raw_chunks = [], []
    for tag, raw in blocks.items():
        positions.append(offset)
        chunk = tag + struct.pack("<I", len(raw)) + raw
        raw_chunks.append(chunk)
        offset += len(chunk)
    if offset % 8 != alignment:
        raise ValueError("原生着色器的记录对齐无效")
    output = b"DXBC" + bytes(16) + struct.pack("<III", 1, offset, len(blocks)) + pack_words(positions) + b"".join(raw_chunks)
    return output[:4] + shader_digest(output) + output[20:]


def reflection(block):
    cb_count, cb_offset, binding_count, binding_offset = struct.unpack_from("<4I", block)
    buffers = {}
    for i in range(cb_count):
        values = struct.unpack_from("<6I", block, cb_offset + i * 24)
        buffers[cstring(block, values[0])] = values
    resources = {}
    for i in range(binding_count):
        values = struct.unpack_from("<8I", block, binding_offset + i * 32)
        resources[cstring(block, values[0])] = values
    return buffers, resources


def signature(block):
    return {(cstring(block, name), index): (register, masks & 255)
            for name, index, _, _, register, masks in (
                struct.unpack_from("<6I", block, 8 + i * 24) for i in range(u32(block, 0)))}


def instructions(code):
    values = words(code)
    if values[1] != len(values):
        raise ValueError("原生着色器指令长度无效")
    at = 2
    while at < len(values):
        opcode = values[at] & 0x7ff
        length = values[at + 1] if opcode == 53 else (values[at] >> 24) & 127
        if not length or at + length > len(values):
            raise ValueError("原生着色器指令越界")
        yield opcode, values[at:at + length]
        at += length


def code_with(original, instructions_out):
    flat = [word for instruction in instructions_out for word in instruction]
    return pack_words([u32(original, 0), len(flat) + 2, *flat])


def operands(instruction):
    cursor = 1
    extension = instruction[0]
    while extension >> 31:
        extension = instruction[cursor]
        cursor += 1
    while cursor < len(instruction):
        start = cursor
        token = instruction[cursor]
        cursor += 1
        extension = token
        while extension >> 31:
            extension = instruction[cursor]
            cursor += 1
        kind = (token >> 12) & 255
        if kind in (4, 5):
            components = (0, 1, 4)[token & 3]
            cursor += components * (kind - 3)
            indexes = []
        else:
            dimension = (token >> 20) & 3
            if any((token >> (22 + index * 3)) & 7 for index in range(dimension)):
                raise ValueError("原生动画指令使用了不支持的寄存器寻址")
            indexes = list(range(cursor, cursor + dimension))
            cursor += dimension
        if cursor > len(instruction):
            raise ValueError("原生着色器操作数越界")
        yield start, cursor, kind, indexes


def mov(destination, source):
    return [54 | ((1 + len(destination) + len(source)) << 24), *destination, *source]


def _export(dll, name, arguments, result):
    lib = ctypes.WinDLL(dll)
    fn = getattr(lib, name)
    fn.argtypes = arguments
    fn.restype = result
    return fn


def read_blob(pointer):
    vtable = ctypes.cast(pointer, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    as_pointer = ctypes.WINFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p)(vtable[3])
    length = ctypes.WINFUNCTYPE(ctypes.c_size_t, ctypes.c_void_p)(vtable[4])
    release = ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(vtable[2])
    try:
        return ctypes.string_at(as_pointer(pointer), length(pointer))
    finally:
        release(pointer)


def compile_shader(source, target=b"ps_5_0"):
    c = ctypes
    compiler = _export("d3dcompiler_47", "D3DCompile",
                       [c.c_char_p, c.c_size_t, c.c_char_p, c.c_void_p, c.c_void_p, c.c_char_p,
                        c.c_char_p, c.c_uint, c.c_uint, c.POINTER(c.c_void_p), c.POINTER(c.c_void_p)], c.c_long)
    blob, errors = c.c_void_p(), c.c_void_p()
    raw = source.encode("ascii")
    result = compiler(raw, len(raw), None, None, None, b"main", target, 1 << 15, 0, c.byref(blob), c.byref(errors))
    message = read_blob(errors).decode("ascii", errors="replace").strip("\0") if errors else ""
    if result or not blob:
        raise ValueError("原生动画着色器编译失败 " + message)
    return read_blob(blob)


def disassemble(shader):
    c = ctypes
    compiler = _export("d3dcompiler_47", "D3DDisassemble",
                       [c.c_char_p, c.c_size_t, c.c_uint, c.c_char_p, c.POINTER(c.c_void_p)], c.c_long)
    blob = c.c_void_p()
    if compiler(shader, len(shader), 0, None, c.byref(blob)) or not blob:
        raise ValueError("原生着色器反汇编失败")
    return read_blob(blob).decode("ascii", errors="replace").strip("\0")


@dataclass(frozen=True)
class ShaderRecord:
    header: int
    offset: int
    raw: bytes
    name: int
    name_offset: int
    buffers: tuple
    textures: dict

    @property
    def end(self):
        return self.offset + len(self.raw)


def programs(gpu):
    """Read the ordered program records while retaining their native byte offsets."""
    definitions = {}
    begin = u32(gpu, 20)
    if u32(gpu, 8) != len(gpu) - 8 or u32(gpu, 24) != len(gpu) - 8 - begin:
        raise ValueError("原生着色器资源段长度不符")
    count = u32(gpu, begin + 8)
    position = (begin + 104 + 7) & ~7
    counts = [u32(gpu, position + i * 16) for i in range(count)]
    position += count * 16

    def skip_padding(at):
        while at < len(gpu) and gpu[at] == 0:
            at += 1
        return at

    for number in counts:
        headers = []
        for _ in range(number):
            if not 0 < gpu[position] < 128:
                raise ValueError("原生着色器阶段标记无效")
            textures = u32(gpu, position + 16)
            stages = [position + 32 + i * 80 for i in range(6)]
            headers.append((textures, stages))
            position = skip_padding(position + 520)
        for texture_count, stages in headers:
            position = (position + 4 + u32(gpu, position) * 4 + 7) & ~7
            while u32(gpu, position) != 0xffffffff:
                position += 16
            position += 24
            samplers = sum(struct.unpack_from("<Q", gpu, position + i * 24 + 8)[0]
                           for i in range(texture_count))
            position += texture_count * 24 + samplers * 16
            program = {}
            for stage, head in enumerate(stages):
                length, expected_name = struct.unpack_from("<II", gpu, head)
                if not length:
                    continue
                # Repeated stages can refer to a single bytecode definition.
                # Every occurrence still carries a name and its own binding table.
                if gpu[position:position + 4] == b"DXBC":
                    offset = position
                    code = gpu[offset:offset + length]
                    chunks(code)
                    position += length
                    definitions[expected_name] = offset, code
                elif expected_name in definitions:
                    offset, code = definitions[expected_name]
                    if len(code) != length:
                        raise ValueError("共享着色器长度不一致")
                else:
                    raise ValueError("找不到共享着色器的程序定义")
                name = u32(gpu, position)
                if name != expected_name:
                    raise ValueError("原生着色器标识不匹配")
                end = (position + 4 + 7) & ~7
                ncb, nt, ns = (u32(gpu, head + field) for field in (16, 32, 64))
                if end + 16 * (ncb + nt) + 12 * ns > len(gpu):
                    raise ValueError("原生着色器绑定表越界")
                buffers = tuple(struct.iter_unpack("<4I", gpu[end:end + ncb * 16]))
                end += ncb * 16
                textures = {key: slot for key, _, slot, _ in struct.iter_unpack("<4I", gpu[end:end + nt * 16])}
                program[stage] = ShaderRecord(head, offset, code, name, position, buffers, textures)
                end += 16 * nt + 12 * ns
                next_stage = next((s for s in range(stage + 1, len(stages)) if u32(gpu, stages[s])), None)
                if next_stage is None:
                    position = skip_padding(end)
                else:
                    # A shared shader ID can start with zero. Advance over only
                    # the empty stage slots before reading that four-byte ID.
                    position = ((end + 7) & ~7) + 8 * (next_stage - stage - 1)
                    if any(gpu[end:position]):
                        raise ValueError("原生着色器阶段间隔无效")
            yield program
    if position != len(gpu):
        raise ValueError("原生着色器程序表尾部长度不符")


def paint_variants(gpu):
    """Pair each 27243501 character_emissive variant with its technique lookup.

    A variant selects a block of passes. Its name is distinct from both the
    parent material name and the names of individual DXBC stages. Only the
    definition and its lookup key belong to the copy. Technique names, the
    conditions that select each variant and the order of passes stay shared.
    """
    if len(gpu) < 48:
        raise ValueError("绘制变体表不完整")
    start, lookup = u32(gpu, 20), u32(gpu, 28)
    count = u32(gpu, 44)
    blocks = (start + 104 + 7) & ~7
    if (u32(gpu, 36) != 44 or count != 19 or lookup < 48 + 88 * count
            or lookup + u32(gpu, 32) != start or blocks + 16 * count > len(gpu)
            or u32(gpu, start + 8) != count or u32(gpu, lookup + 20) != 8):
        raise ValueError("绘制变体表与涂装模板不符")
    techniques = (lookup + 28 + 7) & ~7
    cursor = techniques + 8 * 24
    if cursor > start:
        raise ValueError("绘制变体选择表越界")
    refs = []
    for i in range(8):
        n = u32(gpu, techniques + 24 * i + 16)
        if len(refs) + n > count or cursor + n * 24 > start:
            raise ValueError("绘制变体引用数量错误")
        # Each technique stores all its references before its condition code.
        records = range(cursor, cursor + 24 * n, 24)
        refs.extend(records)
        cursor += 24 * n + sum(u32(gpu, at + 16) for at in records)
    if cursor != start or len(refs) != count:
        raise ValueError("绘制变体引用表与程序段不匹配")
    result = {}
    for i, ref in enumerate(refs):
        definition = 48 + 88 * i
        key = u32(gpu, definition)
        passes = u32(gpu, definition + 80)
        if not key or key in result or key != u32(gpu, ref):
            raise ValueError("绘制变体编号重复或引用不匹配")
        if not passes or passes != u32(gpu, blocks + 16 * i):
            raise ValueError("绘制变体与绘制程序数量不符")
        result[key] = (definition, ref, passes)
    return result


def compact_stage_links(gpu, groups):
    """Locate the six serialized back-references per program in build 27243501.

    The 8 bytes *preceding* a stage's size hold a distance, not padding.
    A definition has distance zero. A reference counts back from its local
    name to the first DXBC. Even empty stages share an eight-byte record.
    Derive the expected distances from the serialized records, independently
    of the distances present in the headers.
    """
    empty = None
    for group in groups:
        if set(group) != {0, 4}:
            raise ValueError("紧凑材质程序的阶段布局不匹配")
        for index, count in ((0, 3), (4, 1)):
            stage = group[index]
            inline = stage.end == stage.name_offset
            distance = 0 if inline else stage.name_offset - stage.offset
            if distance < 0 or gpu[stage.offset:stage.offset + 4] != b"DXBC":
                raise ValueError("紧凑材质缺少着色器定义")
            yield stage.header - 8, distance, index
            ncb, nt, ns = (u32(gpu, stage.header + field) for field in (16, 32, 64))
            end = ((stage.name_offset + 11) & ~7) + 16 * (ncb + nt) + 12 * ns
            start = (end + 7) & ~7
            if empty is None:
                empty = start
            for step in range(1, count + 1):
                slot = start + (step - 1) * 8
                if gpu[slot:slot + 8] != bytes(8):
                    raise ValueError("紧凑材质空阶段记录不匹配")
                yield stage.header + step * 80 - 8, slot - empty, index + step


def verify_compact_links(gpu, groups):
    shared = 0
    for header, expected, index in compact_stage_links(gpu, groups):
        if struct.unpack_from("<Q", gpu, header)[0] != expected:
            raise ValueError(f"共享着色器回指错误，阶段 {index}，偏移 {header}")
        shared += int(index in (0, 4) and expected != 0)
    return shared
