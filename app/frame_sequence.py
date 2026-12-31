"""Composited RGBA clips. A frame hash always names a complete canvas, never a delta."""
from bisect import bisect_right
from itertools import accumulate
import hashlib
import io
import json
import math
import re

from PIL import Image, PngImagePlugin

MAX_FRAMES = 256
MAX_PIXELS = 32 * 1024 * 1024  # 128 MiB RGBA; one active clip
MAX_SOURCE_PIXELS = 512 * 1024 * 1024
MAX_DURATION = 600_000
FORMATS = ("GIF", "PNG", "WEBP")
VIDEO_HEADER = 4096
VIDEO_MAX_MS = 16_777_215  # native flipbook tick range at normal speed
VIDEO_MAX_EDGE = 2048


def validate(clip, poster):
    if not isinstance(clip, dict):
        raise ValueError("动图数据无效")
    # Preserve projects made before 1.8.0 without retaining the old bake path.
    if clip.get("detail") == "legacy":
        clip["detail"] = "fine"
    if clip.get("detail","fine") not in ("fine","high"):
        raise ValueError("动图清晰度设置无效")
    frames = clip.get("frames")
    delays = clip.get("durations")
    loops = clip.get("loops")
    speed = clip.get("speed")
    if (not isinstance(frames, list) or not 2 <= len(frames) <= MAX_FRAMES or frames[0] != poster or
            any(not isinstance(h, str) or not re.fullmatch(r"[0-9a-f]{64}", h) for h in frames)):
        raise ValueError("动图首帧或帧序列无效")
    if (not isinstance(delays, list) or len(delays) != len(frames) or
            any(type(ms) is not int or not 1 <= ms <= MAX_DURATION for ms in delays)):
        raise ValueError("动图每帧时长应在 1 到 600000 毫秒之间")
    if (type(loops) is not int or not 0 <= loops <= 65536 or type(speed) not in (float, int) or
            not math.isfinite(speed) or not .1 <= speed <= 8):
        raise ValueError("动图次数或播放速度无效")
    return frames


def frame_index(clip, seconds):
    ends = list(accumulate(clip["durations"]))
    t = max(0, seconds * 1000 * clip["speed"])
    # Match clipTime() in the workbench at exact millisecond boundaries.
    nearest = round(t)
    if abs(t - nearest) <= math.ulp(1.) * max(1, t) * 2:
        t = nearest
    if clip["loops"] and t >= ends[-1] * clip["loops"]:
        return len(ends) - 1
    return bisect_right(ends, t % ends[-1])


def _frame_png(image, origin, poster):
    # Distinguish a poster from a still image and from another clip with
    # the same first frame. An ordinary frame may be reused within the clip.
    info = PngImagePlugin.PngInfo()
    info.add_text("wp.clip", origin + ("/poster" if poster else "/frame"))
    buffer = io.BytesIO()
    image.save(buffer, "PNG", pnginfo=info, compress_level=3)
    blob = buffer.getvalue()
    return hashlib.sha256(blob).hexdigest(), blob


def read_video(stream, length):
    """Receive only sampled RGBA pixels from the local WebView2 decoder.

    Validate the exact body size before decoding. Keep the poster aside until
    the timeline is known. No source movie, sound or decoder is needed later.
    """
    if not 0 < length <= 4 * MAX_PIXELS + VIDEO_HEADER:
        raise ValueError("视频画面数据过大，请降低采样帧率")
    line = stream.readline(min(length, VIDEO_HEADER))
    if not line.endswith(b"\n"):
        raise ValueError("视频帧信息不完整")
    try:
        meta = json.loads(line)
        if not isinstance(meta, dict):
            raise ValueError()
        name = meta["name"]
        width, height, count = meta["width"], meta["height"], meta["count"]
        sw, sh = meta["sourceSize"]
        start, duration = meta["startMs"], meta["durationMs"]
    except (KeyError, ValueError, TypeError, RecursionError) as exc:
        raise ValueError("视频帧信息无效") from exc
    if (not isinstance(name, str) or not name.strip()
            or not all(type(x) is int for x in (width, height, count, sw, sh, start, duration))
            or not 1 <= width <= min(sw, VIDEO_MAX_EDGE) or not 1 <= height <= min(sh, VIDEO_MAX_EDGE)
            or not 2 <= count <= MAX_FRAMES or width * height * count > MAX_PIXELS
            or not 0 <= start <= 2**53 - 1 or not count <= duration <= min(VIDEO_MAX_MS, MAX_DURATION * count)
            or not max(sw, sh) <= 65535):
        raise ValueError("视频采样尺寸、帧数或时间范围无效")
    size = width * height * 4
    if length != len(line) + size * count:
        raise ValueError("视频画面长度与帧数不符")
    # Round boundaries, never the duration of an individual frame. This
    # preserves the selected interval even at rates such as 24 or 30 fps.
    ticks = [(2 * i * duration + count) // (2 * count) for i in range(count + 1)]
    delays = [b - a for a, b in zip(ticks, ticks[1:])]
    signature = hashlib.sha256(json.dumps([sw, sh, width, height, start, delays]).encode("ascii"))
    blobs, frames, cache = {}, [], {}
    for index in range(count):
        raw = stream.read(size)
        if len(raw) != size:
            raise ValueError("视频数据中断，请重新导入")
        key = hashlib.sha256(raw).digest()
        signature.update(key)
        if index == 0:
            first = raw
            continue
        if key not in cache:
            image = Image.frombytes("RGBA", (width, height), raw)
            identity, png = _frame_png(image, "mp4", False)
            cache[key] = identity
            blobs[identity] = png
        frames.append(cache[key])
    poster, png = _frame_png(Image.frombytes("RGBA", (width, height), first), "mp4/" + signature.hexdigest(), True)
    blobs[poster] = png
    clip = dict(frames=[poster, *frames], durations=delays, loops=0, speed=1)
    validate(clip, poster)
    return name, (sw, sh), start, (clip, blobs, "MP4", (width, height))


def decode(source, origin):
    """Read sequentially. APNG needs a separate RGBA canvas for source-over."""
    if source.format not in FORMATS or not getattr(source, "is_animated", False):
        return None
    fmt = source.format
    size = source.size
    pixels = source.width * source.height
    if pixels * 2 > MAX_PIXELS or max(size) > 8192:
        raise ValueError("动图画布过大，请降低分辨率")
    # APNG may have an independent poster that is not in its playback timeline.
    skip = int(fmt == "PNG" and source.info.get("default_image", False))
    count = source.n_frames - skip
    if count < 1 or count > MAX_FRAMES or pixels * count > MAX_SOURCE_PIXELS:
        raise ValueError("动图最多 256 帧，原始画布合计请控制在 5.36 亿像素内")
    scale = min(1., math.sqrt(MAX_PIXELS / (pixels * count)))
    target = tuple(max(1, int(length * scale)) for length in size)
    repeats = source.info.get("loop")
    loops = 1 if repeats is None else int(repeats)
    if fmt == "GIF" and loops:
        loops += int(repeats is not None)  # NETSCAPE counts repetitions after the first play
    delays, frames, blobs = [], [], {}
    canvas = Image.new("RGBA", size) if fmt == "PNG" else None
    for i in range(MAX_FRAMES + 1):
        try:
            source.seek(i + skip)
        except EOFError:
            break
        if i >= count or source.size != size:
            raise ValueError("动图帧数或画布尺寸与文件头不符")
        if canvas is not None:
            # PngImagePlugin's masked paste also interpolates the alpha channel,
            # and its first OVER can see a non-animation cover. Read the raw
            # updated rectangle without blending, then apply APNG disposal to
            # our own canvas. A PREVIOUS frame never modifies the saved state.
            box = source.dispose_extent
            blend, dispose = source.blend_op, source.dispose_op
            if (blend not in (0,1) or dispose not in (0,1,2) or not box or
                    not 0 <= box[0] < box[2] <= size[0] or not 0 <= box[1] < box[3] <= size[1]):
                raise ValueError("APNG 帧的混合方式、处置方式或更新区域无效")
            source.blend_op = PngImagePlugin.Blend.OP_SOURCE
            source.load()
            patch = source.crop(box).convert("RGBA")
            image = canvas.copy() if dispose == 2 else canvas
            if blend:
                image.alpha_composite(patch, dest=box[:2])
            else:
                image.paste(patch, box)
        else:
            source.load()  # WebP exposes duration only after load()
            image = source.convert("RGBA")
        delay = source.info.get("duration", 0)
        delays.append(max(1, round(delay)) if delay and delay > 0 else 100)
        if image.size != target:
            image = image.resize(target, Image.Resampling.LANCZOS)
        identity, blob = _frame_png(image, origin, i == 0)
        blobs[identity] = blob
        frames.append(identity)
        if canvas is not None and dispose == 1:
            canvas.paste((0,0,0,0), box)
    if len(frames) != count:
        raise ValueError("动图帧数据不完整")
    clip = dict(frames=frames, durations=delays, loops=loops, speed=1)
    if len(frames) > 1:
        validate(clip, frames[0])
    return clip, blobs, ("APNG" if fmt == "PNG" else fmt), target


def check_dimensions(clip, open_image, dimensions=None):
    # Shared only within one validation call. Per-clip limits still apply to
    # repeated frames and to different timelines using the same artwork.
    if dimensions is None:
        dimensions = {}
    size = None
    for identity in dict.fromkeys(clip["frames"]):
        if identity not in dimensions:
            with open_image(identity) as image:
                if image.format != "PNG" or max(image.size) > 8192 or image.is_animated:
                    raise ValueError("动图帧尺寸或类型不一致")
                dimensions[identity] = image.size
        width, height = dimensions[identity]
        if width * height * len(clip["frames"]) > MAX_PIXELS or (size and size != (width, height)):
            raise ValueError("动图帧尺寸或类型不一致")
        size = (width, height)

