"""Versioned projects, asset locks and per-host assembly instances."""
from pathlib import Path
from collections import defaultdict
from functools import lru_cache
import base64
import copy
import hashlib
import io
import json
import math
import os
import re
import threading
import time
import uuid
import zipfile

from PIL import Image, ImageDraw, ImageFont, UnidentifiedImageError
from compute_runtime import np
from weapon_assets import explosion_layout
import surface_fit
import frame_sequence

APP = Path(__file__).resolve().parent
INSTALL = APP.parent
VERSION = "1.8.0"
STOCK_154 = "15e1521451a3f2364b6360880db44d9b6df5cee096392b52e8936a8bb7da6878"
STOCK_155 = "2d147a44162328026a32e0ff674ebc8c5c9144c4b63762bf5cc701be0bcc189a"
ZIP_TIME = (1980, 1, 1, 0, 0, 0)
FORMAT = "HD2WeaponPaintProject"
SCHEMA_VERSION = 1
ANIMATION_SCHEMA = 2
BASE_IMAGE_SCHEMA = 3
FACE_SCHEMA = 4
LOCK = threading.RLock()


def json_bytes(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic_write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Do not duplicate the full asset name in a temporary path on Windows.
    pending = path.with_name("." + uuid.uuid4().hex + ".pending")
    try:
        with pending.open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        for attempt in range(6):
            try:
                os.replace(pending, path)
                break
            except PermissionError as error:
                if getattr(error, "winerror", None) not in (5, 32, 33):
                    raise
                # Windows readers may briefly deny replacement. A concurrent
                # writer of an identical content-addressed asset has already finished.
                try:
                    if path.stat().st_size == len(data) and path.read_bytes() == data:
                        break
                except (FileNotFoundError, PermissionError):
                    pass
                if attempt == 5:
                    raise
                time.sleep(.02 * 2**attempt)
    finally:
        pending.unlink(missing_ok=True)


def data_root():
    value = os.environ.get("HD2_WEAPON_DATA_DIR")
    settings = INSTALL / "settings.json"
    if not value and settings.exists():
        value = json.loads(settings.read_text(encoding="utf-8-sig")).get("dataDirectory")
    path = Path(value or "data")
    path = (INSTALL / path).resolve() if not path.is_absolute() else path.resolve()
    if "steamapps/common/helldivers 2" in path.as_posix().lower():
        raise ValueError("请选择制作目录保存数据")
    path.mkdir(parents=True, exist_ok=True)
    return path


DATA = data_root()
STOCK_ROOT = INSTALL / "data/assets/stock"
BUILTIN = STOCK_ROOT
EXPORT_ROOT = INSTALL / "mod"
EXPORT_ROOT.mkdir(parents=True, exist_ok=True)


def accessory_index(root):
    path = root / "accessory_catalog.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"weapons": {}, "modelHashes": {}}


def resolve_fixed_attachments(catalog):
    """Apply native slot constraints without changing signed files or project asset locks."""
    for row in catalog.get("weapons", ()):
        config = row.get("configuration", {})
        slots = config.get("customization_slots")
        fixed = config.get("effective_references", {}).get("UnderbarrelPath", {}).get("hash")
        if slots is None or "Underbarrel" in slots or not fixed:
            continue
        choices = [item for item in row["attachments"] if item["role"] == "underbarrel"]
        default = next((item for item in choices if item.get("default") and item["unitId"] == fixed
                        and not item.get("empty") and not item.get("unavailable")), None)
        if default is None or (len(choices) == 1 and default.get("nativeName") != "Trenchgun Bayonet"):
            continue
        if default.get("nativeName") == "Trenchgun Bayonet":
            default["label"] = "匕首（原装）"
        default["fixed"] = True
        row["attachments"] = [item for item in row["attachments"]
                              if item["role"] != "underbarrel" or item is default]
    return catalog


def read_catalog(root):
    raw = (root / "catalog.json").read_bytes()
    catalog = json.loads(raw)
    if catalog.get("version") == "1.5.4" and hashlib.sha256(raw).hexdigest() == STOCK_154:
        # A portable project can be opened before local game assets are ready.
        # Only offer the approved variants that its original host could embed.
        with zipfile.ZipFile(APP / "assets/stock_recipe.zip") as archive:
            current = archive.read("catalog.json")
        if hashlib.sha256(current).hexdigest() == STOCK_155:
            menus = {v["weaponId"]: v for v in json.loads(current)["weapons"]}
            for row in catalog["weapons"]:
                revised = menus[row["weaponId"]]
                for field in ("attachments", "magazines"):
                    embedded = {(item["variantId"], item["unitId"]) for item in row[field]}
                    row[field] = [item for item in revised[field]
                                  if (item["variantId"], item["unitId"]) in embedded]
                row["attachmentAliases"] = revised.get("attachmentAliases", {})
                if "catalogNote" not in revised:
                    row.pop("catalogNote", None)
    if "indexHashes" not in catalog:
        choices = accessory_index(root)["weapons"]
        catalog["weapons"] = [dict(row, **choices.get(row["weaponId"], {})) for row in catalog["weapons"]]
    return resolve_fixed_attachments(catalog)


CATALOG = {"categories": {}, "weapons": []}
BUILTIN_FILES = {}
STOCK_PACKS = {}
WEAPONS = {}
PACK_HASH = None


def stock_selection():
    try:
        value = json.loads((DATA / "assets/active_stock.json").read_bytes())
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def stock_manifest(root):
    try:
        manifest = json.loads((root / "asset_manifest.json").read_bytes())
        if (manifest["packId"] == "builtin" and manifest["version"] == root.name and
                manifest["schemaVersion"] == 1 and str(manifest["gameBuild"]).isdecimal() and
                manifest["catalogHash"] == file_hash(root / "catalog.json") and isinstance(manifest["files"], dict)):
            return manifest
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def stock_info():
    """Only the shipped recipe may select a built-in catalog, including after an overlay install."""
    with zipfile.ZipFile(APP / "assets/stock_recipe.zip") as archive:
        info = json.loads(archive.read("asset_info.json"))
        digest = hashlib.sha256(archive.read("catalog.json")).hexdigest()
    if (info.get("packId") != "builtin" or info.get("schemaVersion") != 1 or
            not re.fullmatch(r"[0-9]+(?:\.[0-9]+)*", str(info.get("version", ""))) or
            not str(info.get("gameBuild", "")).isdecimal() or info.get("catalogHash", digest) != digest):
        raise ValueError("原装资源配方信息无效")
    return dict(info, catalogHash=digest)


def load_builtin_pack():
    global BUILTIN, CATALOG, BUILTIN_FILES, PACK_HASH, STOCK_PACKS
    with LOCK:
        info = stock_info()
        root = STOCK_ROOT / info["version"]
        active = info["catalogHash"]
        manifest = stock_manifest(root)
        catalog = None
        if (manifest and manifest["catalogHash"] == active and
                str(manifest["gameBuild"]) == str(info["gameBuild"])):
            candidate = json.loads((root / "catalog.json").read_bytes())
            if all((root / name).is_file() and file_hash(root / name) == sha
                   for name, sha in candidate.get("indexHashes", {}).items()):
                catalog = resolve_fixed_attachments(candidate)
        for weapon in CATALOG.get("weapons", ()):
            WEAPONS.pop(weapon["weaponId"], None)
        for alias in CATALOG.get("weaponAliases", {}):
            WEAPONS.pop(alias, None)
        if catalog is None:
            BUILTIN, CATALOG = root, {"categories": {}, "weapons": []}
            BUILTIN_FILES, PACK_HASH, STOCK_PACKS = {}, None, {}
            return
        WEAPONS.update({row["weaponId"]: row for row in catalog["weapons"]})
        WEAPONS.update({old: dict(WEAPONS[current], weaponId=old) for old, current in catalog.get("weaponAliases", {}).items()})
        BUILTIN, CATALOG, BUILTIN_FILES = root, catalog, manifest["files"]
        PACK_HASH, STOCK_PACKS = active, {active: (root, manifest)}


load_builtin_pack()


@lru_cache(maxsize=16)
def casing_index(root):
    path = root / "casing_units.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"weapons": {}, "modelHashes": {}}


def safe_name(value):
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", str(value)).strip(" .")[:90]
    if not name or name.upper().split(".")[0] in ("CON", "PRN", "AUX", "NUL", *("COM" + str(i) for i in range(1, 10)), *("LPT" + str(i) for i in range(1, 10))):
        raise ValueError("请输入有效的工程名称")
    return name


def inside(root, relative):
    path = (Path(root) / relative).resolve()
    if not path.is_relative_to(Path(root).resolve()):
        raise ValueError("文件路径超出制作目录")
    return path


def export_staging(identity):
    if not isinstance(identity, str) or not re.fullmatch(r"[0-9a-f]{32}", identity):
        raise ValueError("导出作业 ID 无效")
    root = (DATA / "tmp").resolve()
    path = root / ("export-" + identity)
    if path.resolve() != path:
        raise ValueError("导出作业的临时路径无效")
    return path


def new_project():
    with LOCK:
        ready = [row for row in CATALOG["weapons"] if row["status"] == "ready"]
        if not ready:
            raise ValueError("请先准备本机游戏资源")
        first = next((row for row in ready if "Reprimand" in row["englishName"]), ready[0])
        key = "builtin." + STOCK_PACKS[PACK_HASH][1]["version"]
        return dict(format=FORMAT, schemaVersion=SCHEMA_VERSION, projectId=uuid.uuid4().hex, revision=0,
                    name="我的武器涂装", activePackKey=key, assetLocks={key: PACK_HASH},
                    activeWeaponId=first["weaponId"], weapons={}, layers=[], colors=[], links=[],
                    viewState=dict(exploded=False, distance=0, selected=[], selectedQuads={},
                                   camera=None, environment="neutral", mode="select", selectionMode="component", paintScope="selection", hiddenParts=[], restoredParts=[]))


def paint_layers(project):
    colors = project.get("colors", [])
    # Recolouring a component must never cover its image or replace a decal.
    return sorted(colors, key=lambda item: isinstance(item, dict) and item.get("kind") == "baseImage") + project["layers"]


def emission_masks(layer, *, include_saved=True):
    settings = layer.get("emission", {})
    # Save inactive manual masks in portable projects, but never bake them
    # into a whole-image light or load them into its texture cache.
    for colors in (settings, settings.get("customColors") if include_saved else None):
        if not colors:
            continue
        if colors.get("maskHash"):
            yield colors["maskHash"]
        for region in colors.get("regions", []):
            yield region["maskHash"]


def layer_images(layer):
    if "animation" in layer:
        if layer.get("kind") not in ("decal", "baseImage"):
            raise ValueError("动图只能用于贴花或部件底图")
        yield from frame_sequence.validate(layer["animation"], layer.get("imageHash"))
    elif layer.get("imageHash"):
        yield layer["imageHash"]
    yield from emission_masks(layer)


def validate_emission(layer):
    settings = layer.get("emission", {})
    if not isinstance(settings, dict) or settings.get("mode", "static") not in ("static", "breathe", "flow"):
        raise ValueError("发光模式无效")
    for key in ("intensity", "minimum", "maximum"):
        value = settings.get(key, 0)
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError("发光强度应大于或等于零")
    for key in ("phase", "period", "speed", "width"):
        if key in settings and (not isinstance(settings[key], (int, float)) or not math.isfinite(settings[key])):
            raise ValueError("发光动画参数无效")
    if settings.get("mode") == "breathe" and (
            settings.get("period", 0) <= 0 or settings.get("minimum", 0) > settings.get("maximum", 0)):
        raise ValueError("呼吸周期或强度范围无效")
    if settings.get("mode") == "flow":
        extent = settings.get("range")
        if (not 0 < settings.get("speed", 0) <= 20 or not 0 < settings.get("width", 0) <= 1 or
                settings.get("direction") not in ("frontToBack", "backToFront") or
                not isinstance(extent, list) or len(extent) != 2 or
                not all(isinstance(value, (int, float)) and math.isfinite(value) for value in extent) or
                extent[0] >= extent[1]):
            raise ValueError("流光速度、宽度、方向或模型范围无效")
    validate_light_colors(layer, settings)
    if "customColors" in settings:
        saved = settings["customColors"]
        if (layer.get("kind") not in ("decal", "text") or not layer.get("imageHash")
                or not isinstance(saved, dict) or not saved or set(saved) - {"regions", "color", "maskHash"}
                or "maskHash" in saved and not re.fullmatch(r"[0-9a-f]{64}", str(saved["maskHash"]))
                or settings.get("maskHash") or "regions" in settings
                or settings.get("color") != "#ffffff"):
            raise ValueError("图片发光的自定义区域备份无效")
        validate_light_colors(layer, saved)


def validate_light_colors(layer, settings):
    if "color" in settings and not re.fullmatch(r"#[0-9a-fA-F]{6}", str(settings["color"])):
        raise ValueError("发光色应为六位十六进制")
    if "regions" in settings:
        regions = settings["regions"]
        if (not layer.get("imageHash") or settings.get("maskHash") or
                not isinstance(regions, list) or not 1 <= len(regions) <= 8):
            raise ValueError("每个图片图层可添加 1 到 8 个发光区域")
        for region in regions:
            if (not isinstance(region, dict) or
                    not re.fullmatch(r"[0-9a-f]{64}", str(region.get("maskHash", ""))) or
                    not re.fullmatch(r"#[0-9a-fA-F]{6}", str(region.get("color", ""))) or
                    not isinstance(region.get("useImageColor", False), bool) or
                    not isinstance(region.get("name", ""), str) or len(region.get("name", "")) > 80):
                raise ValueError("图片发光区域无效")


def validate_face_mask(layer):
    coverage, sources = layer.get("coverage"), layer.get("coverageSources")
    if (layer.get("kind") not in ("decal", "text") or not layer.get("imageHash")
            or not isinstance(coverage, dict) or not coverage or not isinstance(sources, dict)
            or coverage.keys() != sources.keys()):
        raise ValueError("贴花选面数据不完整，请重新选面")
    for identity, faces in coverage.items():
        source = sources[identity]
        if (not isinstance(identity, str) or not identity or not isinstance(source, dict)
                or not isinstance(source.get("unitId"), str) or not source["unitId"]
                or type(source.get("count")) is not int or source["count"] <= 0 or source["count"] % 3
                or not isinstance(faces, list) or not faces
                or any(type(i) is not int or not 0 <= i < source["count"] // 3 for i in faces)
                or len(set(faces)) != len(faces)):
            raise ValueError("贴花选面索引无效，请重新选面")


def validate_project(project, *, available_weapons=None, image_hashes=None):
    if not isinstance(project, dict) or project.get("format") != FORMAT:
        raise ValueError("请选择武器涂装工具的工程文件")
    if project.get("schemaVersion") not in (SCHEMA_VERSION, ANIMATION_SCHEMA, BASE_IMAGE_SCHEMA, FACE_SCHEMA):
        raise ValueError("此工程需要对应版本的武器涂装工具")
    if not isinstance(project.get("revision"), int) or project["revision"] < 0:
        raise ValueError("工程 revision 无效")
    for field, expected in (("weapons", dict), ("layers", list), ("assetLocks", dict), ("viewState", dict)):
        if not isinstance(project.get(field), expected):
            raise ValueError("工程字段无效 " + field)
    # Older or interrupted saves can still have intact paint layers. Discard
    # only unusable UI state, so the workbench can display the latest artwork.
    view = project["viewState"]
    for key in ("selected", "hiddenParts", "restoredParts"):
        values = view.get(key)
        if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
            view[key] = []
    if not isinstance(view.get("selectedQuads"), dict):
        view["selectedQuads"] = {}
    camera = view.get("camera")
    if camera is not None and (not isinstance(camera, dict) or any(
            not isinstance(camera.get(key), list) or len(camera[key]) != 3 or
            not all(type(n) in (float, int) and math.isfinite(n) for n in camera[key])
            for key in ("position", "target")) or camera["position"] == camera["target"]):
        view["camera"] = None
    installed_assets = available_weapons is None
    if installed_assets:
        previous_hash = locked_pack_hash(project)
        if can_upgrade_stock_catalog(project):
            locks = project["assetLocks"]
            del locks["builtin.1.5.4"]
            project["activePackKey"] = "builtin.1.5.5"
            locks["builtin.1.5.5"] = PACK_HASH
        available_weapons = project_weapons(project)
    if project.get("activeWeaponId") not in available_weapons:
        raise ValueError("当前模型不在工程锁定的目录中")
    colors = project.setdefault("colors", [])
    if not isinstance(colors, list):
        raise ValueError("部件配色数据无效")
    if not all(isinstance(layer, dict) for layer in project["layers"]):
        raise ValueError("工程图层数据无效")
    # Older solid fills become persistent color edits with their original order.
    color_kinds = ("fill", "brush", "baseImage")
    colors.extend(layer for layer in project["layers"] if layer.get("kind") in color_kinds)
    project["layers"] = [layer for layer in project["layers"] if layer.get("kind") not in color_kinds]
    links = project.setdefault("links", [])
    if not isinstance(links, list) or any(not isinstance(pair, list) or len(pair) != 2 or any(identity not in available_weapons for identity in pair) for pair in links):
        raise ValueError("装备关联无效")
    if len(paint_layers(project)) > 2000:
        raise ValueError("工程图层超过 2000 层")
    ids = set()
    image_paths, dimensions = {}, {}
    for layer in paint_layers(project):
        if not isinstance(layer, dict) or layer.get("layerId") in ids:
            raise ValueError("图层身份重复或无效")
        ids.add(layer.get("layerId"))
        pending = layer.get("migrationPending")
        if (isinstance(pending, dict) and not pending.get("coverage")
                and layer.get("coverageMode") not in ("quads", "faces")
                and layer.get("kind") in ("decal", "text", "emission")
                and layer.get("imageHash")
                and layer.get("projection", {}).get("type") in ("plane", "surface", "cylinder")
                and not layer.get("brush", {}).get("stamps")):
            # Spatial projection layers are recomputed from the new parts and
            # have no face selection to review; an old surface-change note is stale.
            layer.pop("migrationPending", None)
        if layer.get("coverageMode") == "faces":
            validate_face_mask(layer)
        if layer.get("kind") not in ("fill", "decal", "text", "emission", "brush", "stroke", "baseImage"):
            raise ValueError("未知图层类型")
        for key in ("opacity", "roughness", "metalness"):
            value = layer.get(key, 1 if key == "opacity" else .5)
            if not isinstance(value, (int, float)) or not 0 <= value <= 1:
                raise ValueError("图层参数应在 0 到 1 之间 " + key)
        if layer["kind"] == "baseImage":
            target = layer.get("target", {})
            components = target.get("componentInstanceIds")
            if (not isinstance(layer.get("imageHash"), str) or not layer["imageHash"]
                    or layer.get("coverageMode") != "whole" or target.get("scope") != "components"
                    or not isinstance(components, list) or not components or not all(isinstance(i, str) and i for i in components)
                    or any(k in layer for k in ("projection", "anchor", "brush", "emission"))):
                raise ValueError("底图图片需要有效素材和完整部件")
            tiles = layer.get("tiles", [1, 1])
            if not isinstance(tiles, list) or len(tiles) != 2 or any(type(v) is not int or not 1 <= v <= 16 for v in tiles):
                raise ValueError("底图的横向和纵向平铺次数应为 1 到 16 之间的整数")
        elif layer.get("imageHash"):
            projection = layer.get("projection", {})
            surface = projection.get("type") == "surface"
            required = ("width", "height") if surface else ("width", "height", "depth")
            if any(type(projection.get(key)) not in (int, float) or not math.isfinite(projection[key])
                   or projection[key] <= 0 for key in required):
                raise ValueError("表面贴花的宽和高应大于零" if surface else "图片投射的宽、高和深度应大于零")
            if surface:
                surface_fit.validate(projection)
            elif projection.get("type", "plane") not in ("plane", "cylinder"):
                raise ValueError("未知的贴花投射方式")
            if projection.get("depthMode", "centered") not in ("centered", "inward"):
                raise ValueError("贴花覆盖深度模式无效")
            if projection.get("type") == "cylinder" and not (isinstance(projection.get("radius"), (int, float)) and math.isfinite(projection["radius"]) and projection["radius"] > 0):
                raise ValueError("曲面环绕半径应大于零")
            crop = layer.get("crop", [0, 0, 1, 1])
            if len(crop) != 4 or not all(0 <= value <= 1 for value in crop) or crop[0] >= crop[2] or crop[1] >= crop[3]:
                raise ValueError("图片裁剪范围无效")
        validate_emission(layer)
        if layer.get("kind") == "stroke" or layer.get("kind") == "emission" and "brush" in layer:
            brush = layer.get("brush", {})
            stamps = brush.get("stamps")
            if not isinstance(stamps, list) or len(stamps) > 4096:
                raise ValueError("画笔笔触数据无效")
            for stamp in stamps:
                extra = stamp.get("additionalPartIds", [])
                if not isinstance(extra, list) or not all(isinstance(k, str) for k in extra):
                    raise ValueError("画笔部件引用无效")
                if not isinstance(stamp.get("radius"), (int,float)) or not 0 < stamp["radius"] <= .2:
                    raise ValueError("画笔半径无效")
                for key in ("position", "normal"):
                    if len(stamp.get(key, [])) != 3 or any(not isinstance(value,(int,float)) or not math.isfinite(value) for value in stamp[key]):
                        raise ValueError("画笔坐标无效")
        if layer.get("weaponId") not in available_weapons:
            # Custom packs are registered before their projects are validated.
            raise ValueError("工程使用的武器资产尚未加载")
        for identity in set(layer_images(layer)):
            if not identity:
                continue
            if image_hashes is None:
                if identity not in image_paths:
                    image_paths[identity] = image_path(identity)
            elif identity not in image_hashes:
                raise ValueError("工程缺少素材 " + str(identity)[:12])
        if image_hashes is None and "animation" in layer:
            frame_sequence.check_dimensions(layer["animation"], lambda h: Image.open(image_paths[h]), dimensions)
    if installed_assets:
        if previous_hash == STOCK_154:
            merge_duplicate_variants(project, available_weapons)
        upgrade_magazine_liners(project)
        upgrade_fixed_bayonet(project, available_weapons)
        if locked_pack_hash(project) in (STOCK_154, STOCK_155):
            for identity in project["weapons"]:
                if identity in available_weapons:
                    weapon_state(project, available_weapons[identity])
    json_bytes(project)
    return project


def locked_pack_hash(project):
    locks = project.get("assetLocks", {})
    key = project.get("activePackKey")
    if key is None:
        if "builtin.1" in locks:
            key = "builtin.1"
        elif len(locks) == 1:
            key = next(iter(locks))
    return locks.get(key) if isinstance(key, str) else None


def can_upgrade_stock_catalog(project):
    """Only this pair has identical files and face indices for all 282 prior models."""
    return (PACK_HASH == STOCK_155 and locked_pack_hash(project) == STOCK_154 and
            project["assetLocks"].get("builtin.1.5.4") == STOCK_154 and
            project.get("activePackKey") in (None, "builtin.1.5.4"))


def merge_duplicate_variants(project, weapons):
    """Coalesce only redundant settings with the same host, Unit and component."""
    same_mesh = {}
    for host, row in weapons.items():
        for old, new in row.get("attachmentAliases", {}).items():
            if old.startswith(new + "_") and re.fullmatch(r"(magazine|muzzle)_[0-9a-f]{16}", new):
                role = new.split("_")[0]
                same_mesh[f"{host}/{old}/{role}"] = f"{host}/{new}/{role}"
    if same_mesh:
        remap_part_references(project, lambda value: same_mesh.get(value, value))


def pack_by_hash(expected):
    if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise ValueError("工程资产锁无效")
    if installed := STOCK_PACKS.get(expected):
        return installed[0]
    recovered = DATA / "assets/recovered" / expected
    if (recovered / "catalog.json").is_file():
        return recovered
    raise ValueError("工程锁定的资产版本缺失，请打开带内嵌资产的完整工程")


def pack_for(project=None):
    return BUILTIN if project is None else pack_by_hash(locked_pack_hash(project))


def project_weapons(project):
    root = pack_for(project)
    catalog = CATALOG if root == BUILTIN else read_catalog(root)
    return {row["weaponId"]: row for row in catalog["weapons"]}


def workbench_catalog(pack_hash):
    if pack_hash == PACK_HASH:
        return CATALOG
    root = pack_by_hash(pack_hash)
    catalog = read_catalog(root)
    # Portable archives keep a full shared-asset table, but only embed
    # models for assemblies saved in the project.
    present = {"0x" + path.stem for path in (root / "models").glob("*.json")
               if path.with_suffix(".bin").is_file()}
    casings = casing_index(root)["weapons"]

    def complete(row):
        required = {row["unitId"]}
        if row.get("holsterUnitId"):
            required.add(row["holsterUnitId"])
        for item in row["magazines"] + row["attachments"]:
            if item.get("unavailable") or item.get("empty"):
                continue
            required.add(item["unitId"])
            required.update(child["unitId"] for child in item.get("children", ()))
            if item.get("secondary"):
                required.add(item["secondary"]["unitId"])
        required.update(item["unitId"] for item in casings.get(row["weaponId"], ()))
        return required <= present

    catalog["weapons"] = [row for row in catalog["weapons"] if row["status"] == "ready" and complete(row)]
    return catalog


def model(unit_id, project=None):
    if not re.fullmatch(r"0x[0-9a-f]{16}", unit_id):
        raise ValueError("无效的 Unit ID")
    root = pack_for(project)
    if root == BUILTIN:
        return builtin_model(root, unit_id)
    return read_model(root, unit_id)


@lru_cache(maxsize=80)
def builtin_model(root, unit_id):
    return read_model(root, unit_id)


def read_model(root, unit_id):
    path = root / "models" / (unit_id[2:] + ".json")
    catalog = CATALOG if root == BUILTIN else json.loads((root / "catalog.json").read_text(encoding="utf-8"))
    hashes = catalog.get("modelHashes", {}).get(unit_id) or casing_index(root)["modelHashes"].get(unit_id, {})
    if not hashes and root != BUILTIN:
        hashes = accessory_index(root)["modelHashes"].get(unit_id, {})
    files = BUILTIN_FILES if root == BUILTIN else next((info["files"] for stock, info in STOCK_PACKS.values() if stock == root), {})
    expected = hashes.get("json") or files.get(path.relative_to(root).as_posix())
    if expected and file_hash(path) != expected:
        raise ValueError("模型映射哈希不匹配，请恢复对应资产版本")
    return json.loads(path.read_text(encoding="utf-8"))


def upgrade_magazine_liners(project):
    """Keep edits to the old PLAS-39 sample on its original inner-liner faces."""
    host = "0x30061f91af477f5e"
    unit = "0xdd8cbbac49f7c628"
    original = host + "/ammo/magazine"
    merged = host + "/magazine_" + unit[2:] + "/magazine"
    matching = [layer for layer in paint_layers(project)
                if original in layer.get("target", {}).get("componentInstanceIds", ())]
    if not matching:
        return
    try:
        mapping = model(unit, project).get("mergedAmmo")
    except OSError:
        return
    if not mapping:
        return
    for layer in matching:
        target = layer["target"]
        selected = target["componentInstanceIds"]
        target["componentInstanceIds"] = list(dict.fromkeys(merged if identity == original else identity for identity in selected))
        if "ammoHosts" in target:
            target["ammoHosts"] = [identity for identity in target["ammoHosts"] if identity != host]
        layer.pop("ammoSource", None)
        if layer.get("anchor", {}).get("instanceId") == original:
            layer["anchor"]["instanceId"] = merged
        for stamp in layer.get("brush", {}).get("stamps", ()):
            if stamp["partId"] == original and stamp["unitId"] == unit:
                stamp["partId"] = merged
        coverage = layer.setdefault("coverage", {})
        sources = layer.setdefault("coverageSources", {})
        sources.pop(original, None)
        old_indices = coverage.pop(original, None)
        if layer.get("coverageMode") == "quads":
            quads = [mapping["firstQuad"] + index for index in (old_indices or ())
                     if isinstance(index, int) and 0 <= index < mapping["originalQuadCount"]]
        elif selected == [original]:
            layer["coverageMode"] = "quads"
            quads = range(mapping["firstQuad"], mapping["lastQuad"])
        else:
            continue
        coverage[merged] = list(dict.fromkeys([*coverage.get(merged, ()), *quads]))
        sources[merged] = dict(unitId=unit)


def upgrade_fixed_bayonet(project, weapons):
    """Recover SG-97 edits made with the obsolete generic option on the same socket."""
    host = "0xdcd1c835407ef7ba"
    old_variant = "underbarrel_a9a19cffe985c468"
    fixed = next((item for item in weapons.get(host, {}).get("attachments", ())
                  if item.get("fixed") and item["role"] == "underbarrel"), None)
    if not fixed:
        return
    old = f"{host}/{old_variant}/underbarrel"
    new = f'{host}/{fixed["variantId"]}/underbarrel'
    state = project["weapons"].get(host, {})
    chosen = state.get("accessories", {}).get("underbarrel")
    if chosen != old_variant and not (chosen is None and state.get("installed", {}).get(old_variant)):
        return
    weapon_state(project, weapons[host])
    project.setdefault("compatibilityAdjustments", []).append(dict(
        weaponId=host, role="underbarrel", previous=old_variant, replacement=fixed["variantId"]))

    def replace(items, key):
        if old in items.get(key, ()):
            items[key] = list(dict.fromkeys(new if value == old else value for value in items[key]))

    for layer in paint_layers(project):
        target = layer.get("target", {})
        replace(target, "componentInstanceIds")
        replace(target, "excludedComponentInstanceIds")
        if layer.get("anchor", {}).get("instanceId") == old:
            layer["anchor"]["instanceId"] = new
        for stamp in layer.get("brush", {}).get("stamps", ()):
            if stamp["partId"] == old:
                stamp.update(partId=new, unitId=fixed["unitId"])
            replace(stamp, "additionalPartIds")
        if old in layer.get("coverage", {}) and layer.get("coverageMode") in ("quads", "faces"):
            # The two meshes have different face indices. Do not transfer them.
            layer["migrationPending"] = True
    view = project["viewState"]
    for key in ("selected", "hiddenParts", "restoredParts"):
        replace(view, key)
    view.get("selectedQuads", {}).pop(old, None)


def weapon_state(project, weapon):
    state = project["weapons"].setdefault(weapon["weaponId"], {})
    state.setdefault("magazine", weapon.get("defaultMagazine"))
    state.setdefault("installed", {item["variantId"]: item.get("default", True) for item in weapon["attachments"]})
    state.setdefault("includeRelated", False)
    if "accessories" not in state:
        state["accessories"] = {}
        for item in weapon["attachments"]:
            if state["installed"].get(item["variantId"]):
                state["accessories"].setdefault(item["role"], item["variantId"])
        for item in weapon["attachments"]:
            if item.get("default") and item["variantId"] not in state["installed"]:
                state["accessories"].setdefault(item["role"], item["variantId"])
        if state.get("magazine"):
            state["accessories"]["magazine"] = state["magazine"]
    items = [item for item in weapon["attachments"] + weapon["magazines"] if not item.get("unavailable")]
    roles = {item["role"] for item in items}
    for role in list(state["accessories"]):
        if role not in roles:
            del state["accessories"][role]
    for role in sorted(roles):
        allowed = {item["variantId"] for item in items if item["role"] == role}
        chosen = state["accessories"].get(role)
        if chosen not in allowed:
            canonical = weapon.get("attachmentAliases", {}).get(chosen)
            if canonical in allowed:
                chosen = state["accessories"][role] = canonical
        if weapon["category"] == "support" or any(item["role"] == role and item.get("fixed") for item in items):
            chosen = next((item["variantId"] for item in items if item["role"] == role and item.get("default")), None)
            state["accessories"][role] = chosen
        if chosen not in allowed and (chosen or "attachmentAliases" in weapon):
            default = next((item["variantId"] for item in items if item["role"] == role and item.get("default")), None)
            state["accessories"][role] = default
            if chosen:
                project.setdefault("compatibilityAdjustments", []).append(dict(weaponId=weapon["weaponId"], role=role,
                                                                               previous=chosen, replacement=default))
        if role == "magazine":
            state["magazine"] = state["accessories"].get(role)
    if "magazine" not in roles:
        state["magazine"] = None
    # Both the web editor and older project files use this mirror. A removed
    # option must not be resurrected by an old enabled flag.
    state["installed"] = {item["variantId"]: state["accessories"].get(item["role"]) == item["variantId"]
                          for item in weapon["attachments"] if not item.get("unavailable")}
    return state


def transformed_bounds(bounds, matrix):
    minimum, maximum = np.asarray(bounds)
    corners = np.array([[x, y, z, 1] for x in (minimum[0], maximum[0]) for y in (minimum[1], maximum[1]) for z in (minimum[2], maximum[2])])
    points = (corners @ matrix.T)[:, :3]
    return [points.min(0).tolist(), points.max(0).tolist()]


def linked_weapon_ids(project, weapon_id):
    catalog = project_weapons(project)
    links = project.setdefault("links", [])
    # Upgrade the older one-way toggle into the symmetric project relation.
    for identity, state in list(project["weapons"].items()):
        if state.get("includeRelated") and identity in catalog:
            related = catalog[identity].get("relatedWeaponIds", [])
            if related and not any(identity in pair for pair in links):
                links.append([identity, related[0]])
            state["includeRelated"] = False
    occupied = set()
    current = []
    for pair in reversed(links):
        if occupied.intersection(pair):
            continue
        current.append(pair)
        occupied.update(pair)
    links = list(reversed(current))
    project["links"] = links
    linked = [weapon_id]
    for pair in links:
        if weapon_id in pair:
            linked.extend(identity for identity in pair if identity != weapon_id)
    return list(dict.fromkeys(linked))


@lru_cache(maxsize=64)
def preview_optic_interior(path, stamp, offset, count, window, has_lens):
    # Use the workbench's actual triangle order. Native meshes at other
    # detail levels are classified separately with the same local window.
    vertices = np.fromfile(path, dtype="<f4", count=count * 8, offset=offset)
    triangles = vertices.reshape(-1, 3, 8)[:, :, :3]
    objectives = None
    if has_lens:
        window += surface_fit.closed_windows(window, triangles)
        objectives = tuple(np.flatnonzero(surface_fit.optic_objectives(window, triangles)).tolist())
    return window, tuple(np.flatnonzero(surface_fit.optic_interior(window, triangles)).tolist()), objectives


def assembly(project, weapon_id=None, include_inactive=False):
    weapon_id = weapon_id or project["activeWeaponId"]
    catalog = project_weapons(project)
    weapon = catalog.get(weapon_id)
    if not weapon or weapon["status"] != "ready":
        raise ValueError(weapon.get("reason", "没有可用的武器资产") if weapon else "未知武器")
    casings = casing_index(pack_for(project))["weapons"]
    group = linked_weapon_ids(project, weapon_id)
    definitions = []
    removed = []
    for identity in group:
        host = catalog[identity]
        state = weapon_state(project, host)
        body = model(host["unitId"], project)
        host_matrix = np.eye(4)
        if len(group) > 1 and host["category"] == "backpack":
            host_matrix[:3, 3] = [-.9, 0, .05]
        definitions.append((identity, "body", host["unitId"], host_matrix, True, None))
        if sheath := host.get("holsterUnitId"):
            definitions.append((identity, "holster", sheath, host_matrix, True, None))
        for item in host["magazines"] + host["attachments"]:
            if item.get("unavailable"):
                continue
            active = state["accessories"].get(item["role"]) == item["variantId"]
            if not include_inactive and not active:
                continue
            if item.get("empty"):
                if active and item.get("exportUnitId"):
                    removed.append(dict(hostEntityId=identity, role=item["role"], label=item["label"],
                                        exportUnitId=item["exportUnitId"], templateUnitId=item["unitId"]))
                continue
            target = model(item["unitId"], project)
            matrix = np.asarray(item.get("mountTransform") or body["sockets"][item["socket"]], dtype=float)
            if item["role"] == "optic" and "attach_offset" in target["sockets"]:
                matrix = matrix @ np.linalg.inv(np.asarray(target["sockets"]["attach_offset"]))
            definitions.append((identity, item["variantId"], item["unitId"], host_matrix @ matrix, active, item))
            for child in item.get("children", ()):
                child_matrix = matrix @ np.asarray(target["sockets"][child["socket"]], dtype=float)
                variant = item["variantId"] + "_" + child["role"]
                definitions.append((identity, variant, child["unitId"], host_matrix @ child_matrix, active, child))
            if secondary := item.get("secondary"):
                paired = dict(item, unitId=secondary["unitId"], exportUnitId=secondary["unitId"],
                              socket=secondary["socket"], label="第二" + item["label"], paired=True)
                if paired["unitId"] == item["unitId"]:
                    paired["paintSourceVariant"] = item["variantId"]
                paired_matrix = np.asarray(body["sockets"][secondary["socket"]], dtype=float)
                definitions.append((identity, item["variantId"] + "_secondary", paired["unitId"],
                                    host_matrix @ paired_matrix, active, paired))
        casing_units = dict.fromkeys(row["unitId"] for row in casings.get(identity, ()))
        definitions.extend((identity, "casing_" + unit_id[2:], unit_id, host_matrix, True, None) for unit_id in casing_units)
    parts = []
    for identity, variant, unit_id, matrix, active, attachment in definitions:
        target = model(unit_id, project)
        for component in target["parts"]:
            if component["role"] == "lens":
                continue
            instance_id = "/".join((identity, variant, component["componentId"]))
            if component["role"] == "ammo" and attachment and attachment.get("role") == "magazine":
                instance_id = identity + ("/ammo/magazine_secondary" if attachment.get("paired") else "/ammo/magazine")
            part = dict(component)
            if component["role"] == "optic":
                window = surface_fit.optic_window(component, target["parts"])
                if active:
                    path = pack_for(project) / "models" / (unit_id[2:] + ".bin")
                    window, part["opticInterior"], objectives = preview_optic_interior(
                        path, path.stat().st_mtime_ns, component["offset"], component["count"],
                        tuple(window), any(p["role"] == "lens" for p in target["parts"]))
                    if objectives is not None:
                        # Even when empty at preview detail, another LOD may
                        # have its objective merged into the housing.
                        part["opticObjectives"] = objectives
                part["opticWindow"] = window
            part.update(instanceId=instance_id, hostEntityId=identity, hostLabel=catalog[identity]["label"], unitId=unit_id,
                        exportUnitId=attachment.get("exportUnitId", unit_id) if attachment else unit_id,
                        variantId=variant, assembledTransform=matrix.tolist(), active=active,
                        bounds=transformed_bounds(component["bounds"], matrix), localBounds=copy.deepcopy(component["bounds"]), attachment=attachment)
            if variant.startswith("casing_"):
                part["ejectedCasing"] = True
            if attachment and attachment.get("paintSourceVariant"):
                part["paintSourceId"] = (identity + "/ammo/magazine" if component["role"] == "ammo" else
                                         "/".join((identity, attachment["paintSourceVariant"], component["componentId"])))
            if attachment and component["componentId"] == attachment["role"]:
                part["label"] = attachment["label"].replace("（原装）", "")
                if part["label"] == "无配件":
                    # The picker describes the option. This row is a visible stock surface.
                    part["label"] = "原装端盖" if attachment["role"] == "muzzle" else "原装下挂外壳"
            parts.append(part)
    # A holster is a separate costume mesh. Show it beside its host without changing the export transform.
    for part in parts:
        if part["variantId"] == "holster":
            right = max(p["bounds"][1][0] for p in parts if p["hostEntityId"] == part["hostEntityId"]
                        and p["variantId"] == "body")
            part["workspaceOffset"] = [right + .035 - part["bounds"][0][0], 0., 0.]
    # The workbench shows one detached ammunition sample. Native geometry and
    # assembled transforms remain intact for UV baking and synchronized export.
    for identity in group:
        magazine_ammo = [part for part in parts if part["active"] and part["hostEntityId"] == identity and part["role"] == "ammo"]
        exterior = [part for part in parts if part["active"] and part["hostEntityId"] == identity
                    and part["role"] not in ("ammo", "clip")]
        if magazine_ammo and exterior:
            lower = np.min([part["bounds"][0] for part in exterior], axis=0)
            upper = np.max([part["bounds"][1] for part in exterior], axis=0)
            sample = max(magazine_ammo, key=lambda part: (not part.get("ejectedCasing"),
                         (part.get("attachment") or {}).get("role") == "magazine", part["count"]))
            for part in magazine_ammo:
                part["ammoSyncSourceId"] = sample["instanceId"]
                part["previewOmitted"] = part is not sample
                part["displayAmmoSample"] = part is sample
                minimum, maximum = np.asarray(part["bounds"])
                center = (minimum + maximum) / 2
                part["workspaceOffset"] = [float((lower[0] + upper[0]) / 2 - center[0]), 0., float(lower[2] - .045 - maximum[2])]
                part["label"] = "弹药（同步）"
                part["detachedAmmoSample"] = True
            # Keep the loose clip selectable next to the single sample. Its native
            # transform and paint target stay independent of the particle effect.
            for part in parts:
                if part["hostEntityId"] == identity and part["role"] == "clip":
                    sample_box = np.asarray(sample["bounds"]) + sample["workspaceOffset"]
                    box = np.asarray(part["bounds"])
                    part["workspaceOffset"] = [float(sample_box[1, 0] + .018 - box[0, 0]), 0.,
                                               float(sample_box[1, 2] - box[1, 2])]
    active_parts = [part for part in parts if part["active"] and not part.get("previewOmitted")]
    layout = explosion_layout(active_parts)
    for part in parts:
        part["explosionDelta"] = layout.get(part["instanceId"], [0, 0, 0])
    return dict(weapon=weapon, parts=parts, assetRevision=project.get("activePackKey", "builtin.1"),
                state=weapon_state(project, weapon), linkedWeaponIds=group, links=project["links"],
                states={identity: weapon_state(project, catalog[identity]) for identity in group}, removedAttachments=removed)


def image_path(identity):
    if not re.fullmatch(r"[0-9a-f]{64}", str(identity)):
        raise ValueError("素材哈希无效")
    path = DATA / "images" / (identity + ".png")
    if not path.is_file():
        raise ValueError("工程缺少素材 " + identity[:12])
    return path


def _store_media(path, expected, read_source):
    """A cache hit needs intact content, even if the file name is correct."""
    with LOCK:
        if path.is_file():
            existing = path.read_bytes()
            if hashlib.sha256(existing).hexdigest() == expected:
                return path
            _preserve_local(path, existing)
        raw = read_source()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError("素材校验失败 " + path.name)
        atomic_write(path, raw)
    return path


def _image_metadata(path):
    try:
        info = json.loads(path.read_bytes())
        if (not isinstance(info, dict) or info.get("hash") != path.stem
                or not isinstance(info.get("name"), str) or not re.fullmatch(r"[0-9a-f]{64}", path.stem)
                or not all(type(info.get(k)) is int and info[k] > 0 for k in ("width", "height"))):
            return None
        if "animation" in info:
            frame_sequence.validate(info["animation"], path.stem)
            size = info.get("sourceSize")
            if size is not None and (not isinstance(size, list) or len(size) != 2
                                     or not all(type(n) is int and n > 0 for n in size)):
                return None
        return info
    except (FileNotFoundError, ValueError, OverflowError, RecursionError):
        return None


def import_video(stream, length):
    name, source_size, start, decoded = frame_sequence.read_video(stream, length)
    return _save_clip(name, source_size, decoded, start_ms=start)


def import_clip(data, raw, image, decoded):
    return _save_clip(data.get("name", "动图"), image.size, decoded, raw=raw)


def _save_clip(name, source_size, decoded, *, raw=None, start_ms=None):
    clip, blobs, fmt, (width,height) = decoded
    poster = clip["frames"][0]
    original_hash = hashlib.sha256(raw).hexdigest() if raw is not None else poster
    metadata = dict(hash=poster, name=str(name)[:120], width=width, height=height,
                    purpose="image", originalHash=original_hash, importedAt=time.time(), sourceFormat=fmt)
    if source_size != (width,height):
        metadata["sourceSize"] = list(source_size)
    if start_ms is not None:
        metadata["startMs"] = start_ms
    if len(clip["frames"]) > 1:
        metadata["animation"] = clip
    with LOCK:
        if raw is not None:
            original = DATA / "originals" / original_hash
            _store_media(original, original_hash, lambda: raw)
        for identity, blob in blobs.items():
            path = DATA / "images" / (identity + ".png")
            _store_media(path, identity, lambda: blob)
            if identity != poster:
                atomic_write(path.with_suffix(".json"), json_bytes(dict(hash=identity, name="动图帧",
                    width=width, height=height, purpose="frame", originalHash=original_hash if raw is not None else identity)))
        atomic_write(image_path(poster).with_suffix(".json"), json_bytes(metadata))
    return metadata


def import_image(data):
    raw = base64.b64decode(data["data"].split(",")[-1], validate=True)
    if len(raw) > 64 * 1024 * 1024:
        raise ValueError("单张图片请控制在 64 MB 内")
    try:
        image = Image.open(io.BytesIO(raw))
    except UnidentifiedImageError as exc:
        raise ValueError("无法识别图片，请检查文件是否完整或格式是否受支持") from exc
    if image.width * image.height > 48_000_000:
        raise ValueError("图片像素超过 4800 万")
    if data.get("purpose") != "mask":
        decoded = frame_sequence.decode(image, hashlib.sha256(raw).hexdigest())
        if decoded:
            return import_clip(data, raw, image, decoded)
    image.load()
    image = image.convert("RGBA")
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    normalized = buffer.getvalue()
    identity = hashlib.sha256(normalized).hexdigest()
    original_hash = hashlib.sha256(raw).hexdigest()
    original = DATA / "originals" / original_hash
    path = DATA / "images" / (identity + ".png")
    metadata = dict(hash=identity, name=str(data.get("name", "图片"))[:120], width=image.width, height=image.height,
                    purpose="mask" if data.get("purpose") == "mask" else "image",
                    originalHash=original_hash, importedAt=time.time())
    meta_path = path.with_suffix(".json")
    with LOCK:
        _store_media(original, original_hash, lambda: raw)
        _store_media(path, identity, lambda: normalized)
        previous = _image_metadata(meta_path)
        if previous and data.get("purpose") == "mask":
            metadata = previous
        atomic_write(meta_path, json_bytes(metadata))
    return metadata


def remove_library_image(identity):
    path = image_path(identity).with_suffix(".json")
    with LOCK:
        metadata = json.loads(path.read_text(encoding="utf-8"))
        metadata["hidden"] = True
        atomic_write(path, json_bytes(metadata))
    return library()


def library():
    # Recovery here is only a hint for identifying old masks. A single damaged
    # sidecar or recovery file must not block the rest of the workbench.
    masks, artwork = set(), set()
    for name in ("autosave.json", "previous.json"):
        try:
            project = json.loads((DATA / "recovery" / name).read_bytes())
            for layer in project.get("colors", []) + project.get("layers", []):
                if layer.get("imageHash"):
                    artwork.add(layer["imageHash"])
                masks.update(emission_masks(layer))
        except (OSError, ValueError, KeyError, AttributeError, TypeError, RecursionError):
            continue
    hidden_masks = masks - artwork
    rows = []
    folder = DATA / "images"
    available = {path.stem for path in folder.glob("*.png") if path.is_file()}
    for path in folder.glob("*.json"):
        try:
            if path.stem not in available or path.stem in hidden_masks:
                continue
            item = _image_metadata(path)
            if not item or item.get("hidden") or item.get("purpose") in ("mask", "frame"):
                continue
            if "animation" in item and not available.issuperset(item["animation"]["frames"]):
                continue
            rows.append((path.stat().st_mtime, item))
        except OSError:
            continue
    return [item for _, item in sorted(rows, key=lambda pair: pair[0], reverse=True)]


def text_image(data):
    text = str(data.get("text", "自由")).replace("\r\n", "\n").replace("\r", "\n")[:200]
    if not text.strip():
        raise ValueError("请输入要贴到模型上的文字")
    font_path = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts/msyh.ttc"
    font = ImageFont.truetype(str(font_path), 120) if font_path.is_file() else ImageFont.load_default(size=100)
    draw = ImageDraw.Draw(Image.new("L", (1, 1)))
    bounds = draw.multiline_textbbox((0, 0), text, font=font)
    size = (math.ceil(bounds[2] - bounds[0]) + 32, math.ceil(bounds[3] - bounds[1]) + 32)
    if size[0] * size[1] > 48_000_000:
        raise ValueError("文字画布过大，请减少空行或分成多张贴花")
    image = Image.new("RGBA", size)
    ImageDraw.Draw(image).multiline_text((16 - bounds[0], 16 - bounds[1]), text, font=font, fill=data.get("color", "#ffffff"))
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return import_image(dict(data=base64.b64encode(buffer.getvalue()).decode(), name=text))


def project_image_hashes(project):
    return {value for layer in paint_layers(project) for value in layer_images(layer) if value}


def selected_pack_files(project):
    root = pack_for(project)
    catalog_weapons = project_weapons(project)
    units = set()
    empty = root / "native/unit/0040c16bd48573e2.unit.main"
    if empty.exists():
        units.add("0x0040c16bd48573e2")
    hosts = set(project["weapons"]) | {project["activeWeaponId"]} | {layer["weaponId"] for layer in paint_layers(project)}
    for weapon_id in sorted(hosts):
        if weapon_id in catalog_weapons and catalog_weapons[weapon_id]["status"] == "ready":
            units.update(part["unitId"] for part in assembly(project, weapon_id, True)["parts"])
    files = [root / "catalog.json", root / "asset_manifest.json"]
    for name in ("casing_units.json", "accessory_catalog.json"):
        if name == "accessory_catalog.json" and root == BUILTIN:
            continue
        if (root / name).is_file():
            files.append(root / name)
    for identity in units:
        files.extend((root / "models").glob(identity[2:] + ".*"))
        files.extend((root / "native/unit").glob(identity[2:] + ".*"))
    for rows in casing_index(root)["weapons"].values():
        for effect in rows:
            if effect["unitId"] in units and "particleMaterialId" in effect:
                key = int(effect["particleId"], 16)
                files.append(root / "native/particles" / f"{key:016x}.particles.main")
    # The full installation includes source textures for validating stock previews.
    # Include separate housing metadata below for portable optical cutouts.
    catalog = CATALOG if root == BUILTIN else read_catalog(root)
    if resources := catalog.get("portableResources"):
        for name in resources:
            if not re.fullmatch(r"native/(material|texture)/[0-9a-f]{16}\.\1\.(main|gpu|stream)", name):
                raise ValueError("工程引用的原装资源路径无效")
            files.append(inside(root, name))
    else:
        for folder in ("native/material", "native/texture"):
            files.extend((root / folder).glob("*"))
    files.extend((root / "materials").glob("*"))
    preview = root / "preview/materials.json"
    if preview.is_file():
        descriptions = json.loads(preview.read_text(encoding="utf-8"))
        files.append(preview)
        for identity in units:
            descriptor = root / "models" / (identity[2:] + ".json")
            if not descriptor.is_file():
                continue
            for part in json.loads(descriptor.read_text(encoding="utf-8"))["parts"]:
                if part["role"]=="lens":
                    continue
                for group in part.get("materialGroups", []):
                    if part["role"] == "optic" and re.fullmatch(r"[0-9a-f]{16}", group["material"]):
                        housing = root / "native/material" / (group["material"] + ".material.main")
                        if housing.is_file():
                            files.append(housing)
                    key = group.get("previewMaterial", group["material"])
                    files.extend(root / "preview" / name for name in descriptions[key]["files"].values())
    return root, sorted(set(files))


def snapshot_schema(project):
    # Recovery and portable files must agree. Older clients otherwise flatten
    # animations to one frame or treat an unknown mask as a whole component.
    layers = paint_layers(project)
    if any(layer.get("coverageMode") == "faces" for layer in layers):
        return FACE_SCHEMA
    if any(layer["kind"] == "baseImage" for layer in project["colors"]):
        return BASE_IMAGE_SCHEMA
    return ANIMATION_SCHEMA if any("animation" in layer for layer in layers) else SCHEMA_VERSION


def portable_snapshot(project):
    validate_project(project)
    return copy.deepcopy(dict(project, schemaVersion=snapshot_schema(project)))


def project_image_info(project, identity, raw):
    """Package only verified pixels. Reconstruct a missing sidecar in memory."""
    if hashlib.sha256(raw).hexdigest() != identity:
        raise ValueError("工程素材内容已损坏，请重新导入或从完整工程恢复 " + identity[:12])
    info = _image_metadata(DATA / "images" / (identity + ".json"))
    if info and re.fullmatch(r"[0-9a-f]{64}", str(info.get("originalHash"))):
        return info
    with Image.open(io.BytesIO(raw)) as image:
        width, height = image.size
    info = dict(hash=identity, originalHash=identity, width=width, height=height, name="工程素材")
    layers = paint_layers(project)
    for layer in layers:
        if layer.get("imageHash") == identity:
            info.update(name=layer.get("name") or "工程素材", purpose="image")
            if layer.get("animation"):
                info.update(animation=layer["animation"], sourceFormat="动图")
            return info
    info["purpose"] = "mask" if any(identity in emission_masks(layer) for layer in layers) else "frame"
    return info


def project_bytes(project):
    portable = portable_snapshot(project)
    migration_info = portable.get("migration", {})
    migration_source = migration_info.pop("sourceArchiveHash", None)
    if migration_source:
        if not re.fullmatch(r"[0-9a-f]{64}", str(migration_source)):
            raise ValueError("迁移来源工程哈希无效")
        source = DATA / "migration_sources" / (migration_source + ".hd2project")
        if file_hash(source) != migration_source:
            raise ValueError("迁移来源工程哈希不匹配")
        migration_info["sourceArchiveReference"] = migration_source
    buffer = io.BytesIO()
    inventory = {}
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
        def write(name, raw):
            # 固定成员时间戳，工程快照才可逐字节复现。
            info = zipfile.ZipInfo(name, ZIP_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info._compresslevel = 3
            archive.writestr(info, raw)

        raw = json_bytes(portable)
        write("project.json", raw)
        inventory["project.json"] = hashlib.sha256(raw).hexdigest()
        for identity in sorted(project_image_hashes(project)):
            raw = image_path(identity).read_bytes()
            metadata = project_image_info(project, identity, raw)
            write("images/" + identity + ".png", raw)
            inventory["images/" + identity + ".png"] = identity
            name = "images/" + identity + ".json"
            raw = json_bytes(metadata)
            write(name, raw)
            inventory[name] = hashlib.sha256(raw).hexdigest()
            original = DATA / "originals" / metadata["originalHash"]
            if original.exists():
                name = "originals/" + metadata["originalHash"]
                if name not in inventory:
                    raw = original.read_bytes()
                    if hashlib.sha256(raw).hexdigest() != metadata["originalHash"]:
                        raise ValueError("原始素材内容已损坏，请从完整工程恢复 " + metadata["originalHash"][:12])
                    write(name, raw)
                    inventory[name] = metadata["originalHash"]
        root, files = selected_pack_files(project)
        for path in files:
            name = "assets/" + path.relative_to(root).as_posix()
            raw = path.read_bytes()
            write(name, raw)
            inventory[name] = hashlib.sha256(raw).hexdigest()
        write("inventory.json", json_bytes(inventory))
    return buffer.getvalue()


def reserve_version(folder, prefix="1."):
    folder.mkdir(parents=True, exist_ok=True)
    minor = 1
    while True:
        version = folder / (prefix + str(minor))
        try:
            version.mkdir()
            return version
        except FileExistsError:
            minor += 1


def save_project(project, purpose="projects"):
    with LOCK:
        # project_bytes validates the entire project before reserving a version.
        payload = project_bytes(project)
        folder = DATA / purpose / safe_name(project["name"])
        version = reserve_version(folder)
        path = version / "project.hd2project"
        try:
            atomic_write(path, payload)
        except Exception:
            version.rmdir()
            raise
        return dict(path=str(path), relativePath=path.relative_to(DATA).as_posix(), revision=project["revision"])


def inspect_project_archive(archive):
    """Validate the portable project using its own catalog and images."""
    members = archive.infolist()
    if sum(member.file_size for member in members) > 2 * 1024 ** 3:
        raise ValueError("工程解压后超过 2 GB")
    names = [member.filename for member in members]
    if len(names) != len(set(names)):
        raise ValueError("工程内存在重复文件")
    inventory = json.loads(archive.read("inventory.json"))
    if not isinstance(inventory, dict) or set(names) != set(inventory) | {"inventory.json"}:
        raise ValueError("工程文件清单与内容不一致")
    image_hashes = set()
    for name, expected in inventory.items():
        if inside(DATA / "tmp/import", name).relative_to((DATA / "tmp/import").resolve()).as_posix() != name:
            raise ValueError("工程成员路径无效 " + name)
        with archive.open(name) as member:
            if hashlib.file_digest(member, "sha256").hexdigest() != expected:
                raise ValueError("工程内文件校验失败 " + name)
        if name.startswith("images/") and name.endswith(".png"):
            if name != f"images/{expected}.png":
                raise ValueError("素材身份与内容不一致")
            image_hashes.add(expected)
        elif name.startswith("images/") and name.endswith(".json"):
            metadata = json.loads(archive.read(name))
            identity = metadata.get("hash")
            if (not re.fullmatch(r"[0-9a-f]{64}", str(identity)) or name != f"images/{identity}.json" or
                    not re.fullmatch(r"[0-9a-f]{64}", str(metadata.get("originalHash")))):
                raise ValueError("素材元数据身份无效")
        elif name.startswith("originals/") and name != f"originals/{expected}":
            raise ValueError("原图来源哈希无效")
    project = json.loads(archive.read("project.json"))
    pack_hash = locked_pack_hash(project)
    if not re.fullmatch(r"[0-9a-f]{64}", str(pack_hash)) or inventory.get("assets/catalog.json") != pack_hash:
        raise ValueError("工程资产目录哈希不匹配")
    catalog = json.loads(archive.read("assets/catalog.json"))
    available = {row["weaponId"]: row for row in catalog["weapons"]}
    validate_project(project, available_weapons=available, image_hashes=image_hashes)
    dimensions = {}
    for layer in paint_layers(project):
        if "animation" in layer:
            frame_sequence.check_dimensions(layer["animation"],
                lambda h: Image.open(io.BytesIO(archive.read(f"images/{h}.png"))), dimensions)
    return project, pack_hash, available, inventory


def open_project(raw, restore_to_workbench=True):
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        return restore_project_members(archive, restore_to_workbench)


def restore_project_members(archive, restore_to_workbench=True):
    """Verify and restore from a read-only member source."""
    project, pack_hash, available, inventory = inspect_project_archive(archive)
    if not restore_to_workbench:
        return project
    recovered = DATA / "assets/recovered" / pack_hash
    # An installed stock cache has the complete source set for its own lock.
    restore_assets = pack_hash not in STOCK_PACKS and not can_upgrade_stock_catalog(project)
    if restore_assets:
        for name, expected in inventory.items():
            if name.startswith("assets/"):
                target = inside(recovered, name[7:])
                if target.exists() and file_hash(target) != expected:
                    raise ValueError("已恢复资产内容冲突 " + name[7:])
    for name in inventory:
        if name.startswith("images/") and name.endswith(".png"):
            identity = Path(name).stem
            target = _store_media(inside(DATA, name), inventory[name], lambda: archive.read(name))
            if (target.with_suffix(".json").relative_to(DATA).as_posix() not in inventory
                    and not target.with_suffix(".json").exists()):
                with Image.open(target) as image:
                    atomic_write(target.with_suffix(".json"), json_bytes(dict(
                        hash=identity, name="工程素材", width=image.width, height=image.height, originalHash=identity)))
        elif name.startswith("images/") and name.endswith(".json"):
            atomic_write(inside(DATA, name), archive.read(name))
        elif name.startswith("originals/"):
            _store_media(inside(DATA, name), inventory[name], lambda: archive.read(name))
        elif name.startswith("assets/") and restore_assets:
            target = inside(recovered, name[7:])
            if not target.exists():
                atomic_write(target, archive.read(name))
        elif name == "migration_source.hd2project":
            atomic_write(DATA / "migration_sources" / (inventory[name] + ".hd2project"), archive.read(name))
    if restore_assets and not any(row["weaponId"] == project["activeWeaponId"]
                                  for row in workbench_catalog(pack_hash)["weapons"]):
        raise ValueError("工程缺少当前装配的内嵌模型，请打开带完整资产的工程")
    reference = project.get("migration", {}).get("sourceArchiveReference")
    if reference and re.fullmatch(r"[0-9a-f]{64}", str(reference)):
        local_source = DATA / "migration_sources" / (reference + ".hd2project")
        if local_source.is_file() and file_hash(local_source) == reference:
            project["migration"]["sourceArchiveHash"] = reference
    validate_project(project)
    autosave(project, force=True)
    return project


def _read_snapshot(raw):
    # Recovery files can predate the installed assets, or be incomplete after
    # an interrupted disk write. Keep the raw bytes separate from migrations.
    try:
        project = validate_project(json.loads(raw))
        if not isinstance(project.get("projectId"), str) or not project["projectId"]:
            return None
        return project
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError, OverflowError, RecursionError):
        return None


def _preserve_local(path, raw):
    copy_path = DATA / "recovery/preserved" / (path.stem[:12] + "-" + hashlib.sha256(raw).hexdigest() + path.suffix)
    if not copy_path.is_file() or copy_path.read_bytes() != raw:
        atomic_write(copy_path, raw)


def autosave(project, force=False):
    validate_project(project)
    payload = json_bytes(dict(project, schemaVersion=snapshot_schema(project)))
    with LOCK:
        path = DATA / "recovery/autosave.json"
        previous = DATA / "recovery/previous.json"
        if path.exists():
            raw = path.read_bytes()
            if raw == payload:
                return dict(saved=True, revision=project["revision"])
            current = _read_snapshot(raw)
            if current and not force and current["projectId"] == project["projectId"] and current["revision"] > project["revision"]:
                return dict(saved=False, revision=current["revision"], reason="newer_revision_already_saved")
            if previous.exists():
                fallback = previous.read_bytes()
                if _read_snapshot(fallback) is None:
                    _preserve_local(previous, fallback)
            if current is None:
                # Never rotate an unreadable file on top of a working fallback.
                _preserve_local(path, raw)
            else:
                atomic_write(previous, raw)
        atomic_write(path, payload)
    return dict(saved=True, revision=project["revision"])


def recovery_status():
    with LOCK:
        unavailable = False
        for name in ("autosave.json", "previous.json"):
            try:
                raw = (DATA / "recovery" / name).read_bytes()
            except FileNotFoundError:
                continue
            except OSError:
                unavailable = True
                continue
            project = _read_snapshot(raw)
            if project is not None:
                return dict(project=project, source=name)
            unavailable = True
        return dict(project=new_project() if PACK_HASH else None, source="unavailable" if unavailable else "new")


def restore():
    return recovery_status()["project"]


def shared_impact(unit_ids, project=None):
    units = set(unit_ids)
    users = []
    root = pack_for(project) if project is not None else BUILTIN
    catalog = CATALOG if root == BUILTIN else read_catalog(root)
    casings = casing_index(root)["weapons"]
    for weapon in catalog["weapons"]:
        if weapon["weaponId"] in catalog.get("weaponAliases", {}):
            continue
        refs = weapon.get("configuration", {}).get("effective_references", {})
        if (weapon["unitId"] in units or weapon.get("holsterUnitId") in units or
                any(child["unitId"] in units for item in weapon["attachments"] for child in item.get("children", ())) or
                any(value.get("hash") in units for value in refs.values()) or
                any(item.get("exportUnitId") in units or (item.get("secondary") or {}).get("unitId") in units
                    for item in weapon["attachments"] + weapon["magazines"]) or
                any(row["unitId"] in units for row in casings.get(weapon["weaponId"], ()))):
            users.append(dict(weaponId=weapon["weaponId"], label=weapon["label"]))
    return users


def upgrade_projection_depth(layer, parts):
    """Anchor a legacy plane at the outer surface while retaining its inward reach."""
    projection = layer.get("projection", {})
    if layer.get("kind") == "baseImage" or not layer.get("imageHash") or projection.get("type", "plane") != "plane" or projection.get("depthMode") == "inward":
        return
    from weapon_baker import layer_applies
    targets = [part for part in parts if part["active"] and layer_applies({**layer, "enabled": True}, part)]
    if not targets:
        return
    origin = np.asarray(projection["origin"], dtype=float)
    normal = np.asarray(projection["normal"], dtype=float)
    normal /= max(float(np.linalg.norm(normal)), 1e-12)
    anchor = layer.get("anchor", {})
    anchored = next((part for part in parts if part["instanceId"] == anchor.get("instanceId")), None)
    delta = np.eye(4)
    if anchored and anchor.get("assembledTransform"):
        delta = np.asarray(anchored["assembledTransform"]) @ np.linalg.inv(np.asarray(anchor["assembledTransform"]))
    world_origin = (delta @ np.array([*origin, 1]))[:3]
    world_normal = delta[:3, :3] @ normal
    normal_scale = max(float(np.linalg.norm(world_normal)), 1e-12)
    world_normal /= normal_scale
    front = max(float(np.dot(np.where(world_normal >= 0, part["bounds"][1], part["bounds"][0]) - world_origin, world_normal)) for part in targets)
    shift = (front + .00002) / normal_scale
    projection["origin"] = (origin + normal * shift).tolist()
    projection["normal"] = normal.tolist()
    projection["depth"] = max(.0001, projection["depth"] + shift)
    projection["depthMode"] = "inward"


def surface_keys(arrays, component):
    """Identify selected faces by native mesh, group, triangle and corner."""
    key = component["componentId"]
    refs = arrays[key + "_refs"][arrays[key + "_representative"]]
    for a, b, x, y in component["quads"]:
        yield (tuple(refs[a]), tuple(refs[b]) if b >= 0 else None, x, y)


def indexed_preview(root, unit, parts):
    """Compare bind positions, normals and UVs in native triangle order, independent of part order."""
    path = root / "models" / unit[2:]
    vertices = np.fromfile(path.with_suffix(".bin"), dtype="<f4").reshape(-1, 3, 8)
    keys, geometry = [], []
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as arrays:
        for part in parts:
            name = part["componentId"]
            keys.append(arrays[name + "_refs"][arrays[name + "_representative"]])
            start = part["offset"] // 96
            geometry.append(vertices[start:start + part["count"] // 3])
    refs = np.concatenate(keys)
    order = np.lexsort(refs.T[::-1])
    return refs[order].tobytes(), np.concatenate(geometry)[order].tobytes()


def part_triangle_positions(root, part):
    """Triangle corner positions of a model part in assembled space."""
    path = root / "models" / (part["unitId"][2:] + ".bin")
    if not path.is_file():
        return None
    vertices = np.fromfile(path, dtype="<f4").reshape(-1, 3, 8)
    start = part["offset"] // 96
    count = part["count"] // 3
    if start < 0 or start + count > len(vertices):
        return None
    matrix = np.asarray(part["assembledTransform"], dtype=np.float64)
    return (vertices[start:start + count, :, :3].astype(np.float64) @ matrix[:3, :3].T +
            matrix[:3, 3])


def remap_face_selection(old_positions, new_positions, faces):
    """Move selected face indices onto the new mesh by their assembled-space
    triangle positions. Faces whose mesh was removed have no match and drop,
    while remaining surfaces keep the decal at its original gun-space slot.
    """
    lookup = {}
    if new_positions is not None:
        rounded = np.rint(new_positions * 1e5).astype(np.int64)
        for index, triangle in enumerate(rounded):
            key = tuple(sorted(map(tuple, triangle.tolist())))
            lookup.setdefault(key, index)
    moved, dropped = [], 0
    if old_positions is None:
        return moved, len(faces)
    rounded_old = np.rint(old_positions * 1e5).astype(np.int64)
    for face in faces:
        if not 0 <= face < len(old_positions):
            dropped += 1
            continue
        key = tuple(sorted(map(tuple, rounded_old[face].tolist())))
        match = lookup.get(key)
        if match is None:
            dropped += 1
        else:
            moved.append(match)
    return sorted(set(moved)), dropped


def regrouped_surfaces(old_root, new_root, old_parts, new_parts):
    """Match exact native surfaces, including splits across two new regions."""
    result = {}
    # SG-8 and SG-8F can occur together. Their identical native face numbers
    # are independent selections in the two host namespaces.
    groups = {(p["hostEntityId"], p["unitId"]) for p in new_parts.values() if p["variantId"] == "body"}
    for host, unit in sorted(groups):
        current = builtin_model(new_root, unit)
        if not current.get("splitFrom"):
            continue
        original = [dict(p, instanceId=k) for k, p in old_parts.items() if k.startswith(host + "/body/") and p["unitId"] == unit]
        targets = [p for p in new_parts.values() if p["hostEntityId"] == host and p["unitId"] == unit and p["variantId"] == "body"]
        if not original:
            continue
        before = read_model(old_root, unit).get("sourceHashes", {})
        if before != current["sourceHashes"]:
            # Some older projects have a different header for exactly the same art.
            if (not before.get("gpu") or before["gpu"] != current["sourceHashes"].get("gpu") or
                    indexed_preview(old_root, unit, original) != indexed_preview(new_root, unit, targets)):
                continue
        path = "models/" + unit[2:] + ".npz"
        with np.load(new_root / path, allow_pickle=False) as arrays:
            dest = {key: (p["instanceId"], i) for p in targets for i, key in enumerate(surface_keys(arrays, p))}
        if len(dest) != sum(len(p["quads"]) for p in targets):
            continue
        mapped = {}
        with np.load(old_root / path, allow_pickle=False) as arrays:
            for p in original:
                indices = {}
                for i, key in enumerate(surface_keys(arrays, p)):
                    match = dest.pop(key, None)
                    if not match or p["assembledTransform"] != new_parts[match[0]]["assembledTransform"]:
                        break
                    indices.setdefault(match[0], {})[i] = match[1]
                else:
                    mapped[p["instanceId"]] = {target["instanceId"]: indices[target["instanceId"]]
                                               for target in targets if target["instanceId"] in indices}
        if not dest and len(mapped) == len(original):
            result.update(mapped)
    return result


def merge_painted_regions(layer, merged, old_parts, new_parts):
    """Preserve paint on the original surface without coloring its new neighbors."""
    if layer.get("coverageMode") == "faces":
        # Quad remaps cannot resolve individual triangles in a split pair.
        # The migration pass below explicitly flags changed surfaces for review.
        return set()
    target = layer.get("target", {})
    listed = target.get("componentInstanceIds", [])
    excluded = set(target.get("excludedComponentInstanceIds", []))
    coverage = layer.get("coverage", {})
    masked = layer.get("coverageMode") == "quads"
    assembly = target.get("scope", "components" if listed else "assembly") == "assembly"
    hosts = target.get("assemblyWeaponIds", [layer["weaponId"]])
    selected = ([k for k, p in old_parts.items() if p["hostEntityId"] in hosts and p["active"]]
                if assembly else listed)
    if not merged.keys() & (set(selected) | excluded):
        return set()
    masks = {}
    for source in selected:
        if source in excluded:
            continue
        if source not in merged:
            if source not in new_parts:
                return set()
            masks[source] = set(coverage.get(source, []) if masked else range(len(new_parts[source]["quads"])))
            continue
        for dest, indices in merged[source].items():
            faces = [indices[i] for i in coverage.get(source, []) if i in indices] if masked else indices.values()
            if faces:
                masks.setdefault(dest, set()).update(faces)
    if assembly:
        # Inactive alternatives retain their previous behavior when the picker changes.
        affected = {dest for src in excluded for dest in merged.get(src, [src])}
        target["excludedComponentInstanceIds"] = sorted(affected - masks.keys())
    else:
        target["componentInstanceIds"] = list(masks)
        target.setdefault("scope", "components")
        if excluded:
            target["excludedComponentInstanceIds"] = sorted(excluded - merged.keys())
    if masked or any(len(faces) != len(new_parts[k]["quads"]) for k, faces in masks.items()):
        # A whole-assembly fill with an excluded detail may become a partial mask
        # on the new body. Other compatible options keep their whole surfaces,
        # including those not selected at the time of migration.
        if assembly and not masked:
            for key, part in old_parts.items():
                if (key not in merged and key not in excluded and key in new_parts and
                        not part["active"] and part["hostEntityId"] in hosts and part.get("role") != "ammo"):
                    masks[key] = range(len(new_parts[key]["quads"]))
        layer["coverageMode"] = "quads"
        layer["coverage"] = {k: sorted(faces) for k, faces in masks.items()}
        layer["coverageSources"] = {k: {"unitId": new_parts[k]["unitId"]} for k in masks}
    anchor = layer.get("anchor", {})
    source = anchor.get("instanceId")
    if source in merged:
        # All candidate regions share the same transform. Prefer the original triangle.
        triangle = anchor.pop("triangle", None)
        choices = merged[source]
        anchor["instanceId"] = next((k for k in choices if k in masks), next(iter(choices)))
        if triangle is not None:
            for dest, mapping in choices.items():
                match = next(((q, new) for q, new in mapping.items() if triangle in old_parts[source]["quads"][q][:2]), None)
                if match is not None:
                    old_quad, new_quad = match
                    slot = old_parts[source]["quads"][old_quad][:2].index(triangle)
                    anchor.update(instanceId=dest, triangle=new_parts[dest]["quads"][new_quad][slot])
                    break
    brush = layer.get("brush", {})
    if brush.get("stamps"):
        for stamp in brush["stamps"]:
            previous = [stamp["partId"], *stamp.get("additionalPartIds", ())]
            if not any(k in merged for k in previous):
                continue
            targets = list(dict.fromkeys(dest for k in previous for dest in merged.get(k, [k])))
            selected_targets = []
            for dest in targets:
                if dest not in masks:
                    continue
                bounds = new_parts[dest].get("localBounds")
                if bounds and "position" in stamp and "radius" in stamp:
                    pos = np.asarray(stamp["position"])
                    if np.linalg.norm(pos - np.clip(pos, *bounds)) > stamp["radius"] * 1.12:
                        continue
                selected_targets.append(dest)
            # A stroke crossing a split still counts as one stamp toward the 4096 limit.
            stamp["partId"] = (selected_targets or targets)[0]
            if len(selected_targets) > 1:
                stamp["additionalPartIds"] = selected_targets[1:]
            else:
                stamp.pop("additionalPartIds", None)
    return {dest for src in selected if src in merged for dest in merged[src]}


def migration(project, target_pack, component_remap):
    """Preserve unmapped layers in a new project revision with explicit reports."""
    if not isinstance(target_pack, str) or not isinstance(component_remap, dict):
        raise ValueError("请选择资产版本并填写有效的部件映射")
    target = BUILTIN if target_pack == "builtin" else inside(DATA / "assets", target_pack)
    catalog_path = target / "catalog.json"
    if not catalog_path.is_file():
        raise ValueError("请选择已导入的资产包")
    source_root = pack_for(project)
    target_hash = file_hash(catalog_path)
    if target_hash == locked_pack_hash(project):
        raise ValueError("工程已使用此资产版本")
    updated = copy.deepcopy(project)
    source = copy.deepcopy(project)
    source_archive = project_bytes(source)
    source_archive_hash = hashlib.sha256(source_archive).hexdigest()
    atomic_write(DATA / "migration_sources" / (source_archive_hash + ".hd2project"), source_archive)
    manifest = json.loads((target / "asset_manifest.json").read_text(encoding="utf-8"))
    key = manifest["packId"] + "." + manifest["version"]
    updated["activePackKey"] = key
    updated["assetLocks"] = {key: target_hash}
    recovered = DATA / "assets/recovered" / target_hash
    if target != BUILTIN and not recovered.exists():
        import shutil
        shutil.copytree(target, recovered)
    new_parts = {}
    aliases = CATALOG.get("weaponAliases", {}) if target == BUILTIN else {}
    if aliases:
        remap_retired_weapons(updated, aliases)
    retired_content = dict(weapons=[], layers=[], colors=[], links=[])
    if target == BUILTIN:
        allowed = {identity for identity, row in project_weapons(updated).items() if row["status"] == "ready"}
        retired_content["weapons"] = [identity for identity in updated["weapons"] if identity not in allowed]
        updated["weapons"] = {identity:value for identity,value in updated["weapons"].items() if identity in allowed}
        for collection in ("layers","colors"):
            retired_content[collection] = [layer["layerId"] for layer in updated.get(collection,[]) if layer["weaponId"] not in allowed]
            updated[collection] = [layer for layer in updated.get(collection,[]) if layer["weaponId"] in allowed]
        retired_content["links"] = [pair for pair in updated["links"] if not set(pair) <= allowed]
        updated["links"] = [pair for pair in updated["links"] if set(pair) <= allowed]
        if updated["activeWeaponId"] not in allowed:
            updated["activeWeaponId"] = new_project()["activeWeaponId"]
        view = updated["viewState"]
        view["selected"] = [identity for identity in view.get("selected",[]) if identity.split('/')[0] in allowed]
        view["hiddenParts"] = [identity for identity in view.get("hiddenParts",[]) if identity.split('/')[0] in allowed]
        view["restoredParts"] = [identity for identity in view.get("restoredParts",[]) if identity.split('/')[0] in allowed]
        view["selectedQuads"] = {}
        view["selectionMode"] = "component"
        view["mode"] = "select"
    target_weapons = project_weapons(updated)
    updated_ids = set(updated["weapons"]) | {updated["activeWeaponId"]} | {layer["weaponId"] for layer in paint_layers(updated)}
    for weapon_id in sorted(updated_ids):
        if target_weapons.get(weapon_id, {}).get("status") == "ready":
            for part in assembly(updated, weapon_id, True)["parts"]:
                if part["active"] or part["instanceId"] not in new_parts:
                    new_parts[part["instanceId"]] = part
    old_parts = {}
    source_ids = set(source["weapons"]) | {source["activeWeaponId"]} | {layer["weaponId"] for layer in paint_layers(source)}
    for weapon_id in sorted(source_ids):
            for part in assembly(source, weapon_id, True)["parts"]:
                if part["active"] or part["instanceId"] not in old_parts:
                    old_parts[part["instanceId"]] = part
    if aliases:
        old_parts = {aliases.get(key.split("/", 1)[0], key.split("/", 1)[0]) + "/" + key.split("/", 1)[1]: part
                     for key, part in old_parts.items()}
    legacy = {}
    omitted_optical = {}
    merged = {}
    if target == BUILTIN:
        merged = regrouped_surfaces(source_root, target, old_parts, new_parts)
        manual_hosts = {k.split("/", 1)[0] for k in component_remap.keys() & merged.keys()}
        merged = {k: v for k, v in merged.items() if k.split("/", 1)[0] not in manual_hosts}
        for field in ("selected", "hiddenParts", "restoredParts"):
            items = updated["viewState"].get(field, [])
            mapped_view = []
            for item in items:
                for dest in merged.get(item, [item]):
                    if dest not in new_parts:
                        continue
                    # Hiding or restoring one tiny former detail must not hide a whole new panel.
                    if field != "selected" and any(dest in matches and src not in items for src, matches in merged.items()):
                        continue
                    mapped_view.append(dest)
            updated["viewState"][field] = list(dict.fromkeys(mapped_view))
        for identity, part in old_parts.items():
            if identity in merged:
                continue
            candidates = {}
            for candidate in new_parts.values():
                if candidate["hostEntityId"] != part["hostEntityId"] or candidate["variantId"] != part["variantId"]:
                    continue
                descriptor = model(candidate["unitId"], updated)
                if candidate["unitId"] != part["unitId"] and descriptor.get("sourceUnitId") != part["unitId"]:
                    continue
                source = descriptor.get("legacyQuadSources", {}).get(part["componentId"])
                mapping = descriptor.get("legacyQuadMappings", {}).get(part["componentId"], {}) if source == part["quads"] else {}
                omitted_optical.setdefault(identity,set()).update(int(key) for key in mapping.get("lens",{}))
                role = candidate["componentId"]
                if mapping.get(role):
                    candidates[candidate["instanceId"]] = {int(key): value for key, value in mapping[role].items()}
                elif candidate["instanceId"] == identity and candidate["unitId"] != part["unitId"] and candidate["quads"] == part["quads"]:
                    candidates[identity] = {index: index for index in range(len(part["quads"]))}
            if candidates:
                legacy[identity] = candidates

    @lru_cache(maxsize=16)
    def preview_bytes(root, unit):
        return (root / "models" / (unit[2:] + ".bin")).read_bytes()

    def same_surface(identity):
        old, new = old_parts.get(identity), new_parts.get(identity)
        if not old or not new or any(old[key] != new[key] for key in ("unitId", "count", "quads", "assembledTransform")):
            return False
        size = old["count"] * 32
        old_offset, new_offset = old["offset"], new["offset"]
        return (preview_bytes(source_root, old["unitId"])[old_offset:old_offset + size] ==
                preview_bytes(target, new["unitId"])[new_offset:new_offset + size])

    report = []
    face_geometry_cache = {}
    for layer in paint_layers(updated):
        original = layer.get("target", {}).get("componentInstanceIds", [])
        merged_targets = merge_painted_regions(layer, merged, old_parts, new_parts) if merged else set()
        remapped_coverage = set(merged_targets)
        face_moved, face_dropped = 0, 0
        anchors_remapped = set()
        legacy_pending = []
        for identity, candidates in legacy.items():
            if identity in component_remap:
                continue
            if identity in original:
                component_remap_for_layer = list(candidates)
                layer.setdefault("target", {})["componentInstanceIds"] = [new for old in layer["target"]["componentInstanceIds"] for new in (component_remap_for_layer if old == identity else [old])]
            excluded = layer.get("target", {}).get("excludedComponentInstanceIds", [])
            if identity in excluded:
                layer["target"]["excludedComponentInstanceIds"] = list(dict.fromkeys(new for old in excluded for new in (candidates if old == identity else [old])))
            if layer.get("coverageMode") == "quads" and identity in layer.get("coverage", {}):
                selection = layer["coverage"].pop(identity)
                source = layer.get("coverageSources", {}).pop(identity, {"unitId": old_parts[identity]["unitId"]})
                matched = set()
                for candidate, mapping in candidates.items():
                    selected = [mapping[index] for index in selection if index in mapping]
                    matched.update(index for index in selection if index in mapping)
                    if selected:
                        layer["coverage"][candidate] = selected
                        layer.setdefault("coverageSources", {})[candidate] = {**source, "unitId": new_parts[candidate]["unitId"]}
                        remapped_coverage.add(candidate)
                if set(selection) - matched - omitted_optical.get(identity,set()):
                    layer["coverage"][identity] = selection
                    layer.setdefault("coverageSources", {})[identity] = source
                    legacy_pending.append(identity)
            anchor = layer.get("anchor", {})
            if anchor.get("instanceId") == identity:
                point = np.asarray(anchor.get("localPosition", [0, 0, 0]))
                candidate = min(candidates, key=lambda key: float(np.linalg.norm((np.asarray(new_parts[key]["bounds"]).mean(0)) -
                    (np.asarray(old_parts[identity]["assembledTransform"]) @ np.array([*point, 1]))[:3])))
                anchor["instanceId"] = candidate
                anchor.pop("triangle", None)
        original = layer.get("target", {}).get("componentInstanceIds", [])
        mapped = []
        pending = []
        for identity in original:
            match = component_remap.get(identity)
            if match is None:
                mapped.append(identity)
                if identity not in new_parts:
                    pending.append(identity)
            else:
                matches = match if isinstance(match, list) else [match]
                if not matches or any(not isinstance(value, str) or value not in new_parts for value in matches):
                    raise ValueError(f"部件迁移目标不存在 {identity}")
                mapped.extend(matches)
        layer.setdefault("target", {})["componentInstanceIds"] = mapped
        ammo_parts = [new_parts[identity] for identity in mapped if identity in new_parts and new_parts[identity]["role"]=="ammo"]
        if ammo_parts:
            layer["target"]["ammoHosts"] = sorted({part["hostEntityId"] for part in ammo_parts})
            sample = next((part for part in new_parts.values() if part.get("displayAmmoSample") and part["hostEntityId"]==ammo_parts[0]["hostEntityId"]),ammo_parts[0])
            component = next(row for row in model(sample["unitId"],updated)["parts"] if row["componentId"]==sample["componentId"])
            layer.setdefault("ammoSource",dict(unitId=sample["unitId"],componentId=sample["componentId"],instanceId=sample["instanceId"],
                                              bounds=component["bounds"],assembledTransform=sample["assembledTransform"]))
            layer["target"]["componentInstanceIds"] = list(dict.fromkeys(sample["instanceId"] if identity in new_parts and new_parts[identity]["role"]=="ammo" else identity for identity in mapped))
        if (target == BUILTIN and layer.get("kind") != "baseImage" and layer.get("imageHash")
                and layer.get("projection", {}).get("type", "plane") == "plane" and not layer["projection"].get("panel")):
            projection = layer["projection"]
            if not all(axis in projection for axis in ("u", "v", "normal")):
                side = projection.get("side", "front")
                projection.update(side=side, u=[1 if side == "front" else -1, 0, 0],
                                  v=[0, 0, 1], normal=[0, -1 if side == "front" else 1, 0], cutoff=.02)
            upgrade_projection_depth(layer, assembly(updated, layer["weaponId"])["parts"])
        if layer.get("coverageMode") == "faces" and layer.get("projection"):
            coverage = layer.setdefault("coverage", {})
            sources = layer.setdefault("coverageSources", {})
            for identity in list(coverage):
                if identity in remapped_coverage or same_surface(identity):
                    continue
                old_part, new_part = old_parts.get(identity), new_parts.get(identity)
                if not old_part or not new_part or old_part.get("unitId") != new_part.get("unitId"):
                    continue
                geometry = face_geometry_cache.get(identity)
                if geometry is None:
                    geometry = (part_triangle_positions(source_root, old_part),
                                part_triangle_positions(target, new_part))
                    face_geometry_cache[identity] = geometry
                old_positions, new_positions = geometry
                if new_positions is None:
                    continue
                moved, dropped = remap_face_selection(old_positions, new_positions, coverage[identity])
                face_moved += len(moved)
                face_dropped += dropped
                anchor = layer.get("anchor", {})
                if anchor.get("instanceId") == identity:
                    triangle = anchor.get("triangle")
                    if isinstance(triangle, int):
                        anchor_moved, _ = remap_face_selection(old_positions, new_positions, [triangle])
                        if anchor_moved:
                            anchor["triangle"] = anchor_moved[0]
                        else:
                            anchor.pop("triangle", None)
                    anchors_remapped.add(identity)
                if moved:
                    coverage[identity] = moved
                    sources[identity] = {**sources.get(identity, {"unitId": new_part["unitId"]}),
                                         "unitId": new_part["unitId"], "count": new_part["count"]}
                    remapped_coverage.add(identity)
                else:
                    coverage.pop(identity, None)
                    sources.pop(identity, None)
            if not coverage:
                # Every originally painted face was removed from the new mesh.
                # Keep the layer's settings for later editing but hide it.
                layer["coverageMode"] = "whole"
                layer.pop("coverage", None)
                layer.pop("coverageSources", None)
                layer["enabled"] = False
        coverage_pending = list(legacy_pending)
        if layer.get("coverageMode") in ("quads", "faces"):
            for identity in layer.get("coverage", {}):
                if identity not in remapped_coverage and not same_surface(identity):
                    coverage_pending.append(identity)
        spatial_whole = (layer.get("coverageMode") not in ("quads", "faces")
                         and layer.get("kind") in ("decal", "text", "emission")
                         and layer.get("imageHash")
                         and layer.get("projection", {}).get("type") in ("plane", "surface", "cylinder")
                         and not layer.get("brush", {}).get("stamps"))
        anchors = {k for stamp in layer.get("brush", {}).get("stamps", ())
                   for k in (stamp["partId"], *stamp.get("additionalPartIds", ()))}
        if anchor := layer.get("anchor", {}).get("instanceId"):
            anchors.add(anchor)
        for identity in sorted(anchors):
            if identity in anchors_remapped:
                continue
            if spatial_whole and identity in new_parts:
                continue
            if identity not in merged_targets and not same_surface(identity) and identity not in pending:
                pending.append(identity)
        if pending or coverage_pending:
            layer["migrationPending"] = dict(targets=pending, coverage=coverage_pending)
        else:
            layer.pop("migrationPending", None)
        report.append(dict(layerId=layer["layerId"], matched=len(original) - len(pending), pending=pending,
                           matchRatio=(len(original) - len(pending)) / max(len(original), 1),
                           coverageReview=coverage_pending, coverageMoved=face_moved,
                           coverageDropped=face_dropped))
    updated["revision"] += 1
    updated["projectId"] = uuid.uuid4().hex
    updated["migration"] = dict(sourceProjectId=project["projectId"], sourceArchiveHash=source_archive_hash, layers=report,
                                retiredContent=retired_content, projectionConvention="outer_surface_inward_depth")
    return dict(project=updated, report=report)


def remap_retired_weapons(project, aliases):
    """Retain user artwork while correcting retired catalog identities."""
    def identity(value):
        if not isinstance(value, str):
            return value
        host, separator, tail = value.partition("/")
        return aliases.get(host, host) + separator + tail

    project["activeWeaponId"] = identity(project["activeWeaponId"])
    for old, current in aliases.items():
        if old in project["weapons"]:
            state = project["weapons"].pop(old)
            project["weapons"].setdefault(current, state)
    project["links"] = [[identity(value) for value in pair] for pair in project.get("links", [])]
    remap_part_references(project, identity)


def remap_part_references(project, identity):
    view = project["viewState"]
    for key in ("selected", "hiddenParts", "restoredParts"):
        if key in view:
            view[key] = [identity(value) for value in view[key]]
    if "selectedQuads" in view:
        view["selectedQuads"] = {identity(key): value for key, value in view["selectedQuads"].items()}
    for layer in paint_layers(project):
        layer["weaponId"] = identity(layer["weaponId"])
        target = layer.get("target", {})
        for key in ("componentInstanceIds", "assemblyWeaponIds", "excludedComponentInstanceIds"):
            if key in target:
                target[key] = [identity(value) for value in target[key]]
        for key in ("coverage", "coverageSources"):
            if key in layer:
                layer[key] = {identity(name): value for name, value in layer[key].items()}
        if layer.get("anchor", {}).get("instanceId"):
            layer["anchor"]["instanceId"] = identity(layer["anchor"]["instanceId"])
        for stamp in layer.get("brush", {}).get("stamps", ()):
            if "partId" in stamp:
                stamp["partId"] = identity(stamp["partId"])
            if "additionalPartIds" in stamp:
                stamp["additionalPartIds"] = [identity(key) for key in stamp["additionalPartIds"]]
