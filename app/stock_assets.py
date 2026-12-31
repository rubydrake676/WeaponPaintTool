"""Build the editor asset pack locally from the game's installed resources."""

from collections import Counter
from dataclasses import dataclass
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile
import threading
import zipfile

from compute_runtime import np
import native_writer
import casing_effects
import studio_core as core
from weapon_assets import bones, read_group, read_group_normals


SETUP_LOCK = threading.Lock()


@dataclass(frozen=True)
class Recipe:
    path: Path
    version: str
    build: str

    @property
    def previews(self):
        return self.path.with_name(self.path.name.replace("stock_recipe", "stock_previews", 1))


class PreparationError(ValueError):
    def __init__(self, message, details):
        super().__init__(message)
        self.details = details


def recipe():
    info = core.stock_info()
    return Recipe(core.APP / "assets/stock_recipe.zip", info["version"], str(info["gameBuild"]))


def vdf_values(path, key):
    try:
        content = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError):
        return []
    pattern = rf'(?im)^\s*"{key}"\s+"((?:[^"\\]|\\.)*)"'
    return [value.replace("\\\\", "\\") for value in re.findall(pattern, content)]


def steam_build(game):
    if game.parent.name.casefold() != "common":
        return None
    manifest = game.parent.parent / "appmanifest_553850.acf"
    names = vdf_values(manifest, "installdir")
    builds = vdf_values(manifest, "buildid")
    if len(names) == len(builds) == 1 and names[0].casefold() == game.name.casefold() and builds[0].isdecimal():
        return builds[0]
    return None


def steam_game():
    directory = core.stock_selection().get("gameDirectory")
    if isinstance(directory, str) and directory and (selected := Path(directory)).joinpath("data").is_dir():
        return selected
    installations = []
    try:
        import winreg
    except ImportError:
        pass
    else:
        keys = ((winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam", "SteamPath"),
                (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\Valve\Steam", "InstallPath"))
        for scope, name, value in keys:
            try:
                with winreg.OpenKey(scope, name) as key:
                    installations.append(Path(winreg.QueryValueEx(key, value)[0]))
            except OSError:
                continue
    if program_files := os.environ.get("ProgramFiles(x86)"):
        installations.append(Path(program_files) / "Steam")
    if hasattr(os, "listdrives"):
        installations.extend(Path(drive) / "Steam" for drive in os.listdrives())
    checked = set()
    for steam in dict.fromkeys(installations):
        libraries = [steam, *(Path(value) for value in vdf_values(steam / "steamapps/libraryfolders.vdf", "path"))]
        for library in libraries:
            if library in checked:
                continue
            checked.add(library)
            steamapps = library / "steamapps"
            names = vdf_values(steamapps / "appmanifest_553850.acf", "installdir")
            if len(names) == 1 and Path(names[0]).name == names[0]:
                game = steamapps / "common" / names[0]
                if (game / "data").is_dir():
                    return game
    return None


def status():
    entry = recipe()
    game = steam_game()
    installed = steam_build(game) if game else None
    with core.LOCK:
        active = core.STOCK_PACKS.get(core.PACK_HASH)
        cached = str(active[1]["gameBuild"]) if active else None
        pack_hash = core.PACK_HASH
    return dict(ready=bool(active), packHash=pack_hash, cachedBuild=cached, installedBuild=installed,
                supportedBuilds=[entry.build], targetBuild=entry.build,
                buildMismatch=bool(installed and installed != entry.build))


def write_previews(root, source, expected):
    """Write to a private staging area. The pack is published in a single rename."""
    preview = root / "preview"
    preview.mkdir()
    with zipfile.ZipFile(source) as archive:
        manifest = json.loads(archive.read("materials.json"))
        needed = {name for value in manifest.values() for name in value["files"].values()} | {"materials.json"}
        if (len(archive.infolist()) != len(needed) or set(archive.namelist()) != needed or
                (expected and set(expected) != needed)):
            raise ValueError("原装预览材质清单不完整")
        for name in sorted(needed):
            if Path(name).name != name or name in (".", ".."):
                raise ValueError("原装预览文件名无效")
            raw = archive.read(name)
            if expected and hashlib.sha256(raw).hexdigest() != expected[name]:
                raise ValueError("原装预览材质与当前配方不一致 " + name)
            (preview / name).write_bytes(raw)


def verify_files(stage, catalog):
    expected = dict(catalog.get("nativeResourceHashes", {}))
    expected.update({"preview/" + k: v for k, v in catalog.get("previewMaterialHashes", {}).items()})
    expected.update(catalog.get("indexHashes", {}))
    for uid, hashes in catalog.get("modelHashes", {}).items():
        for ext, digest in hashes.items():
            expected[f"models/{uid[2:]}.{ext}"] = digest
    actual = {p.relative_to(stage).as_posix(): core.file_hash(p) for p in stage.rglob("*")
              if p.is_file() and p != stage / "asset_manifest.json"}
    for name, sha in expected.items():
        if actual.get(name) != sha:
            raise ValueError("本机资产文件校验失败 " + name)
    if catalog.get("indexHashes") and set(actual) != set(expected) | {"catalog.json"}:
        raise ValueError("本机资产目录包含配方以外的文件")
    return actual


_STOCK_FILE = re.compile(
    r"(?:catalog|accessory_catalog|casing_units)\.json|models/[0-9a-f]{16}\.(?:bin|json|npz)"
    r"|native/(unit|material|texture|particles)/[0-9a-f]{16}\.\1\.(?:main|stream|gpu)"
    r"|preview/(?:materials\.json|[0-9a-f_]+_(?:base|normal|mra)\.png)"
)


def managed_cache(directory, manifest):
    """Only discard a generated cache. Preserve user files and linked directories."""
    if not manifest or directory.resolve() != directory or directory.is_symlink():
        return False
    files = manifest["files"]
    if files.get("catalog.json") != manifest["catalogHash"] or not all(map(_STOCK_FILE.fullmatch, files)):
        return False
    actual = set()
    for path in directory.rglob("*"):
        if path.is_symlink() or path.resolve() != path:
            return False
        if path.is_file():
            actual.add(path.relative_to(directory).as_posix())
    return actual <= set(files) | {"asset_manifest.json"}


def discard_older_caches(entry):
    """Run only after successful installation of the current built-in recipe."""
    root = core.STOCK_ROOT
    if root.resolve() != root or not core.PACK_HASH or core.BUILTIN != root / entry.version:
        return
    version = tuple(map(int, entry.version.split(".")))
    for directory in root.iterdir():
        if not re.fullmatch(r"[0-9]{1,8}(?:\.[0-9]{1,8}){1,3}", directory.name):
            continue
        if tuple(map(int, directory.name.split("."))) >= version:
            continue
        try:
            manifest = core.stock_manifest(directory)
            if manifest and manifest["catalogHash"] == core.STOCK_154 and core.PACK_HASH == core.STOCK_155:
                continue
            if (manifest and int(manifest["gameBuild"]) <= int(entry.build)
                    and managed_cache(directory, manifest)):
                shutil.rmtree(directory)
        except (OSError, ValueError):
            # Locked or foreign directories are never registered as stock.
            continue


def rebuild_model(stage, descriptor_path, recipe):
    description = json.loads(descriptor_path.read_bytes())
    unit_id = description["unitId"][2:]
    path = stage / "native/unit" / (unit_id + ".unit.main")
    raw = path.read_bytes()
    gpu_path = path.with_suffix(".gpu")
    gpu = gpu_path.read_bytes() if gpu_path.is_file() else b""
    for tag, content in (("main", raw), ("gpu", gpu)):
        expected = description["sourceHashes"].get(tag)
        if (expected or content) and hashlib.sha256(content).hexdigest() != expected:
            raise ValueError(f"原生模型分段与模型索引描述不一致 {unit_id}.{tag}")
    unit = native_writer.parse(raw, gpu)
    transforms = bones(raw, {})
    groups = {}
    arrays = {}
    preview = bytearray(max((part["offset"] + part["count"] * 32 for part in description["parts"]), default=0))
    with np.load(io.BytesIO(recipe.read("indices/" + unit_id + ".npz")), allow_pickle=False) as mapping:
        for part in description["parts"]:
            key = part["componentId"]
            refs = mapping[key + "_refs"]
            representative = mapping[key + "_representative"]
            positions = np.empty((len(refs), 3, 3), dtype=np.float32)
            normals = np.empty_like(positions)
            uv = np.empty((len(refs), 3, 2), dtype=np.float32)
            for mesh, group in np.unique(refs[:, :2], axis=0):
                identity = int(mesh), int(group)
                if identity not in groups:
                    data = unit["meshes"][mesh]
                    vertices, coordinates, _ = read_group(unit, data, group, transforms, skin_names=False)
                    groups[identity] = vertices, coordinates, read_group_normals(unit, data, group, transforms)
                vertices, coordinates, directions = groups[identity]
                using = (refs[:, 0] == mesh) & (refs[:, 1] == group)
                triangles = refs[using, 2]
                positions[using] = vertices[triangles]
                normals[using] = directions[triangles]
                uv[using] = coordinates[triangles]
            arrays.update({
                key + "_positions": positions,
                key + "_uvs": uv,
                key + "_refs": refs,
                key + "_representative": representative,
            })
            if part.get("lodLinks"):
                links = mapping[key + "_lod"]
                if (links.ndim != 2 or links.shape[1] != 4 or links.dtype != np.int32 or
                        np.any(links < 0) or np.any(links[:, 3] >= len(representative))):
                    raise ValueError("精度选面对照无效 " + unit_id)
                arrays[key + "_lod"] = links
            render_vertices = np.concatenate((positions[representative], normals[representative], uv[representative]), axis=2)
            data = render_vertices.astype("<f4", copy=False).tobytes()
            if len(data) != part["count"] * 32:
                raise ValueError("本机资源与支持版本的模型索引不一致")
            start = part["offset"]
            preview[start:start + len(data)] = data
    descriptor_path.with_suffix(".bin").write_bytes(preview)
    np.savez_compressed(descriptor_path.with_suffix(".npz"), **arrays)


def failure(message, game, build, entry, stderr="", returncode=None):
    resources = [dict(kind=kind, id=identity) for kind, identity in sorted(set(re.findall(
        r"(?m)^missing compatible (\S+) ([0-9a-f]{16})\s*$", stderr)))]
    counts = dict(Counter(row["kind"] for row in resources))
    if not message:
        if resources:
            message = f"有 {len(resources)} 项游戏资源未通过分段校验"
        elif build and build != entry.build:
            message = f"游戏构建 {build} 还没有对应的资源配方"
        else:
            message = "无法读取与配方匹配的游戏资源"
    return PreparationError(message, dict(gameDirectory=str(game), installedBuild=build, targetBuild=entry.build,
                                          counts=counts, resources=resources, extractorExitCode=returncode, log=stderr))


def build_pack(game, build, entry):
    root = core.STOCK_ROOT.resolve()
    root.mkdir(parents=True, exist_ok=True)
    destination = root / entry.version
    if destination.resolve() != destination:
        raise failure("游戏资产目录指向其他位置", game, build, entry)
    with tempfile.TemporaryDirectory(dir=root, prefix=".stock-") as temporary:
        stage = Path(temporary) / "pack"
        stage.mkdir()
        with zipfile.ZipFile(entry.path) as recipe:
            for item in recipe.infolist():
                if item.filename.startswith("indices/"):
                    continue
                target = core.inside(stage, item.filename)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(recipe.read(item))
            executable = core.APP / "engine/stock_extract.exe"
            try:
                result = subprocess.run([str(executable), str(game), str(stage / "native_sources.json"), str(stage / "native")],
                                        cwd=temporary, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=300,
                                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            except subprocess.TimeoutExpired as error:
                stderr = (error.stderr or b"").decode("utf-8", errors="replace")
                raise failure("读取本机游戏资源超时", game, build, entry, stderr) from error
            stderr = result.stderr.decode("utf-8", errors="replace")
            if result.returncode:
                raise failure(None, game, build, entry, stderr, result.returncode)
            catalog = json.loads((stage / "catalog.json").read_bytes())
            if "casing_units.json" in catalog.get("indexHashes", {}):
                effects = json.loads((stage / "casing_units.json").read_bytes())["weapons"]
                casing_effects.extract(game, stage, (row for rows in effects.values() for row in rows))
            current = core.stock_manifest(destination)
            if current:
                if current["catalogHash"] == core.file_hash(stage / "catalog.json") and str(current["gameBuild"]) == entry.build:
                    try:
                        verified = verify_files(destination, catalog)
                    except (OSError, KeyError, ValueError):
                        verified = None
                    if verified == current["files"]:
                        return current
            for descriptor in sorted((stage / "models").glob("*.json")):
                rebuild_model(stage, descriptor, recipe)
        info = json.loads((stage / "asset_info.json").read_bytes())
        (stage / "asset_info.json").unlink()
        (stage / "native_sources.json").unlink()
        write_previews(stage, entry.previews, catalog.get("previewMaterialHashes"))
        files = verify_files(stage, catalog)
        info.update(catalogHash=files["catalog.json"], files=files, units=len(list((stage / "models").glob("*.json"))),
                    validation="本机资源校验与原装材质预览")
        core.atomic_write(stage / "asset_manifest.json", core.json_bytes(info))
        # Roll back on rename failure. Only an identified cache can be discarded.
        backup = None
        if destination.exists():
            if core.stock_manifest(destination) != current:
                raise failure("资产目录刚由另一个准备任务写入，请重试", game, build, entry)
            backup = (Path(temporary) / "previous" if managed_cache(destination, current)
                      else root / (".incomplete-" + Path(temporary).name.removeprefix(".stock-")))
            destination.rename(backup)
        try:
            stage.rename(destination)
        except OSError:
            if backup and not destination.exists():
                backup.rename(destination)
            raise
        return info


def prepare(game_directory):
    if not isinstance(game_directory, str) or not game_directory.strip():
        raise ValueError("请选择 Helldivers 2 安装目录")
    game = Path(game_directory).resolve()
    if not (game / "data").is_dir():
        raise ValueError("请选择包含 data 文件夹的 Helldivers 2 安装目录")
    with SETUP_LOCK:
        entry = recipe()
        build = steam_build(game)
        try:
            if build and build != entry.build:
                raise failure(None, game, build, entry)
            info = build_pack(game, build, entry)
        except PreparationError as caught:
            error = caught
        except (OSError, ValueError, KeyError, IndexError, struct.error, zipfile.BadZipFile) as caught:
            error = failure(f"准备游戏资源失败：{caught}", game, build, entry)
        else:
            with core.LOCK:
                core.atomic_write(core.DATA / "assets/active_stock.json", core.json_bytes(dict(gameDirectory=str(game))))
                core.builtin_model.cache_clear()
                core.casing_index.cache_clear()
                core.load_builtin_pack()
                discard_older_caches(entry)
            return dict(ready=True, units=info["units"], gameBuild=entry.build, packHash=info["catalogHash"])
        report = core.DATA / "assets/stock_diagnostic.json"
        try:
            core.atomic_write(report, core.json_bytes(dict(error=str(error), **error.details)))
        except OSError:
            pass
        else:
            error.details["diagnosticPath"] = str(report)
        raise error
