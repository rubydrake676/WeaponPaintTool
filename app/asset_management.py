"""Import immutable asset versions and audit mappings before registration."""
from pathlib import Path
import base64
import hashlib
import io
import json
import re
import shutil
import uuid
import zipfile
from datetime import datetime, timezone

import studio_core as core
from compute_runtime import np
from weapon_assets import validate_quads


def _recovery_locks():
    """Catalog hashes referenced by the automatic recovery snapshots."""
    used = {}
    recovery = core.DATA / "recovery"
    for name, label in (("autosave.json", "自动保存"), ("previous.json", "上一份自动保存")):
        path = recovery / name
        if not path.is_file():
            continue
        try:
            project = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        locks = project.get("assetLocks") if isinstance(project, dict) else None
        if isinstance(locks, dict):
            for value in locks.values():
                if isinstance(value, str):
                    used.setdefault(value, []).append(label)
    return used


def _project_locks():
    """Catalog hashes referenced by saved project versions."""
    used = {}
    for path in sorted((core.DATA / "projects").glob("*/*/project.hd2project")):
        try:
            with zipfile.ZipFile(path) as archive:
                project = json.loads(archive.read("project.json"))
        except (OSError, ValueError, KeyError, zipfile.BadZipFile):
            continue
        locks = project.get("assetLocks") if isinstance(project, dict) else None
        if not isinstance(locks, dict):
            continue
        label = path.parent.parent.name + " / " + path.parent.name
        for value in locks.values():
            if isinstance(value, str):
                used.setdefault(value, []).append(label)
    return used


def _used_locks():
    used = _recovery_locks()
    for value, labels in _project_locks().items():
        used.setdefault(value, []).extend(labels)
    return used


def list_packs():
    recovery = _recovery_locks()
    saved = _project_locks()
    with core.LOCK:
        results = [dict(id="stock/" + path.name, active=identity == core.PACK_HASH, manifest=manifest,
                        importedAt=None, inUse=manifest.get("catalogHash") in recovery,
                        savedUsers=saved.get(manifest.get("catalogHash"), []))
                   for identity, (path, manifest) in sorted(core.STOCK_PACKS.items(), key=lambda item: item[1][0])]
    for path in (core.DATA / "assets/installed").glob("*/*/asset_manifest.json"):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        imported = manifest.get("importedAt")
        if not imported:
            imported = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(timespec="seconds")
        results.append(dict(id=path.parent.relative_to(core.DATA / "assets").as_posix(), manifest=manifest,
                            importedAt=imported, inUse=manifest.get("catalogHash") in recovery,
                            savedUsers=saved.get(manifest.get("catalogHash"), [])))
    return results


def delete_project(data):
    """Delete one saved project version, refusing the project open in the editor."""
    if not isinstance(data, dict):
        raise ValueError("工程删除请求无效")
    relative = data.get("path")
    if not isinstance(relative, str):
        raise ValueError("工程路径无效")
    root = core.DATA / "projects"
    target = core.inside(root, relative)
    if target.name != "project.hd2project" or target.parent.parent == root or not target.is_file():
        raise ValueError("工程不存在")
    current = data.get("currentProjectId")
    if isinstance(current, str) and current:
        try:
            with zipfile.ZipFile(target) as archive:
                project = json.loads(archive.read("project.json"))
            if project.get("projectId") == current:
                raise ValueError("当前打开的工程不能删除，请先新建或打开其他工程")
        except (OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
            if isinstance(error, ValueError):
                raise
    version = target.parent
    name = version.parent.name + " / " + version.name
    target.unlink()
    if version.is_dir() and not any(version.iterdir()):
        version.rmdir()
    stem = version.parent
    if stem.is_dir() and not any(stem.iterdir()):
        stem.rmdir()
    return dict(name=name, path=relative)


def delete_pack(data):
    """Delete one imported asset version unless a project or recovery still locks it."""
    if not isinstance(data, dict):
        raise ValueError("资产删除请求无效")
    identity = data.get("id")
    if not isinstance(identity, str) or not identity.startswith("installed/"):
        raise ValueError("只能删除已导入的资产版本")
    parts = identity.split("/")
    if len(parts) != 3 or any(not re.fullmatch(r"[A-Za-z0-9_.-]{1,70}", part) or part in (".", "..") for part in parts[1:]):
        raise ValueError("资产版本 ID 无效")
    pack_id, version = parts[1], parts[2]
    root = core.DATA / "assets/installed" / pack_id / version
    manifest_path = root / "asset_manifest.json"
    if not manifest_path.is_file():
        raise ValueError("资产版本不存在")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    catalog_hash = manifest.get("catalogHash")
    if not isinstance(catalog_hash, str) or catalog_hash == core.PACK_HASH:
        raise ValueError("默认资产版本不能删除")
    if not isinstance(data.get("force", False), bool):
        raise ValueError("资产删除请求无效")
    recovery = _recovery_locks().get(catalog_hash, [])
    if recovery:
        raise ValueError("自动保存快照仍在使用该资产，请先保存或关闭当前工程，再删除：" + "、".join(sorted(set(recovery))))
    current = data.get("currentLocks")
    if isinstance(current, list) and catalog_hash in current:
        raise ValueError("当前工程正在使用该资产，不能删除")
    saved = _project_locks().get(catalog_hash, [])
    if saved:
        raise ValueError("仍有已保存工程引用该资产，请先删除这些工程版本：" + "、".join(sorted(set(saved))))
    display = manifest.get("displayName") or pack_id
    shutil.rmtree(root)
    if root.parent.is_dir() and not any(root.parent.iterdir()):
        root.parent.rmdir()
    still_used = any(
        json.loads(other.read_text(encoding="utf-8")).get("catalogHash") == catalog_hash
        for other in (core.DATA / "assets/installed").glob("*/*/asset_manifest.json"))
    removed_recovered = False
    if not still_used:
        recovered = core.DATA / "assets/recovered" / catalog_hash
        if recovered.is_dir():
            shutil.rmtree(recovered)
            removed_recovered = True
    return dict(id=identity, packId=pack_id, version=version, displayName=display,
                removedRecovered=removed_recovered)


def load_installed():
    for path in (core.DATA / "assets/installed").glob("*/*/catalog.json"):
        catalog = json.loads(path.read_text(encoding="utf-8"))
        for weapon in catalog["weapons"]:
            core.WEAPONS.setdefault(weapon["weaponId"], weapon)


def import_pack(data):
    raw = base64.b64decode(data["data"].split(",")[-1], validate=True)
    source_hash = hashlib.sha256(raw).hexdigest()
    protected_source = core.DATA / "assets/source_packages" / (source_hash + ".hd2assets")
    if not protected_source.exists():
        core.atomic_write(protected_source, raw)
    stage = core.DATA / "tmp/asset-import" / uuid.uuid4().hex
    stage.mkdir(parents=True)
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            names = archive.namelist()
            if len(names) != len(set(names)) or sum(item.file_size for item in archive.infolist()) > 3 * 1024 ** 3:
                raise ValueError("资产包文件数或解压大小无效")
            manifest = json.loads(archive.read("asset_manifest.json"))
            if manifest.get("schemaVersion") != 1:
                raise ValueError("资产包格式版本需要适配")
            name = data.get("name") if isinstance(data, dict) else None
            if isinstance(name, str) and name.strip():
                manifest["displayName"] = name.strip()[:80]
            manifest["importedAt"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            pack_id, version = str(manifest["packId"]), str(manifest["version"])
            if not all(re.fullmatch(r"[A-Za-z0-9_.-]{1,70}", value) and value not in (".", "..") for value in (pack_id, version)):
                raise ValueError("资产包名称或版本无效")
            inventory = manifest.get("files")
            if not isinstance(inventory, dict) or set(names) != set(inventory) | {"asset_manifest.json"}:
                raise ValueError("资产包需要完整的逐文件 SHA-256 清单")
            for name, expected in inventory.items():
                target = core.inside(stage, name)
                raw_file = archive.read(name)
                if hashlib.sha256(raw_file).hexdigest() != expected:
                    raise ValueError("资产校验失败 " + name)
                core.atomic_write(target, raw_file)
            core.atomic_write(stage / "asset_manifest.json", core.json_bytes(manifest))
        catalog = json.loads((stage / "catalog.json").read_text(encoding="utf-8"))
        if core.file_hash(stage / "catalog.json") != manifest["catalogHash"]:
            raise ValueError("目录哈希不一致")
        count = 0
        for weapon in catalog["weapons"]:
            if weapon.get("status") != "ready":
                continue
            model_path = core.inside(stage / "models", weapon["unitId"][2:] + ".json")
            descriptor = json.loads(model_path.read_text(encoding="utf-8"))
            blob = model_path.with_suffix(".bin").read_bytes()
            for part in descriptor["parts"]:
                start, length = part["offset"], part["count"] * 32
                if start < 0 or start + length > len(blob) or part["count"] % 3:
                    raise ValueError("模型顶点缓冲或三角形声明无效")
                points = np.frombuffer(blob, dtype="<f4", count=part["count"] * 8, offset=start).reshape(-1, 8)[:, :3].reshape(-1, 3, 3)
                if not np.all(np.isfinite(points)):
                    raise ValueError("模型坐标包含无效值")
                validate_quads(points, part["quads"])
                count += 1
            native_path = stage / "native/unit" / (weapon["unitId"][2:] + ".unit.main")
            if not native_path.is_file() or core.file_hash(native_path) != descriptor["sourceHashes"]["main"]:
                raise ValueError("原生 Unit 来源缺失或哈希错误")
        destination = core.DATA / "assets/installed" / pack_id / version
        if destination.exists():
            raise ValueError("此资产版本已经存在，请递增版本号")
        destination.parent.mkdir(parents=True, exist_ok=True)
        stage.rename(destination)
        core.atomic_write(core.DATA / "assets/import_reports" / (source_hash + ".json"), core.json_bytes(dict(
            sourceCopy=str(protected_source), sourceSHA256=source_hash,
            destination=str(destination), checkedFiles=len(inventory), auditedComponents=count)))
        # Recoverable, content-addressed versions are used by the project lock.
        recovered = core.DATA / "assets/recovered" / manifest["catalogHash"]
        if not recovered.exists():
            shutil.copytree(destination, recovered)
        load_installed()
        return dict(id=destination.relative_to(core.DATA / "assets").as_posix(), packId=pack_id,
                    version=version, auditedComponents=count, weapons=len(catalog["weapons"]),
                    sourceSHA256=source_hash, displayName=manifest.get("displayName", pack_id),
                    importedAt=manifest["importedAt"])
    finally:
        if stage.exists():
            # stage is a UUID child created by this import in the data directory.
            if not stage.resolve().is_relative_to((core.DATA / "tmp/asset-import").resolve()):
                raise ValueError("资产导入临时路径无效")
            shutil.rmtree(stage)
