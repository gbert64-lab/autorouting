"""Copy a handed target and restore those bytes later."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

SKIP_DIR_NAMES = {
    ".git",
    "node_modules",
    "dist",
    "frontend-dist",
    "__pycache__",
    ".venv",
    "venv",
    ".next",
    "runs",
}


def iter_files(target: Path) -> list[Path]:
    target = target.resolve()
    if target.is_file():
        return [target]
    files = []
    for path in sorted(target.rglob("*")):
        if not path.is_file():
            continue
        if any(part in SKIP_DIR_NAMES for part in path.relative_to(target).parts):
            continue
        files.append(path)
    return files


def rel_key(target: Path, path: Path) -> str:
    target = target.resolve()
    path = path.resolve()
    if target.is_file():
        return target.name
    return path.relative_to(target).as_posix()


def write_snapshot(target: Path, snapshot_dir: Path) -> dict:
    target = target.resolve()
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    for path in iter_files(target):
        key = rel_key(target, path)
        dest = snapshot_dir / key
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
        entries.append({"path": key, "bytes": path.stat().st_size})
    manifest = {
        "target": str(target),
        "kind": "file" if target.is_file() else "folder",
        "files": entries,
    }
    (snapshot_dir / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def copy_tree_from_snapshot(snapshot_dir: Path, dest_root: Path, kind: str, target_name: str) -> None:
    if dest_root.exists():
        if dest_root.is_file():
            dest_root.unlink()
        else:
            shutil.rmtree(dest_root)
    manifest = json.loads((snapshot_dir / "MANIFEST.json").read_text())
    if kind == "file":
        dest_root.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(snapshot_dir / target_name, dest_root)
        return
    dest_root.mkdir(parents=True, exist_ok=True)
    for entry in manifest["files"]:
        src = snapshot_dir / entry["path"]
        dst = dest_root / entry["path"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def restore_snapshot(snapshot_dir: Path, target: Path) -> None:
    target = target.resolve()
    manifest = json.loads((snapshot_dir / "MANIFEST.json").read_text())
    if manifest["kind"] == "file":
        shutil.copy2(snapshot_dir / target.name, target)
        return
    for entry in manifest["files"]:
        src = snapshot_dir / entry["path"]
        dst = target / entry["path"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def tree_bytes(root: Path, kind: str) -> dict[str, bytes]:
    root = root.resolve()
    if kind == "file" or root.is_file():
        return {root.name: root.read_bytes()}
    out = {}
    for path in iter_files(root):
        out[path.relative_to(root).as_posix()] = path.read_bytes()
    return out
