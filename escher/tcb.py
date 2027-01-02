"""Ring 0 checks for the desk Escher loop.

Verifies the manifest, and rejects candidate Python that adds eval, exec,
subprocess, or network imports. This module is not edited by the loop.
"""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "manifest.json"

FORBIDDEN_IMPORTS = {
    "subprocess",
    "socket",
    "urllib",
    "http",
    "requests",
    "importlib",
    "ctypes",
}
FORBIDDEN_CALLS = {"eval", "exec", "__import__", "compile"}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def verify_manifest() -> dict:
    man = json.loads(MANIFEST.read_text())
    bad = []
    for entry in man["files"]:
        path = HERE / entry["path"]
        if not path.is_file():
            bad.append({"path": entry["path"], "error": "missing"})
            continue
        data = path.read_bytes()
        digest = sha256_bytes(data)
        if digest != entry["sha256"] or len(data) != entry["bytes"]:
            bad.append({
                "path": entry["path"],
                "error": "mismatch",
                "sha256": digest,
                "bytes": len(data),
            })
    return {"ok": not bad, "checked": len(man["files"]), "bad": bad}


def audit_source(source: str) -> dict:
    """Return an AST audit. syntax_valid is false when the source does not parse."""
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return {
            "syntax_valid": False,
            "candidate_valid": False,
            "forbidden": [f"syntax:{exc.msg}"],
        }
    forbidden = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in FORBIDDEN_IMPORTS:
                    forbidden.append(f"import:{alias.name}")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in FORBIDDEN_IMPORTS:
                forbidden.append(f"import:{node.module}")
        elif isinstance(node, ast.Call):
            func = node.func
            name = func.id if isinstance(func, ast.Name) else (
                func.attr if isinstance(func, ast.Attribute) else ""
            )
            if name in FORBIDDEN_CALLS:
                forbidden.append(f"call:{name}")
    return {
        "syntax_valid": True,
        "candidate_valid": not forbidden,
        "forbidden": forbidden,
    }


def new_forbidden(before: str, after: str) -> list[str]:
    old = set(audit_source(before)["forbidden"])
    new = set(audit_source(after)["forbidden"])
    return sorted(new - old)
