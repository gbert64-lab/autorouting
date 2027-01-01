"""Test harness, or a characterization harness when the target has no tests."""
from __future__ import annotations

import ast
import hashlib
import json
import subprocess
import sys
from pathlib import Path

SKIP_NAME_PARTS = (
    "order",
    "trade",
    "buy",
    "sell",
    "quote",
    "submit",
    "kalshi",
)
UNSAFE_CALLS = {
    "open",
    "eval",
    "exec",
    "input",
    "__import__",
}
UNSAFE_MODULES = {
    "os",
    "sys",
    "time",
    "random",
    "socket",
    "subprocess",
    "urllib",
    "requests",
    "pathlib",
    "http",
}


def discover_tests(target: Path, work: Path, kind: str) -> list[str]:
    roots = []
    if kind == "file":
        parent = work.parent if work.is_file() else work
        stem = target.stem
        for candidate in (
            parent / f"test_{stem}.py",
            parent / f"{stem}_test.py",
        ):
            if candidate.is_file():
                roots.append(candidate.name)
        tests_dir = parent / "tests"
        if tests_dir.is_dir():
            roots.append("tests")
    else:
        if any(work.rglob("test_*.py")) or any(work.rglob("*_test.py")):
            roots.append(".")
    return roots


def run_tests(work: Path, kind: str, selectors: list[str], timeout_s: int) -> dict:
    cwd = work.parent if kind == "file" else work
    cmd = [sys.executable, "-m", "unittest"]
    if selectors == ["."]:
        cmd.extend(["discover", "-s", ".", "-p", "test*.py"])
    elif selectors == ["tests"]:
        cmd.extend(["discover", "-s", "tests", "-p", "test*.py"])
    else:
        cmd.extend(selectors)
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "kind": "tests", "detail": "timeout"}
    ok = proc.returncode == 0
    tail = (proc.stderr or proc.stdout).strip().splitlines()
    return {
        "ok": ok,
        "kind": "tests",
        "detail": tail[-1] if tail else f"exit {proc.returncode}",
    }


def _function_unsafe(fn: ast.AST) -> bool:
    name = fn.name if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) else ""
    lowered = name.lower()
    if any(part in lowered for part in SKIP_NAME_PARTS):
        return True
    for node in ast.walk(fn):
        if isinstance(node, ast.Call):
            func = node.func
            call_name = func.id if isinstance(func, ast.Name) else (
                func.attr if isinstance(func, ast.Attribute) else ""
            )
            if call_name in UNSAFE_CALLS:
                return True
        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            if node.value.id in UNSAFE_MODULES:
                return True
        elif isinstance(node, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal)):
            return True
    return False


def safe_functions(source: str) -> list[dict]:
    tree = ast.parse(source)
    found = []
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef) or node.name.startswith("_"):
            continue
        if _function_unsafe(node):
            continue
        required = []
        args = list(node.args.posonlyargs) + list(node.args.args)
        defaults = len(node.args.defaults)
        required_count = len(args) - defaults
        if node.args.vararg or node.args.kwarg or node.args.kwonlyargs:
            continue
        if required_count > 2:
            continue
        found.append({"name": node.name, "required": required_count})
    return found


PROBE_VALUES = {
    0: [()],
    1: [(0,), (1,), ("x",)],
    2: [(0, 0), (1, 2)],
}


CHAR_SCRIPT = r"""
import importlib.util
import json
import sys

path, spec_json = sys.argv[1], sys.argv[2]
spec = json.loads(spec_json)
mod_spec = importlib.util.spec_from_file_location("escher_target", path)
mod = importlib.util.module_from_spec(mod_spec)
mod_spec.loader.exec_module(mod)
rows = []
for item in spec:
    fn = getattr(mod, item["name"], None)
    if fn is None:
        rows.append({"name": item["name"], "error": "missing"})
        continue
    for args in item["calls"]:
        try:
            first = fn(*args)
            second = fn(*args)
            rows.append({
                "name": item["name"],
                "args": list(args),
                "first": repr(first),
                "second": repr(second),
            })
        except Exception as exc:
            rows.append({
                "name": item["name"],
                "args": list(args),
                "error": type(exc).__name__,
            })
print(json.dumps(rows, sort_keys=True))
"""


def characterize_file(path: Path, timeout_s: int) -> dict:
    source = path.read_text()
    try:
        functions = safe_functions(source)
    except SyntaxError as exc:
        return {"ok": False, "kind": "auto_characterization", "detail": f"syntax:{exc.msg}", "hash": ""}
    spec = []
    for item in functions:
        spec.append({
            "name": item["name"],
            "calls": [list(call) for call in PROBE_VALUES.get(item["required"], [])],
        })
    try:
        proc = subprocess.run(
            [sys.executable, "-c", CHAR_SCRIPT, str(path), json.dumps(spec)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "kind": "auto_characterization", "detail": "timeout", "hash": ""}
    if proc.returncode != 0:
        return {
            "ok": False,
            "kind": "auto_characterization",
            "detail": (proc.stderr or "import failed").strip().splitlines()[-1],
            "hash": "",
        }
    payload = proc.stdout.strip()
    digest = hashlib.sha256(payload.encode()).hexdigest()
    return {
        "ok": True,
        "kind": "auto_characterization",
        "detail": f"{len(spec)} functions probed",
        "hash": digest,
        "rows": json.loads(payload) if payload else [],
    }


def run_harness(target: Path, work: Path, kind: str, timeout_s: int) -> dict:
    selectors = discover_tests(target, work, kind)
    if selectors:
        result = run_tests(work, kind, selectors, timeout_s)
        result["harness_kind"] = "tests"
        return result
    py_files = [work] if kind == "file" else sorted(
        p for p in work.rglob("*.py") if "__pycache__" not in p.parts
    )
    if not py_files:
        return {
            "ok": True,
            "kind": "auto_characterization",
            "harness_kind": "auto_characterization",
            "detail": "no Python files",
            "hash": hashlib.sha256(b"").hexdigest(),
        }
    hashes = []
    for path in py_files:
        one = characterize_file(path, timeout_s)
        if not one["ok"]:
            one["harness_kind"] = "auto_characterization"
            return one
        hashes.append(one["hash"])
    digest = hashlib.sha256("".join(hashes).encode()).hexdigest()
    return {
        "ok": True,
        "kind": "auto_characterization",
        "harness_kind": "auto_characterization",
        "detail": f"{len(py_files)} Python files characterized",
        "hash": digest,
        "review": "Characterization is not a correctness proof.",
    }
