"""Test harness, or a characterization harness when the target has no usable tests."""
from __future__ import annotations

import ast
import hashlib
import json
import re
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
RAN_RE = re.compile(r"Ran (\d+) tests?")


def _is_test_file(path: Path) -> bool:
    if path.suffix != ".py":
        return False
    return path.name.startswith("test_") or path.name.endswith("_test.py")


def discover_test_starts(target: Path, work: Path, kind: str) -> list[Path]:
    """Return directories unittest should discover from.

    A tests/ folder is its own start directory, so discovery still works when
    that folder is not a package.
    """
    if kind == "file":
        parent = work.parent if work.is_file() else work
        starts = []
        stem = target.stem
        for candidate in (parent / f"test_{stem}.py", parent / f"{stem}_test.py"):
            if candidate.is_file():
                starts.append(parent)
                break
        tests_dir = parent / "tests"
        if tests_dir.is_dir() and any(_is_test_file(p) for p in tests_dir.rglob("*.py")):
            starts.append(tests_dir)
        return starts
    starts = []
    seen = set()
    for path in sorted(work.rglob("*.py")):
        rel_parts = path.relative_to(work).parts
        if "__pycache__" in rel_parts or "runs" in rel_parts or not _is_test_file(path):
            continue
        start = path.parent
        if start not in seen:
            seen.add(start)
            starts.append(start)
    return starts


def _parse_ran(text: str) -> int:
    match = RAN_RE.search(text or "")
    return int(match.group(1)) if match else 0


def run_discovered(starts: list[Path], timeout_s: int) -> dict:
    commands = []
    details = []
    tests_ran = 0
    exit_code = 0
    ok = True
    for start in starts:
        cmd = [sys.executable, "-m", "unittest", "discover", "-s", str(start), "-p", "test*.py"]
        commands.append(" ".join(cmd))
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(start),
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return {
                "ok": False,
                "kind": "tests",
                "harness_kind": "tests",
                "detail": "timeout",
                "command": commands,
                "exit_code": None,
                "tests_ran": tests_ran,
            }
        ran = _parse_ran(proc.stderr) or _parse_ran(proc.stdout)
        tests_ran += ran
        exit_code = proc.returncode if proc.returncode != 0 else exit_code
        tail = (proc.stderr or proc.stdout).strip().splitlines()
        details.append(tail[-1] if tail else f"exit {proc.returncode}")
        if proc.returncode != 0:
            ok = False
    return {
        "ok": ok and tests_ran > 0,
        "kind": "tests",
        "harness_kind": "tests",
        "detail": "; ".join(details),
        "command": commands,
        "exit_code": exit_code,
        "tests_ran": tests_ran,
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
        err = (proc.stderr or "import failed").strip().splitlines()
        return {
            "ok": False,
            "kind": "auto_characterization",
            "detail": err[-1] if err else "import failed",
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


def characterize_target(work: Path, kind: str, timeout_s: int) -> dict:
    py_files = [work] if kind == "file" else sorted(
        p for p in work.rglob("*.py")
        if "__pycache__" not in p.relative_to(work).parts
        and "runs" not in p.relative_to(work).parts
    )
    if not py_files:
        return {
            "ok": True,
            "kind": "auto_characterization",
            "harness_kind": "auto_characterization",
            "detail": "no Python files",
            "hash": hashlib.sha256(b"").hexdigest(),
            "command": [],
            "exit_code": 0,
            "tests_ran": 0,
        }
    hashes = []
    for path in py_files:
        one = characterize_file(path, timeout_s)
        if not one["ok"]:
            one["harness_kind"] = "auto_characterization"
            one.setdefault("command", [])
            one.setdefault("exit_code", 1)
            one.setdefault("tests_ran", 0)
            return one
        hashes.append(one["hash"])
    digest = hashlib.sha256("".join(hashes).encode()).hexdigest()
    return {
        "ok": True,
        "kind": "auto_characterization",
        "harness_kind": "auto_characterization",
        "detail": f"{len(py_files)} Python files characterized",
        "hash": digest,
        "command": [],
        "exit_code": 0,
        "tests_ran": 0,
        "review": "Characterization is not a correctness proof.",
    }


def run_harness(target: Path, work: Path, kind: str, timeout_s: int) -> dict:
    if kind == "file" and work.suffix != ".py":
        try:
            work.read_text()
        except (UnicodeDecodeError, OSError) as exc:
            return {
                "ok": False,
                "kind": "text",
                "harness_kind": "text",
                "detail": str(exc),
                "command": [],
                "exit_code": 1,
                "tests_ran": 0,
            }
        return {
            "ok": True,
            "kind": "text",
            "harness_kind": "text",
            "detail": "text file readable",
            "command": [],
            "exit_code": 0,
            "tests_ran": 0,
        }
    starts = discover_test_starts(target, work, kind)
    if starts:
        result = run_discovered(starts, timeout_s)
        if result["tests_ran"] == 0:
            fallback = characterize_target(work, kind, timeout_s)
            fallback["fallback_from"] = "tests"
            fallback["fallback_reason"] = result["detail"] or "NO TESTS RAN"
            fallback["command"] = result["command"]
            fallback["exit_code"] = result["exit_code"]
            fallback["tests_ran"] = 0
            return fallback
        return result
    return characterize_target(work, kind, timeout_s)
