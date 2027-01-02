#!/usr/bin/env python3
"""One-file copy of the desk Escher program loop.

Save this file, then:

    python3 ESCHER_EVERYTHING.py

That writes an `escher/` folder next to this file, with every live program file,
test, fixture, holdout, manifest, and README. Run history under `escher/runs/`
is not part of the program and is not included.

Then:

    python3 escher/escher.py verify
    python3 -m unittest discover -s escher/tests -v
    python3 escher/escher.py run --target PATH

A winner stays PENDING_DESK_AUDIT_AND_HUMAN_TAP until apply.
Live files change only after that tap.
"""
from __future__ import annotations

from pathlib import Path

START = "# ESCHER BUNDLE START"
FILE_PREFIX = "# ESCHER FILE "
END_PREFIX = "# ESCHER END "


def _payload_lines() -> list[str]:
    lines = Path(__file__).read_text().splitlines(keepends=True)
    started = False
    payload = []
    for line in lines:
        if not started:
            if line.rstrip("\n") == START:
                started = True
            continue
        if not line.startswith("#|"):
            raise SystemExit(f"bad bundle line: {line!r}")
        payload.append(line[2:])
    if not started:
        raise SystemExit("bundle start marker missing")
    return payload


def unpack(dest: Path) -> list[str]:
    body = "".join(_payload_lines())
    written = []
    cursor = 0
    while True:
        start = body.find(FILE_PREFIX, cursor)
        if start < 0:
            break
        name_end = body.find("\n", start)
        rel = body[start + len(FILE_PREFIX):name_end]
        content_start = name_end + 1
        end_marker = END_PREFIX + rel
        end = body.find(end_marker, content_start)
        if end < 0:
            raise SystemExit(f"missing end marker for {rel}")
        content = body[content_start:end]
        path = dest / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        written.append(rel)
        cursor = end + len(end_marker)
    if not written:
        raise SystemExit("bundle contained no files")
    return written


def main() -> int:
    dest = Path(__file__).resolve().parent / "escher"
    written = unpack(dest)
    print(f"Wrote {len(written)} files under {dest}")
    for rel in written:
        print(rel)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# ESCHER BUNDLE START
#|# ESCHER FILE README.md
#|# Escher program loop
#|
#|Desk build. Say `run Escher on this` by pointing the loop at a file or folder. With no path, the target is the current directory.
#|
#|```bash
#|python3 escher/escher.py run --target PATH
#|python3 escher/escher.py apply --run RUN_ID
#|python3 escher/escher.py revert --run RUN_ID
#|python3 escher/escher.py meta
#|python3 escher/escher.py verify
#|```
#|
#|The loop snapshots the target, tries Python fixes on copies, and records every path in `escher/runs/<id>/history.jsonl`. A candidate that does not improve the program score is reverted. A measured winner stays in `best/` as `PENDING_DESK_AUDIT_AND_HUMAN_TAP` until `apply`. `revert` restores the snapshot.
#|
#|Non-Python files are copied and left unchanged. Trading PnL is not a score.
#|# ESCHER END README.md
#|# ESCHER FILE escher.py
#|#!/usr/bin/env python3
#|"""Run Escher on a handed target. Search copies, keep a measured improvement, revert the rest.
#|
#|  python3 escher/escher.py run [--target PATH]
#|  python3 escher/escher.py apply --run ID
#|  python3 escher/escher.py revert --run ID
#|  python3 escher/escher.py meta
#|  python3 escher/escher.py verify
#|"""
#|from __future__ import annotations
#|
#|import argparse
#|import json
#|import shutil
#|import sys
#|import uuid
#|from datetime import datetime, timezone
#|from pathlib import Path
#|
#|HERE = Path(__file__).resolve().parent
#|sys.path.insert(0, str(HERE))
#|
#|from meta import run_meta  # noqa: E402
#|from search import refresh_copy_manifest, search  # noqa: E402
#|from snapshot import restore_snapshot, write_snapshot  # noqa: E402
#|from tcb import verify_manifest  # noqa: E402
#|
#|RUNS = HERE / "runs"
#|
#|
#|def _run_id(prefix: str) -> str:
#|    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
#|    return f"{prefix}-{stamp}-{uuid.uuid4().hex[:8]}"
#|
#|
#|def cmd_verify() -> int:
#|    report = verify_manifest()
#|    print(json.dumps(report, indent=2))
#|    return 0 if report["ok"] else 2
#|
#|
#|def _is_escher_lane(target: Path) -> bool:
#|    """A folder that holds the program loop, including a staged copy of it."""
#|    if not target.is_dir():
#|        return False
#|    return all((target / name).is_file() for name in ("escher.py", "operators.py", "search.py", "score.py", "meta.py"))
#|
#|
#|def cmd_run(target: Path | None) -> int:
#|    report = verify_manifest()
#|    if not report["ok"]:
#|        print(json.dumps({"fault": "ring0", "report": report}, indent=2))
#|        return 2
#|    target = (target or Path.cwd()).resolve()
#|    if not target.exists():
#|        print(json.dumps({"fault": "missing_target", "target": str(target)}))
#|        return 2
#|    kind = "file" if target.is_file() else "folder"
#|    run_id = _run_id("run")
#|    run_dir = RUNS / run_id
#|    run_dir.mkdir(parents=True, exist_ok=False)
#|    write_snapshot(target, run_dir / "snapshot")
#|    search_policy = None
#|    meta_result = None
#|    self_lane = target == HERE or _is_escher_lane(target)
#|    if self_lane:
#|        self_dir = run_dir / "self_meta"
#|        self_dir.mkdir()
#|        meta_result = run_meta(self_dir)
#|        shadow = self_dir / "shadow_policy.py"
#|        if meta_result.get("packet") and shadow.is_file():
#|            namespace: dict = {}
#|            exec(shadow.read_text(), namespace)
#|            search_policy = namespace.get("POLICY")
#|    result = search(run_dir, target, kind, policy=search_policy)
#|    result["run_id"] = run_id
#|    if kind == "file" and target.suffix != ".py":
#|        result["note"] = "Non-Python target searched for a measured text improvement."
#|    elif kind == "folder":
#|        result["note"] = "Every file in the item was inspected. Python files were eligible for measured improvement."
#|    if self_lane:
#|        result["self_lane"] = {
#|            "live_ring0": "frozen_until_tap",
#|            "copy_searched": True,
#|            "meta_installed": True,
#|            "shadow_policy_used": search_policy is not None,
#|            "meta": meta_result,
#|        }
#|        result["note"] = (
#|            "Self-run: the copy of the whole item was searched, including Ring 0 copies. "
#|            "Live files stay unchanged until a tap. Meta-RSI ran on a shadow policy before the search."
#|        )
#|    if result.get("still_open") and not result.get("search_finished"):
#|        result["note"] = (
#|            (result.get("note") + " " if result.get("note") else "")
#|            + "Search is not finished: open kinds or functions remain."
#|        )
#|    (run_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
#|    print(json.dumps(result, indent=2))
#|    if result.get("packet"):
#|        print(f"Winner written under {run_dir / 'best'}. Status PENDING_DESK_AUDIT_AND_HUMAN_TAP.")
#|        print(f"Apply with: python3 escher/escher.py apply --run {run_id}")
#|    else:
#|        print("No measurable program improvement. Target bytes were left unchanged.")
#|    return 0
#|
#|
#|def _load_run(run_id: str) -> Path:
#|    run_dir = RUNS / run_id
#|    if not run_dir.is_dir():
#|        raise SystemExit(f"unknown run {run_id}")
#|    return run_dir
#|
#|
#|def cmd_apply(run_id: str) -> int:
#|    run_dir = _load_run(run_id)
#|    packet_path = run_dir / "packet.json"
#|    if not packet_path.is_file():
#|        print("No winner packet. Nothing to apply.")
#|        return 2
#|    packet = json.loads(packet_path.read_text())
#|    if packet.get("applied"):
#|        print("Packet already applied.")
#|        return 2
#|    if packet.get("packet_kind") == "ESCHER_SELF_PACKET":
#|        shadow = run_dir / "shadow_policy.py"
#|        shutil.copy2(shadow, HERE / "policy.py")
#|    else:
#|        target = Path(packet["target"])
#|        best = run_dir / "best"
#|        if packet["kind"] == "file":
#|            shutil.copy2(best / target.name, target)
#|            if target.parent == HERE and (HERE / "manifest.json").is_file():
#|                refresh_copy_manifest(HERE)
#|        else:
#|            for path in best.rglob("*"):
#|                if path.is_file():
#|                    dest = target / path.relative_to(best)
#|                    dest.parent.mkdir(parents=True, exist_ok=True)
#|                    shutil.copy2(path, dest)
#|    packet["applied"] = True
#|    packet["audit_status"] = "APPLIED_AFTER_TAP"
#|    packet_path.write_text(json.dumps(packet, indent=2) + "\n")
#|    print(json.dumps({"applied": True, "run_id": run_id}, indent=2))
#|    return 0
#|
#|
#|def cmd_revert(run_id: str) -> int:
#|    run_dir = _load_run(run_id)
#|    result = json.loads((run_dir / "result.json").read_text())
#|    packet_path = run_dir / "packet.json"
#|    packet = json.loads(packet_path.read_text()) if packet_path.is_file() else {}
#|    if packet.get("packet_kind") == "ESCHER_SELF_PACKET":
#|        snapshot = run_dir / "snapshot" / "policy.py"
#|        if snapshot.is_file():
#|            shutil.copy2(snapshot, HERE / "policy.py")
#|        else:
#|            print("Self-packet run has no policy snapshot.")
#|            return 2
#|    else:
#|        target = Path(result["target"])
#|        restore_snapshot(run_dir / "snapshot", target)
#|    if packet:
#|        packet["applied"] = False
#|        packet["audit_status"] = "REVERTED"
#|        packet_path.write_text(json.dumps(packet, indent=2) + "\n")
#|    print(json.dumps({"reverted": True, "run_id": run_id}, indent=2))
#|    return 0
#|
#|
#|def cmd_meta() -> int:
#|    report = verify_manifest()
#|    if not report["ok"]:
#|        print(json.dumps({"fault": "ring0", "report": report}, indent=2))
#|        return 2
#|    run_id = _run_id("meta")
#|    run_dir = RUNS / run_id
#|    run_dir.mkdir(parents=True, exist_ok=False)
#|    snap = run_dir / "snapshot"
#|    snap.mkdir()
#|    shutil.copy2(HERE / "policy.py", snap / "policy.py")
#|    result = run_meta(run_dir)
#|    result["run_id"] = run_id
#|    print(json.dumps(result, indent=2))
#|    return 0
#|
#|
#|def main(argv: list[str] | None = None) -> int:
#|    parser = argparse.ArgumentParser(description="Run Escher on a handed program.")
#|    sub = parser.add_subparsers(dest="cmd", required=True)
#|    run_p = sub.add_parser("run")
#|    run_p.add_argument("--target", type=Path, default=None)
#|    apply_p = sub.add_parser("apply")
#|    apply_p.add_argument("--run", required=True)
#|    revert_p = sub.add_parser("revert")
#|    revert_p.add_argument("--run", required=True)
#|    sub.add_parser("meta")
#|    sub.add_parser("verify")
#|    args = parser.parse_args(argv)
#|    if args.cmd == "run":
#|        return cmd_run(args.target)
#|    if args.cmd == "apply":
#|        return cmd_apply(args.run)
#|    if args.cmd == "revert":
#|        return cmd_revert(args.run)
#|    if args.cmd == "meta":
#|        return cmd_meta()
#|    if args.cmd == "verify":
#|        return cmd_verify()
#|    return 2
#|
#|
#|if __name__ == "__main__":
#|    raise SystemExit(main())
#|# ESCHER END escher.py
#|# ESCHER FILE harness.py
#|"""Test harness, or a characterization harness when the target has no usable tests."""
#|from __future__ import annotations
#|
#|import ast
#|import hashlib
#|import json
#|import re
#|import subprocess
#|import sys
#|from pathlib import Path
#|
#|SKIP_NAME_PARTS = (
#|    "order",
#|    "trade",
#|    "buy",
#|    "sell",
#|    "quote",
#|    "submit",
#|    "kalshi",
#|)
#|UNSAFE_CALLS = {
#|    "open",
#|    "eval",
#|    "exec",
#|    "input",
#|    "__import__",
#|}
#|UNSAFE_MODULES = {
#|    "os",
#|    "sys",
#|    "time",
#|    "random",
#|    "socket",
#|    "subprocess",
#|    "urllib",
#|    "requests",
#|    "pathlib",
#|    "http",
#|}
#|RAN_RE = re.compile(r"Ran (\d+) tests?")
#|
#|
#|def _is_test_file(path: Path) -> bool:
#|    if path.suffix != ".py":
#|        return False
#|    return path.name.startswith("test_") or path.name.endswith("_test.py")
#|
#|
#|def discover_test_starts(target: Path, work: Path, kind: str) -> list[Path]:
#|    """Return directories unittest should discover from.
#|
#|    A tests/ folder is its own start directory, so discovery still works when
#|    that folder is not a package.
#|    """
#|    if kind == "file":
#|        parent = work.parent if work.is_file() else work
#|        starts = []
#|        stem = target.stem
#|        for candidate in (parent / f"test_{stem}.py", parent / f"{stem}_test.py"):
#|            if candidate.is_file():
#|                starts.append(parent)
#|                break
#|        tests_dir = parent / "tests"
#|        if tests_dir.is_dir() and any(_is_test_file(p) for p in tests_dir.rglob("*.py")):
#|            starts.append(tests_dir)
#|        return starts
#|    starts = []
#|    seen = set()
#|    for path in sorted(work.rglob("*.py")):
#|        rel_parts = path.relative_to(work).parts
#|        if "__pycache__" in rel_parts or "runs" in rel_parts or not _is_test_file(path):
#|            continue
#|        start = path.parent
#|        if start not in seen:
#|            seen.add(start)
#|            starts.append(start)
#|    return starts
#|
#|
#|def _parse_ran(text: str) -> int:
#|    match = RAN_RE.search(text or "")
#|    return int(match.group(1)) if match else 0
#|
#|
#|def run_discovered(starts: list[Path], timeout_s: int) -> dict:
#|    commands = []
#|    details = []
#|    tests_ran = 0
#|    exit_code = 0
#|    ok = True
#|    for start in starts:
#|        cmd = [sys.executable, "-m", "unittest", "discover", "-s", str(start), "-p", "test*.py"]
#|        commands.append(" ".join(cmd))
#|        try:
#|            proc = subprocess.run(
#|                cmd,
#|                cwd=str(start),
#|                capture_output=True,
#|                text=True,
#|                timeout=timeout_s,
#|            )
#|        except subprocess.TimeoutExpired:
#|            return {
#|                "ok": False,
#|                "kind": "tests",
#|                "harness_kind": "tests",
#|                "detail": "timeout",
#|                "command": commands,
#|                "exit_code": None,
#|                "tests_ran": tests_ran,
#|            }
#|        ran = _parse_ran(proc.stderr) or _parse_ran(proc.stdout)
#|        tests_ran += ran
#|        exit_code = proc.returncode if proc.returncode != 0 else exit_code
#|        tail = (proc.stderr or proc.stdout).strip().splitlines()
#|        details.append(tail[-1] if tail else f"exit {proc.returncode}")
#|        if proc.returncode != 0:
#|            ok = False
#|    return {
#|        "ok": ok and tests_ran > 0,
#|        "kind": "tests",
#|        "harness_kind": "tests",
#|        "detail": "; ".join(details),
#|        "command": commands,
#|        "exit_code": exit_code,
#|        "tests_ran": tests_ran,
#|    }
#|
#|
#|def _function_unsafe(fn: ast.AST) -> bool:
#|    name = fn.name if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) else ""
#|    lowered = name.lower()
#|    if any(part in lowered for part in SKIP_NAME_PARTS):
#|        return True
#|    for node in ast.walk(fn):
#|        if isinstance(node, ast.Call):
#|            func = node.func
#|            call_name = func.id if isinstance(func, ast.Name) else (
#|                func.attr if isinstance(func, ast.Attribute) else ""
#|            )
#|            if call_name in UNSAFE_CALLS:
#|                return True
#|        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
#|            if node.value.id in UNSAFE_MODULES:
#|                return True
#|        elif isinstance(node, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal)):
#|            return True
#|    return False
#|
#|
#|def safe_functions(source: str) -> list[dict]:
#|    tree = ast.parse(source)
#|    found = []
#|    for node in tree.body:
#|        if not isinstance(node, ast.FunctionDef) or node.name.startswith("_"):
#|            continue
#|        if _function_unsafe(node):
#|            continue
#|        args = list(node.args.posonlyargs) + list(node.args.args)
#|        defaults = len(node.args.defaults)
#|        required_count = len(args) - defaults
#|        if node.args.vararg or node.args.kwarg or node.args.kwonlyargs:
#|            continue
#|        if required_count > 2:
#|            continue
#|        found.append({"name": node.name, "required": required_count})
#|    return found
#|
#|
#|PROBE_VALUES = {
#|    0: [()],
#|    1: [(0,), (1,), ("x",)],
#|    2: [(0, 0), (1, 2)],
#|}
#|
#|
#|CHAR_SCRIPT = r"""
#|import importlib.util
#|import json
#|import sys
#|
#|path, spec_json = sys.argv[1], sys.argv[2]
#|spec = json.loads(spec_json)
#|mod_spec = importlib.util.spec_from_file_location("escher_target", path)
#|mod = importlib.util.module_from_spec(mod_spec)
#|mod_spec.loader.exec_module(mod)
#|rows = []
#|for item in spec:
#|    fn = getattr(mod, item["name"], None)
#|    if fn is None:
#|        rows.append({"name": item["name"], "error": "missing"})
#|        continue
#|    for args in item["calls"]:
#|        try:
#|            first = fn(*args)
#|            second = fn(*args)
#|            rows.append({
#|                "name": item["name"],
#|                "args": list(args),
#|                "first": repr(first),
#|                "second": repr(second),
#|            })
#|        except Exception as exc:
#|            rows.append({
#|                "name": item["name"],
#|                "args": list(args),
#|                "error": type(exc).__name__,
#|            })
#|print(json.dumps(rows, sort_keys=True))
#|"""
#|
#|
#|def characterize_file(path: Path, timeout_s: int) -> dict:
#|    source = path.read_text()
#|    try:
#|        functions = safe_functions(source)
#|    except SyntaxError as exc:
#|        return {"ok": False, "kind": "auto_characterization", "detail": f"syntax:{exc.msg}", "hash": ""}
#|    spec = []
#|    for item in functions:
#|        spec.append({
#|            "name": item["name"],
#|            "calls": [list(call) for call in PROBE_VALUES.get(item["required"], [])],
#|        })
#|    try:
#|        proc = subprocess.run(
#|            [sys.executable, "-c", CHAR_SCRIPT, str(path), json.dumps(spec)],
#|            capture_output=True,
#|            text=True,
#|            timeout=timeout_s,
#|        )
#|    except subprocess.TimeoutExpired:
#|        return {"ok": False, "kind": "auto_characterization", "detail": "timeout", "hash": ""}
#|    if proc.returncode != 0:
#|        err = (proc.stderr or "import failed").strip().splitlines()
#|        return {
#|            "ok": False,
#|            "kind": "auto_characterization",
#|            "detail": err[-1] if err else "import failed",
#|            "hash": "",
#|        }
#|    payload = proc.stdout.strip()
#|    digest = hashlib.sha256(payload.encode()).hexdigest()
#|    return {
#|        "ok": True,
#|        "kind": "auto_characterization",
#|        "detail": f"{len(spec)} functions probed",
#|        "hash": digest,
#|        "rows": json.loads(payload) if payload else [],
#|    }
#|
#|
#|def characterize_target(work: Path, kind: str, timeout_s: int) -> dict:
#|    py_files = [work] if kind == "file" else sorted(
#|        p for p in work.rglob("*.py")
#|        if "__pycache__" not in p.relative_to(work).parts
#|        and "runs" not in p.relative_to(work).parts
#|    )
#|    if not py_files:
#|        return {
#|            "ok": True,
#|            "kind": "auto_characterization",
#|            "harness_kind": "auto_characterization",
#|            "detail": "no Python files",
#|            "hash": hashlib.sha256(b"").hexdigest(),
#|            "command": [],
#|            "exit_code": 0,
#|            "tests_ran": 0,
#|        }
#|    hashes = []
#|    for path in py_files:
#|        one = characterize_file(path, timeout_s)
#|        if not one["ok"]:
#|            one["harness_kind"] = "auto_characterization"
#|            one.setdefault("command", [])
#|            one.setdefault("exit_code", 1)
#|            one.setdefault("tests_ran", 0)
#|            return one
#|        hashes.append(one["hash"])
#|    digest = hashlib.sha256("".join(hashes).encode()).hexdigest()
#|    return {
#|        "ok": True,
#|        "kind": "auto_characterization",
#|        "harness_kind": "auto_characterization",
#|        "detail": f"{len(py_files)} Python files characterized",
#|        "hash": digest,
#|        "command": [],
#|        "exit_code": 0,
#|        "tests_ran": 0,
#|        "review": "Characterization is not a correctness proof.",
#|    }
#|
#|
#|def run_harness(target: Path, work: Path, kind: str, timeout_s: int) -> dict:
#|    if kind == "file" and work.suffix != ".py":
#|        try:
#|            work.read_text()
#|        except (UnicodeDecodeError, OSError) as exc:
#|            return {
#|                "ok": False,
#|                "kind": "text",
#|                "harness_kind": "text",
#|                "detail": str(exc),
#|                "command": [],
#|                "exit_code": 1,
#|                "tests_ran": 0,
#|            }
#|        return {
#|            "ok": True,
#|            "kind": "text",
#|            "harness_kind": "text",
#|            "detail": "text file readable",
#|            "command": [],
#|            "exit_code": 0,
#|            "tests_ran": 0,
#|        }
#|    starts = discover_test_starts(target, work, kind)
#|    if starts:
#|        result = run_discovered(starts, timeout_s)
#|        if result["tests_ran"] == 0:
#|            fallback = characterize_target(work, kind, timeout_s)
#|            fallback["fallback_from"] = "tests"
#|            fallback["fallback_reason"] = result["detail"] or "NO TESTS RAN"
#|            fallback["command"] = result["command"]
#|            fallback["exit_code"] = result["exit_code"]
#|            fallback["tests_ran"] = 0
#|            return fallback
#|        return result
#|    return characterize_target(work, kind, timeout_s)
#|# ESCHER END harness.py
#|# ESCHER FILE history.py
#|"""Append-only path history, and lookup of paths already reverted."""
#|from __future__ import annotations
#|
#|import json
#|from pathlib import Path
#|
#|RUNS = Path(__file__).resolve().parent / "runs"
#|
#|
#|def append_history(history_path: Path, row: dict) -> None:
#|    history_path.parent.mkdir(parents=True, exist_ok=True)
#|    with history_path.open("a") as fh:
#|        fh.write(json.dumps(row, sort_keys=True) + "\n")
#|
#|
#|def reverted_keys(target_sha: str) -> set[str]:
#|    keys: set[str] = set()
#|    if not RUNS.is_dir():
#|        return keys
#|    for history in RUNS.glob("*/history.jsonl"):
#|        for line in history.read_text().splitlines():
#|            if not line.strip():
#|                continue
#|            row = json.loads(line)
#|            if row.get("target_sha") == target_sha and row.get("result") == "revert":
#|                keys.add(row.get("path_key", ""))
#|    keys.discard("")
#|    return keys
#|# ESCHER END history.py
#|# ESCHER FILE holdout/already_clear.py
#|def add(left, right):
#|    return left + right
#|# ESCHER END holdout/already_clear.py
#|# ESCHER FILE holdout/mutable_default.py
#|def collect(item, bucket=[]):
#|    bucket.append(item)
#|    return list(bucket)
#|# ESCHER END holdout/mutable_default.py
#|# ESCHER FILE manifest.json
#|{
#|  "form": "Ring 0 manifest for the desk Escher program loop. The loop does not edit these files.",
#|  "files": [
#|    {
#|      "path": "escher.py",
#|      "bytes": 7744,
#|      "sha256": "d16b1efd3491f3aca14f3d3efb1c25c0df1173e70408ad1a4bb22a4744c8bb6e"
#|    },
#|    {
#|      "path": "tcb.py",
#|      "bytes": 2835,
#|      "sha256": "737fd49fc4a5c481f7159624279d6358d7c3ae6f8fa7d0e57cd7fc9443e692f1"
#|    },
#|    {
#|      "path": "snapshot.py",
#|      "bytes": 3065,
#|      "sha256": "585a6720385f05afda33eeb0e9180a36839efb5434431de0bd2ad88e594827af"
#|    },
#|    {
#|      "path": "history.py",
#|      "bytes": 900,
#|      "sha256": "529beb2a394a61bbbbd2054da09f887b8c579444ef7ea2b83b7b38a9423ce2ff"
#|    },
#|    {
#|      "path": "operators.py",
#|      "bytes": 64223,
#|      "sha256": "3f84bbd504090d075fe6ce01403db45050048ae686a9bf4d0b79ff772e8ac5f0"
#|    },
#|    {
#|      "path": "score.py",
#|      "bytes": 7149,
#|      "sha256": "32275f049f91d6702451722fedecb855405e6b1b3046bb0cafbf09ae33539e23"
#|    },
#|    {
#|      "path": "harness.py",
#|      "bytes": 10220,
#|      "sha256": "5346bd77102f3d5e95a0f3e7a50a4efcafde5ad57b8c4dac9f201794cb3d9627"
#|    },
#|    {
#|      "path": "search.py",
#|      "bytes": 21596,
#|      "sha256": "36ccd2be7db501b197328f11a8ea82a6cfd20b0119f9c5bd2a46a5aad495c263"
#|    },
#|    {
#|      "path": "meta.py",
#|      "bytes": 6349,
#|      "sha256": "5fba4965d6759cecc6e1c7a58ff5ea092ca028e186e34c379067b5eac8868aa9"
#|    }
#|  ]
#|}
#|# ESCHER END manifest.json
#|# ESCHER FILE meta.py
#|"""Meta-RSI: try a policy self-edit on a shadow copy, revert if holdout does not improve."""
#|from __future__ import annotations
#|
#|import json
#|import tempfile
#|from pathlib import Path
#|
#|from policy import POLICY
#|from search import search
#|from snapshot import write_snapshot
#|
#|HERE = Path(__file__).resolve().parent
#|HOLDOUT = HERE / "holdout"
#|
#|
#|def _holdout_score(policy: dict) -> float:
#|    total = 0.0
#|    if not HOLDOUT.is_dir():
#|        return 0.0
#|    for path in sorted(HOLDOUT.glob("*.py")):
#|        with tempfile.TemporaryDirectory(prefix="escher-holdout-") as tmp:
#|            run_dir = Path(tmp) / "run"
#|            run_dir.mkdir()
#|            write_snapshot(path, run_dir / "snapshot")
#|            result = search(run_dir, path, "file", policy=policy)
#|            total += float(result["quality_after"]) - float(result["quality_before"])
#|    return round(total, 4)
#|
#|
#|def _candidates(base: dict, round_no: int) -> list[dict]:
#|    out = []
#|    stricter = dict(base)
#|    stricter["policy_version"] = f"escher-r{round_no}-strict"
#|    stricter["min_quality_gain"] = float(base["min_quality_gain"]) + 0.05
#|    out.append(stricter)
#|    wider = dict(base)
#|    wider["policy_version"] = f"escher-r{round_no}-wider"
#|    wider["barren_generations"] = int(base.get("barren_generations", 3)) + 1
#|    wider["max_generations"] = int(base["max_generations"]) + 2
#|    out.append(wider)
#|    eager = dict(base)
#|    eager["policy_version"] = f"escher-r{round_no}-eager"
#|    eager["min_quality_gain"] = 0.0
#|    out.append(eager)
#|    return out
#|
#|
#|def run_meta(run_dir: Path) -> dict:
#|    live = dict(POLICY)
#|    baseline = _holdout_score(live)
#|    history = run_dir / "history.jsonl"
#|    current = dict(live)
#|    best = None
#|    best_score = baseline
#|    rows = []
#|    barren = 0
#|    rounds_run = 0
#|    stop_reason = "round_cap"
#|    for round_no in range(1, int(live.get("meta_rounds", 4)) + 1):
#|        rounds_run = round_no
#|        kept_this_round = False
#|        for cand in _candidates(current, round_no):
#|            score = _holdout_score(cand)
#|            improved = score > best_score
#|            row = {
#|                "round": round_no,
#|                "policy_version": cand["policy_version"],
#|                "holdout_gain": score,
#|                "result": "keep" if improved else "revert",
#|            }
#|            rows.append(row)
#|            with history.open("a") as fh:
#|                fh.write(json.dumps({
#|                    "operator": "meta_policy",
#|                    "round": round_no,
#|                    "policy_version": cand["policy_version"],
#|                    "holdout_gain": score,
#|                    "baseline_gain": best_score,
#|                    "result": "keep" if improved else "revert",
#|                }, sort_keys=True) + "\n")
#|            if improved:
#|                best = cand
#|                best_score = score
#|                current = dict(cand)
#|                kept_this_round = True
#|        if kept_this_round:
#|            barren = 0
#|        else:
#|            barren += 1
#|            if barren >= int(live.get("meta_barren_rounds", 2)):
#|                stop_reason = "barren"
#|                break
#|
#|    live_ops = (HERE / "operators.py").read_text()
#|    shadow_ops = run_dir / "shadow_operators.py"
#|    needle = "params = sorted((_loaded_names(stmt) - assigned) & _function_locals(node))"
#|    op_candidate = live_ops.replace(needle, needle + "[:8]", 1)
#|    ops_score = baseline
#|    ops_kept = False
#|    if op_candidate != live_ops:
#|        shadow_ops.write_text(op_candidate)
#|        op_policy = dict(current)
#|        op_policy["operators_file"] = str(shadow_ops)
#|        op_policy["policy_version"] = "escher-operators-param-cap"
#|        ops_score = _holdout_score(op_policy)
#|        ops_kept = ops_score > best_score
#|        rows.append({
#|            "round": rounds_run,
#|            "policy_version": "escher-operators-param-cap",
#|            "holdout_gain": ops_score,
#|            "result": "keep" if ops_kept else "revert",
#|        })
#|        with history.open("a") as fh:
#|            fh.write(json.dumps({
#|                "operator": "meta_operators",
#|                "policy_version": "escher-operators-param-cap",
#|                "holdout_gain": ops_score,
#|                "baseline_gain": best_score,
#|                "result": "keep" if ops_kept else "revert",
#|            }, sort_keys=True) + "\n")
#|        if ops_kept:
#|            best_score = ops_score
#|    if not ops_kept and shadow_ops.exists():
#|        shadow_ops.write_text(live_ops)
#|
#|    result = {
#|        "baseline_holdout_gain": baseline,
#|        "best_holdout_gain": best_score,
#|        "reverted": best is None and not ops_kept,
#|        "operators_kept": ops_kept,
#|        "rounds_run": rounds_run,
#|        "stop_reason": stop_reason,
#|        "tried": rows,
#|    }
#|    shadow = run_dir / "shadow_policy.py"
#|    live_src = (HERE / "policy.py").read_text()
#|    if best is None:
#|        shadow.write_text(live_src)
#|        (run_dir / "REVERTED.txt").write_text(
#|            "No policy self-edit beat the holdout. Live policy was left unchanged.\n"
#|        )
#|    else:
#|        shadow.write_text(_render_policy(best))
#|        packet = {
#|            "audit_status": "PENDING_DESK_AUDIT_AND_HUMAN_TAP",
#|            "packet_kind": "ESCHER_SELF_PACKET",
#|            "applied": False,
#|            "holdout_gain_before": baseline,
#|            "holdout_gain_after": best_score,
#|            "forward_diff": _policy_diff(live_src, shadow.read_text()),
#|            "inverse_diff": _policy_diff(shadow.read_text(), live_src),
#|            "requires_human_tap": True,
#|        }
#|        (run_dir / "packet.json").write_text(json.dumps(packet, indent=2) + "\n")
#|        result["packet"] = "PENDING_DESK_AUDIT_AND_HUMAN_TAP"
#|    (run_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
#|    return result
#|
#|
#|def _render_policy(policy: dict) -> str:
#|    body = json.dumps(policy, indent=4)
#|    return (
#|        '"""Shadow policy proposed by Meta-RSI. Live policy.py is unchanged until apply."""\n'
#|        "from __future__ import annotations\n\n"
#|        f"POLICY = {body}\n"
#|    )
#|
#|
#|def _policy_diff(before: str, after: str) -> str:
#|    import difflib
#|    return "".join(difflib.unified_diff(
#|        before.splitlines(keepends=True),
#|        after.splitlines(keepends=True),
#|        fromfile="a/policy.py",
#|        tofile="b/policy.py",
#|    ))
#|# ESCHER END meta.py
#|# ESCHER FILE operators.py
#|"""General AST operators for Python program fixes."""
#|from __future__ import annotations
#|
#|import ast
#|import textwrap
#|from typing import Callable
#|
#|from score import measure_source, quality
#|
#|
#|def _mutable_kind(default: ast.AST) -> str | None:
#|    if isinstance(default, ast.List):
#|        return "[]"
#|    if isinstance(default, ast.Dict):
#|        return "{}"
#|    if isinstance(default, ast.Set):
#|        return "set()"
#|    if isinstance(default, ast.Call) and isinstance(default.func, ast.Name) and not default.args and not default.keywords:
#|        if default.func.id == "list":
#|            return "[]"
#|        if default.func.id == "dict":
#|            return "{}"
#|        if default.func.id == "set":
#|            return "set()"
#|    return None
#|
#|
#|class _MutableDefault(ast.NodeTransformer):
#|    def __init__(self) -> None:
#|        self.changed = 0
#|
#|    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
#|        self.generic_visit(node)
#|        return self._fix(node)
#|
#|    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
#|        self.generic_visit(node)
#|        return self._fix(node)
#|
#|    def _fix(self, node: ast.AST) -> ast.AST:
#|        args = node.args
#|        positional = list(args.posonlyargs) + list(args.args)
#|        defaults = list(args.defaults)
#|        offset = len(positional) - len(defaults)
#|        inserts = []
#|        new_defaults = []
#|        for index, default in enumerate(defaults):
#|            kind = _mutable_kind(default)
#|            if kind is None:
#|                new_defaults.append(default)
#|                continue
#|            name = positional[offset + index].arg
#|            new_defaults.append(ast.Constant(value=None))
#|            inserts.append(_none_assign(name, kind))
#|            self.changed += 1
#|        args.defaults = new_defaults
#|        kw_defaults = []
#|        for arg, default in zip(args.kwonlyargs, args.kw_defaults):
#|            if default is None:
#|                kw_defaults.append(None)
#|                continue
#|            kind = _mutable_kind(default)
#|            if kind is None:
#|                kw_defaults.append(default)
#|                continue
#|            kw_defaults.append(ast.Constant(value=None))
#|            inserts.append(_none_assign(arg.arg, kind))
#|            self.changed += 1
#|        args.kw_defaults = kw_defaults
#|        if inserts:
#|            node.body = inserts + list(node.body)
#|        return node
#|
#|
#|def _none_assign(name: str, kind: str) -> ast.If:
#|    if kind == "[]":
#|        value: ast.AST = ast.List(elts=[], ctx=ast.Load())
#|    elif kind == "{}":
#|        value = ast.Dict(keys=[], values=[])
#|    else:
#|        value = ast.Call(func=ast.Name(id="set", ctx=ast.Load()), args=[], keywords=[])
#|    return ast.If(
#|        test=ast.Compare(
#|            left=ast.Name(id=name, ctx=ast.Load()),
#|            ops=[ast.Is()],
#|            comparators=[ast.Constant(value=None)],
#|        ),
#|        body=[
#|            ast.Assign(
#|                targets=[ast.Name(id=name, ctx=ast.Store())],
#|                value=value,
#|            )
#|        ],
#|        orelse=[],
#|    )
#|
#|
#|class _BareExcept(ast.NodeTransformer):
#|    def __init__(self) -> None:
#|        self.changed = 0
#|
#|    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> ast.AST:
#|        self.generic_visit(node)
#|        if node.type is None:
#|            node.type = ast.Name(id="Exception", ctx=ast.Load())
#|            self.changed += 1
#|        return node
#|
#|
#|class _UnusedLocal(ast.NodeTransformer):
#|    def __init__(self) -> None:
#|        self.changed = 0
#|
#|    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
#|        self.generic_visit(node)
#|        return self._fix(node)
#|
#|    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
#|        self.generic_visit(node)
#|        return self._fix(node)
#|
#|    def _fix(self, node: ast.AST) -> ast.AST:
#|        loaded = {
#|            child.id
#|            for child in ast.walk(node)
#|            if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load)
#|        }
#|        new_body = []
#|        for stmt in node.body:
#|            if (
#|                isinstance(stmt, ast.Assign)
#|                and len(stmt.targets) == 1
#|                and isinstance(stmt.targets[0], ast.Name)
#|                and isinstance(stmt.value, (ast.Constant, ast.Name))
#|                and stmt.targets[0].id not in loaded
#|                and not stmt.targets[0].id.startswith("_")
#|            ):
#|                self.changed += 1
#|                continue
#|            new_body.append(stmt)
#|        if not new_body:
#|            new_body = [ast.Pass()]
#|        node.body = new_body
#|        return node
#|
#|
#|def _cyclo(node: ast.AST) -> int:
#|    score = 1
#|    for child in ast.walk(node):
#|        if isinstance(child, (ast.If, ast.For, ast.While, ast.ExceptHandler, ast.With, ast.Assert)):
#|            score += 1
#|        elif isinstance(child, ast.BoolOp):
#|            score += max(0, len(child.values) - 1)
#|        elif isinstance(child, ast.comprehension):
#|            score += 1 + len(child.ifs)
#|    return score
#|
#|
#|class _NoneCompare(ast.NodeTransformer):
#|    def __init__(self) -> None:
#|        self.changed = 0
#|
#|    def visit_Compare(self, node: ast.Compare) -> ast.AST:
#|        self.generic_visit(node)
#|        if len(node.ops) != 1 or len(node.comparators) != 1:
#|            return node
#|        right = node.comparators[0]
#|        if not isinstance(right, ast.Constant) or right.value is not None:
#|            return node
#|        if isinstance(node.ops[0], ast.Eq):
#|            node.ops = [ast.Is()]
#|            self.changed += 1
#|        elif isinstance(node.ops[0], ast.NotEq):
#|            node.ops = [ast.IsNot()]
#|            self.changed += 1
#|        return node
#|
#|
#|class _SplitComplex(ast.NodeTransformer):
#|    def __init__(self, split_at: int) -> None:
#|        self.split_at = split_at
#|        self.changed = 0
#|        self._helpers: list[ast.FunctionDef] = []
#|
#|    def visit_Module(self, node: ast.Module) -> ast.AST:
#|        self.generic_visit(node)
#|        if self._helpers:
#|            node.body.extend(self._helpers)
#|        return node
#|
#|    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
#|        self.generic_visit(node)
#|        if self.changed or _cyclo(node) < self.split_at or len(node.body) < 3:
#|            return node
#|        last = node.body[-1]
#|        if not isinstance(last, ast.If):
#|            return node
#|        loaded = sorted({
#|            child.id
#|            for child in ast.walk(last)
#|            if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load)
#|        })
#|        helper_name = f"_escher_split_{node.name}"
#|        helper = ast.FunctionDef(
#|            name=helper_name,
#|            args=ast.arguments(
#|                posonlyargs=[],
#|                args=[ast.arg(arg=name) for name in loaded],
#|                kwonlyargs=[],
#|                kw_defaults=[],
#|                defaults=[],
#|            ),
#|            body=[last],
#|            decorator_list=[],
#|        )
#|        call = ast.Expr(
#|            value=ast.Call(
#|                func=ast.Name(id=helper_name, ctx=ast.Load()),
#|                args=[ast.Name(id=name, ctx=ast.Load()) for name in loaded],
#|                keywords=[],
#|            )
#|        )
#|        # A trailing if that returns must keep returning. Only split when the
#|        # if does not return or break, so the helper call is equivalent.
#|        if any(isinstance(child, (ast.Return, ast.Break, ast.Continue, ast.Yield)) for child in ast.walk(last)):
#|            return node
#|        node.body = list(node.body[:-1]) + [call]
#|        self._helpers.append(helper)
#|        self.changed += 1
#|        return node
#|
#|
#|def _assigned_names(node: ast.AST) -> set[str]:
#|    names = set()
#|    skip = set()
#|    for child in ast.walk(node):
#|        if isinstance(child, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
#|            for generator in child.generators:
#|                for target in ast.walk(generator.target):
#|                    if isinstance(target, ast.Name):
#|                        skip.add(id(target))
#|    for child in ast.walk(node):
#|        if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Store) and id(child) not in skip:
#|            names.add(child.id)
#|    return names
#|
#|
#|def _loaded_names(node: ast.AST) -> set[str]:
#|    names = set()
#|    for child in ast.walk(node):
#|        if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load):
#|            names.add(child.id)
#|    return names
#|
#|
#|def _has_escape(node: ast.AST) -> bool:
#|    return any(
#|        isinstance(child, (ast.Return, ast.Break, ast.Continue, ast.Yield, ast.YieldFrom))
#|        for child in ast.walk(node)
#|    )
#|
#|
#|class _ExtractBlock(ast.NodeTransformer):
#|    """Extract one safe nested block from a high-complexity function."""
#|
#|    def __init__(self, split_at: int) -> None:
#|        self.split_at = split_at
#|        self.changed = 0
#|        self._helpers: list[ast.FunctionDef] = []
#|
#|    def visit_Module(self, node: ast.Module) -> ast.AST:
#|        self.generic_visit(node)
#|        if self._helpers:
#|            node.body.extend(self._helpers)
#|        return node
#|
#|    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
#|        if self.changed or _cyclo(node) < self.split_at:
#|            return node
#|        for index, stmt in enumerate(list(node.body)):
#|            if not isinstance(stmt, (ast.If, ast.For, ast.While, ast.With)):
#|                continue
#|            if _has_escape(stmt):
#|                continue
#|            after = node.body[index + 1 :]
#|            assigned = _assigned_names(stmt)
#|            later_loads = set()
#|            for later in after:
#|                later_loads |= _loaded_names(later)
#|            if assigned & later_loads:
#|                continue
#|            helper_name = f"_escher_extract_{node.name}_{index}"
#|            params = sorted((_loaded_names(stmt) - assigned) & _function_locals(node))
#|            helper = ast.FunctionDef(
#|                name=helper_name,
#|                args=ast.arguments(
#|                    posonlyargs=[],
#|                    args=[ast.arg(arg=name) for name in params],
#|                    kwonlyargs=[],
#|                    kw_defaults=[],
#|                    defaults=[],
#|                ),
#|                body=[stmt],
#|                decorator_list=[],
#|            )
#|            call = ast.Expr(
#|                value=ast.Call(
#|                    func=ast.Name(id=helper_name, ctx=ast.Load()),
#|                    args=[ast.Name(id=name, ctx=ast.Load()) for name in params],
#|                    keywords=[],
#|                )
#|            )
#|            node.body = list(node.body[:index]) + [call] + list(after)
#|            self._helpers.append(helper)
#|            self.changed += 1
#|            return node
#|        return node
#|
#|
#|def _stored_outside_comprehensions(fn: ast.AST) -> set[str]:
#|    """Names stored where a later call can still see them.
#|
#|    A comprehension target is local to that comprehension. The same name used
#|    as a loop target or assignment in the function stays a function local.
#|    """
#|    names: set[str] = set()
#|
#|    def collect(node: ast.AST) -> None:
#|        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
#|            for generator in node.generators:
#|                collect(generator.iter)
#|                for cond in generator.ifs:
#|                    collect(cond)
#|            if isinstance(node, ast.DictComp):
#|                collect(node.key)
#|                collect(node.value)
#|            else:
#|                collect(node.elt)
#|            return
#|        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
#|            names.add(node.id)
#|        elif isinstance(node, ast.ExceptHandler) and node.name:
#|            names.add(node.name)
#|        for child in ast.iter_child_nodes(node):
#|            collect(child)
#|
#|    collect(fn)
#|    return names
#|
#|
#|def _function_locals(fn: ast.AST) -> set[str]:
#|    names = set()
#|    if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
#|        for arg in list(fn.args.posonlyargs) + list(fn.args.args) + list(fn.args.kwonlyargs):
#|            names.add(arg.arg)
#|        if fn.args.vararg:
#|            names.add(fn.args.vararg.arg)
#|        if fn.args.kwarg:
#|            names.add(fn.args.kwarg.arg)
#|    # Comprehension-only targets are not visible at the call site.
#|    return names | _stored_outside_comprehensions(fn)
#|
#|
#|def _line_indent(line: str) -> str:
#|    return line[: len(line) - len(line.lstrip(" "))]
#|
#|
#|def _searchable_functions(tree: ast.AST) -> list[ast.FunctionDef]:
#|    """Top-level functions and methods. Nested functions stay in place."""
#|    found: list[ast.FunctionDef] = []
#|
#|    def visit(node: ast.AST, nested: bool) -> None:
#|        for child in ast.iter_child_nodes(node):
#|            if isinstance(child, ast.FunctionDef):
#|                if not nested and not child.name.startswith("_escher_"):
#|                    found.append(child)
#|                visit(child, True)
#|            elif isinstance(child, ast.AsyncFunctionDef):
#|                visit(child, True)
#|            else:
#|                visit(child, nested)
#|
#|    visit(tree, False)
#|    found.sort(key=lambda fn: (-_cyclo(fn), fn.lineno))
#|    return found
#|
#|
#|def _insert_helper(lines: list[str], helper: list[str]) -> list[str]:
#|    """Put a helper before a module main guard so a running script can call it."""
#|    if lines and not lines[-1].endswith("\n"):
#|        lines = list(lines)
#|        lines[-1] += "\n"
#|    insert_at = len(lines)
#|    for index, line in enumerate(lines):
#|        if line.startswith("if __name__"):
#|            insert_at = index
#|            break
#|    helper_lines = list(helper)
#|    if helper_lines and not helper_lines[0].startswith("\n"):
#|        helper_lines.insert(0, "\n")
#|    if helper_lines and not helper_lines[-1].endswith("\n"):
#|        helper_lines[-1] += "\n"
#|    placed = lines[:insert_at] + helper_lines
#|    if insert_at < len(lines):
#|        if placed and placed[-1].strip():
#|            placed.append("\n")
#|        placed.extend(lines[insert_at:])
#|    return placed
#|
#|
#|def _extract_block_source(source: str, split_at: int) -> str | None:
#|    tree = ast.parse(source)
#|    lines = source.splitlines(keepends=True)
#|    for node in _searchable_functions(tree):
#|        if _cyclo(node) < split_at:
#|            continue
#|        for index, stmt in enumerate(node.body):
#|            if not isinstance(stmt, (ast.If, ast.For, ast.While, ast.With)):
#|                continue
#|            if _has_escape(stmt) and not (
#|                isinstance(stmt, (ast.If, ast.With))
#|                and not any(isinstance(child, (ast.Return, ast.Break, ast.Yield, ast.YieldFrom)) for child in ast.walk(stmt))
#|                and not _continue_escapes(stmt)
#|            ):
#|                continue
#|            assigned = _assigned_names(stmt)
#|            later_loads = set()
#|            for later in node.body[index + 1 :]:
#|                later_loads |= _loaded_names(later)
#|            if assigned & later_loads:
#|                continue
#|            start = stmt.lineno - 1
#|            end = stmt.end_lineno
#|            block = lines[start:end]
#|            if not block:
#|                continue
#|            indent = _line_indent(block[0])
#|            helper_name = f"_escher_extract_{node.name}_{node.lineno}_{index}"
#|            params = sorted((_loaded_names(stmt) - assigned) & _function_locals(node))
#|            call = f"{indent}{helper_name}({', '.join(params)})\n"
#|            helper = [f"\ndef {helper_name}({', '.join(params)}):\n"]
#|            for line in block:
#|                helper.append("    " + line[len(indent) :] if line.startswith(indent) else "    " + line)
#|            if not helper[-1].endswith("\n"):
#|                helper[-1] += "\n"
#|            new_lines = lines[:start] + [call] + lines[end:]
#|            return "".join(_insert_helper(new_lines, helper))
#|    return None
#|
#|
#|def _split_complex_source(source: str, split_at: int) -> str | None:
#|    tree = ast.parse(source)
#|    lines = source.splitlines(keepends=True)
#|    for node in _searchable_functions(tree):
#|        if _cyclo(node) < split_at or len(node.body) < 3:
#|            continue
#|        last = node.body[-1]
#|        if not isinstance(last, ast.If) or _has_escape(last):
#|            continue
#|        start = last.lineno - 1
#|        end = last.end_lineno
#|        block = lines[start:end]
#|        if not block:
#|            continue
#|        indent = _line_indent(block[0])
#|        helper_name = f"_escher_split_{node.name}_{node.lineno}"
#|        params = sorted(_loaded_names(last) & _function_locals(node))
#|        call = f"{indent}{helper_name}({', '.join(params)})\n"
#|        helper = [f"\ndef {helper_name}({', '.join(params)}):\n"]
#|        for line in block:
#|            helper.append("    " + line[len(indent) :] if line.startswith(indent) else "    " + line)
#|        new_lines = lines[:start] + [call] + lines[end:]
#|        return "".join(_insert_helper(new_lines, helper))
#|    return None
#|
#|
#|def text_clean(source: str) -> str | None:
#|    lines = source.splitlines()
#|    cleaned = [line.rstrip() for line in lines]
#|    result = "\n".join(cleaned)
#|    if source.endswith("\n") or cleaned:
#|        result += "\n"
#|    if result == source:
#|        return None
#|    return result
#|
#|
#|def _apply(source: str, transformer: ast.NodeTransformer) -> str | None:
#|    tree = ast.parse(source)
#|    new_tree = transformer.visit(tree)
#|    ast.fix_missing_locations(new_tree)
#|    if getattr(transformer, "changed", 0) == 0:
#|        return None
#|    return ast.unparse(new_tree) + "\n"
#|
#|
#|OPERATORS: dict[str, Callable[..., str | None]] = {}
#|
#|
#|def _offset(source: str, lineno: int, col: int) -> int:
#|    lines = source.splitlines(keepends=True)
#|    return sum(len(line) for line in lines[: lineno - 1]) + col
#|
#|
#|def _mutable_default_source(source: str) -> str | None:
#|    tree = ast.parse(source)
#|    for node in ast.walk(tree):
#|        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
#|            continue
#|        positional = list(node.args.posonlyargs) + list(node.args.args)
#|        defaults = list(node.args.defaults)
#|        offset = len(positional) - len(defaults)
#|        chosen = None
#|        for index, default in enumerate(defaults):
#|            kind = _mutable_kind(default)
#|            if kind is None:
#|                continue
#|            chosen = (positional[offset + index].arg, kind, default)
#|            break
#|        if chosen is None:
#|            for arg, default in zip(node.args.kwonlyargs, node.args.kw_defaults):
#|                if default is None:
#|                    continue
#|                kind = _mutable_kind(default)
#|                if kind is None:
#|                    continue
#|                chosen = (arg.arg, kind, default)
#|                break
#|        if chosen is None:
#|            continue
#|        name, kind, default = chosen
#|        start = _offset(source, default.lineno, default.col_offset)
#|        end = _offset(source, default.end_lineno, default.end_col_offset)
#|        body0 = node.body[0]
#|        insert_at_line = body0.lineno
#|        if (
#|            isinstance(body0, ast.Expr)
#|            and isinstance(body0.value, ast.Constant)
#|            and isinstance(body0.value.value, str)
#|            and len(node.body) > 1
#|        ):
#|            insert_at_line = node.body[1].lineno
#|        lines = source.splitlines(keepends=True)
#|        indent = _line_indent(lines[body0.lineno - 1])
#|        guard = (
#|            f"{indent}if {name} is None:\n"
#|            f"{indent}    {name} = {kind}\n"
#|        )
#|        insert_at = sum(len(line) for line in lines[: insert_at_line - 1])
#|        updated = source[:start] + "None" + source[end:]
#|        if insert_at >= end:
#|            insert_at += len("None") - (end - start)
#|        elif insert_at > start:
#|            return None
#|        return updated[:insert_at] + guard + updated[insert_at:]
#|    return None
#|
#|
#|def _replace_node_source(source: str, node: ast.AST, new_text: str) -> str:
#|    start = _offset(source, node.lineno, node.col_offset)
#|    end = _offset(source, node.end_lineno, node.end_col_offset)
#|    return source[:start] + new_text + source[end:]
#|
#|
#|def _bare_except_source(source: str) -> str | None:
#|    tree = ast.parse(source)
#|    for node in ast.walk(tree):
#|        if isinstance(node, ast.ExceptHandler) and node.type is None:
#|            lines = source.splitlines(keepends=True)
#|            line = lines[node.lineno - 1]
#|            if "except:" not in line:
#|                return None
#|            lines[node.lineno - 1] = line.replace("except:", "except Exception:", 1)
#|            return "".join(lines)
#|    return None
#|
#|
#|def _none_compare_source(source: str) -> str | None:
#|    tree = ast.parse(source)
#|    for node in ast.walk(tree):
#|        if not isinstance(node, ast.Compare) or len(node.ops) != 1 or len(node.comparators) != 1:
#|            continue
#|        right = node.comparators[0]
#|        if not isinstance(right, ast.Constant) or right.value is not None:
#|            continue
#|        segment = ast.get_source_segment(source, node)
#|        if segment is None:
#|            return None
#|        if isinstance(node.ops[0], ast.Eq) and "==" in segment:
#|            return _replace_node_source(source, node, segment.replace("==", "is", 1))
#|        if isinstance(node.ops[0], ast.NotEq) and "!=" in segment:
#|            return _replace_node_source(source, node, segment.replace("!=", "is not", 1))
#|    return None
#|
#|
#|def _unused_local_source(source: str) -> str | None:
#|    tree = ast.parse(source)
#|    for node in ast.walk(tree):
#|        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
#|            continue
#|        loaded = {
#|            child.id
#|            for child in ast.walk(node)
#|            if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load)
#|        }
#|        for stmt in node.body:
#|            if (
#|                isinstance(stmt, ast.Assign)
#|                and len(stmt.targets) == 1
#|                and isinstance(stmt.targets[0], ast.Name)
#|                and isinstance(stmt.value, (ast.Constant, ast.Name))
#|                and stmt.targets[0].id not in loaded
#|                and not stmt.targets[0].id.startswith("_")
#|                and stmt.lineno == stmt.end_lineno
#|            ):
#|                lines = source.splitlines(keepends=True)
#|                del lines[stmt.lineno - 1]
#|                if not lines:
#|                    return "pass\n"
#|                return "".join(lines)
#|    return None
#|
#|
#|def _unused_import_source(source: str) -> str | None:
#|    tree = ast.parse(source)
#|    loaded = {
#|        node.id
#|        for node in ast.walk(tree)
#|        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
#|    }
#|    lines = source.splitlines(keepends=True)
#|    for node in tree.body:
#|        if not isinstance(node, (ast.Import, ast.ImportFrom)) or node.lineno != node.end_lineno:
#|            continue
#|        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
#|            continue
#|        names = []
#|        if isinstance(node, ast.Import):
#|            names = [alias.asname or alias.name.split(".")[0] for alias in node.names]
#|        else:
#|            names = [alias.asname or alias.name for alias in node.names if alias.name != "*"]
#|        if names and all(name not in loaded for name in names):
#|            del lines[node.lineno - 1]
#|            return "".join(lines)
#|    return None
#|
#|
#|def _return_only_if(stmt: ast.AST) -> bool:
#|    if not isinstance(stmt, ast.If):
#|        return False
#|    if isinstance(stmt.test, ast.Name) and stmt.test.id.startswith("_escher_flag"):
#|        return False
#|    if not any(isinstance(child, ast.Return) for child in ast.walk(stmt)):
#|        return False
#|    for child in ast.walk(stmt):
#|        if isinstance(child, (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.NamedExpr, ast.Break, ast.Continue, ast.Yield, ast.YieldFrom, ast.Raise, ast.Delete, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Global, ast.Nonlocal)):
#|            return False
#|    return _block_returns_or_ifs(stmt.body) and _block_returns_or_ifs(stmt.orelse)
#|
#|
#|def _block_returns_or_ifs(body: list[ast.stmt]) -> bool:
#|    for stmt in body:
#|        if isinstance(stmt, ast.Return):
#|            continue
#|        if isinstance(stmt, ast.If) and _block_returns_or_ifs(stmt.body) and _block_returns_or_ifs(stmt.orelse):
#|            continue
#|        if isinstance(stmt, ast.Pass):
#|            continue
#|        return False
#|    return True
#|
#|
#|class _PackReturns(ast.NodeTransformer):
#|    def visit_Return(self, node: ast.Return) -> ast.AST:
#|        value = node.value if node.value is not None else ast.Constant(value=None)
#|        return ast.Return(value=ast.Tuple(elts=[ast.Constant(value=True), value], ctx=ast.Load()))
#|
#|
#|def _extract_return_source(source: str, split_at: int) -> str | None:
#|    tree = ast.parse(source)
#|    lines = source.splitlines(keepends=True)
#|    for node in _searchable_functions(tree):
#|        if _cyclo(node) < split_at:
#|            continue
#|        taken = _function_locals(node)
#|        for index, stmt in enumerate(node.body):
#|            if not _return_only_if(stmt):
#|                continue
#|            flag = f"_escher_flag_{node.lineno}_{index}"
#|            value = f"_escher_value_{node.lineno}_{index}"
#|            if flag in taken or value in taken:
#|                continue
#|            start = stmt.lineno - 1
#|            end = stmt.end_lineno
#|            block = lines[start:end]
#|            if not block:
#|                continue
#|            indent = _line_indent(block[0])
#|            helper_name = f"_escher_extract_{node.name}_{node.lineno}_{index}"
#|            params = sorted(_loaded_names(stmt) & taken)
#|            packed = _PackReturns().visit(ast.parse(textwrap.dedent("".join(block))).body[0])
#|            ast.fix_missing_locations(packed)
#|            helper_if = ast.unparse(packed)
#|            helper = [f"\ndef {helper_name}({', '.join(params)}):\n"]
#|            for line in helper_if.splitlines():
#|                helper.append(f"    {line}\n")
#|            helper.append("    return (False, None)\n")
#|            call = (
#|                f"{indent}{flag}, {value} = {helper_name}({', '.join(params)})\n"
#|                f"{indent}if {flag}:\n"
#|                f"{indent}    return {value}\n"
#|            )
#|            new_lines = lines[:start] + [call] + lines[end:]
#|            return "".join(_insert_helper(new_lines, helper))
#|    return None
#|
#|
#|def _has_exit(stmt: ast.AST) -> bool:
#|    return any(isinstance(child, (ast.Return, ast.Yield, ast.YieldFrom, ast.Break)) for child in ast.walk(stmt))
#|
#|
#|def _continue_escapes(stmt: ast.AST) -> bool:
#|    if isinstance(stmt, (ast.For, ast.While)):
#|        return False
#|
#|    def walk(node: ast.AST, in_loop: bool) -> bool:
#|        for child in ast.iter_child_nodes(node):
#|            if isinstance(child, ast.Continue) and not in_loop:
#|                return True
#|            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
#|                continue
#|            nested = in_loop or isinstance(child, (ast.For, ast.While, ast.AsyncFor))
#|            if walk(child, nested):
#|                return True
#|        return False
#|
#|    return walk(stmt, False)
#|
#|
#|def _assigned_before(fn: ast.FunctionDef, index: int) -> set[str]:
#|    names = set()
#|    for stmt in fn.body[:index]:
#|        if isinstance(stmt, ast.Assign):
#|            for target in stmt.targets:
#|                if isinstance(target, ast.Name):
#|                    names.add(target.id)
#|        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
#|            names.add(stmt.target.id)
#|    return names
#|
#|
#|def _definitely_assigned(stmt: ast.AST, name: str) -> bool:
#|    if isinstance(stmt, ast.Assign):
#|        return any(isinstance(target, ast.Name) and target.id == name for target in stmt.targets)
#|    if isinstance(stmt, ast.If) and stmt.orelse:
#|        return _block_assigns(stmt.body, name) and _block_assigns(stmt.orelse, name)
#|    if isinstance(stmt, ast.With):
#|        return _block_assigns(stmt.body, name)
#|    return False
#|
#|
#|def _block_assigns(body: list[ast.stmt], name: str) -> bool:
#|    return any(_definitely_assigned(stmt, name) for stmt in body)
#|
#|
#|def _free_loads(stmt: ast.AST) -> set[str]:
#|    free: set[str] = set()
#|    bound: set[str] = set()
#|
#|    def visit(node: ast.AST) -> None:
#|        if isinstance(node, ast.Name):
#|            if isinstance(node.ctx, ast.Load) and node.id not in bound:
#|                free.add(node.id)
#|            elif isinstance(node.ctx, ast.Store):
#|                bound.add(node.id)
#|            return
#|        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
#|            for generator in node.generators:
#|                visit(generator.iter)
#|                for target in ast.walk(generator.target):
#|                    if isinstance(target, ast.Name):
#|                        bound.add(target.id)
#|                for cond in generator.ifs:
#|                    visit(cond)
#|            if isinstance(node, ast.DictComp):
#|                visit(node.key)
#|                visit(node.value)
#|            else:
#|                visit(node.elt)
#|            return
#|        if isinstance(node, (ast.For, ast.While)):
#|            if isinstance(node, ast.For):
#|                visit(node.iter)
#|                for target in ast.walk(node.target):
#|                    if isinstance(target, ast.Name):
#|                        bound.add(target.id)
#|            else:
#|                visit(node.test)
#|            for child in list(node.body) + list(node.orelse):
#|                visit(child)
#|            return
#|        for child in ast.iter_child_nodes(node):
#|            visit(child)
#|
#|    visit(stmt)
#|    return free
#|
#|
#|def _later_live_loads(fn: ast.FunctionDef, index: int) -> set[str]:
#|    live: set[str] = set()
#|    killed: set[str] = set()
#|    for stmt in fn.body[index + 1 :]:
#|        live |= _free_loads(stmt) - killed
#|        if isinstance(stmt, ast.Assign):
#|            for target in stmt.targets:
#|                if isinstance(target, ast.Name) and target.id not in _free_loads(stmt.value):
#|                    killed.add(target.id)
#|        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
#|            if stmt.target.id not in _free_loads(stmt.value):
#|                killed.add(stmt.target.id)
#|    return live
#|
#|
#|def _state_candidate(fn: ast.FunctionDef, index: int, stmt: ast.stmt, want_continue: bool) -> tuple[list[str], list[str]] | None:
#|    if not isinstance(stmt, (ast.If, ast.For, ast.While, ast.With)):
#|        return None
#|    if isinstance(stmt, (ast.For, ast.While)):
#|        if any(isinstance(child, (ast.Return, ast.Yield, ast.YieldFrom)) for child in ast.walk(stmt)):
#|            return None
#|    elif _has_exit(stmt) or _continue_escapes(stmt):
#|        return None
#|    has_continue = any(isinstance(child, ast.Continue) for child in ast.walk(stmt))
#|    if want_continue and not (isinstance(stmt, (ast.For, ast.While)) and has_continue):
#|        return None
#|    if not want_continue and _continue_escapes(stmt):
#|        return None
#|    later = _later_live_loads(fn, index)
#|    returned = sorted(_assigned_names(stmt) & later)
#|    if not returned and not want_continue:
#|        return None
#|    locals_ = _function_locals(fn)
#|    args = {arg.arg for arg in list(fn.args.posonlyargs) + list(fn.args.args) + list(fn.args.kwonlyargs)}
#|    before = _assigned_before(fn, index) | args
#|    loaded = _loaded_names(stmt)
#|    kept_returns = []
#|    for name in returned:
#|        if name not in locals_:
#|            return None
#|        if _definitely_assigned(stmt, name) or name in before:
#|            kept_returns.append(name)
#|            continue
#|        # A loop target or a maybe-unbound local cannot be returned.
#|        return None
#|    returned = kept_returns
#|    params = sorted(name for name in (loaded | set(returned)) if name in before)
#|    for name in params:
#|        if name not in before:
#|            return None
#|    return params, returned
#|
#|
#|def _extract_state_source(source: str, split_at: int, want_continue: bool) -> str | None:
#|    tree = ast.parse(source)
#|    lines = source.splitlines(keepends=True)
#|    for node in _searchable_functions(tree):
#|        if _cyclo(node) < split_at:
#|            continue
#|        for index, stmt in enumerate(node.body):
#|            chosen = _state_candidate(node, index, stmt, want_continue)
#|            if chosen is None:
#|                continue
#|            params, returned = chosen
#|            start = stmt.lineno - 1
#|            end = stmt.end_lineno
#|            block = lines[start:end]
#|            if not block:
#|                continue
#|            indent = _line_indent(block[0])
#|            helper_name = f"_escher_extract_{node.name}_{node.lineno}_{index}"
#|            if not returned:
#|                call = f"{indent}{helper_name}({', '.join(params)})\n"
#|            elif len(returned) == 1:
#|                call = f"{indent}{returned[0]} = {helper_name}({', '.join(params)})\n"
#|            else:
#|                call = f"{indent}{', '.join(returned)} = {helper_name}({', '.join(params)})\n"
#|            helper = [f"\ndef {helper_name}({', '.join(params)}):\n"]
#|            for line in block:
#|                helper.append("    " + line[len(indent) :] if line.startswith(indent) else "    " + line)
#|            if not helper[-1].endswith("\n"):
#|                helper[-1] += "\n"
#|            if returned:
#|                helper.append(f"    return {', '.join(returned)}\n")
#|            new_lines = lines[:start] + [call] + lines[end:]
#|            candidate = "".join(_insert_helper(new_lines, helper))
#|            try:
#|                ast.parse(candidate)
#|            except SyntaxError:
#|                continue
#|            return candidate
#|    return None
#|
#|
#|class _PackLoopReturns(ast.NodeTransformer):
#|    def __init__(self, state: list[str]) -> None:
#|        self.state = state
#|
#|    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
#|        return node
#|
#|    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
#|        return node
#|
#|    def visit_Return(self, node: ast.Return) -> ast.AST:
#|        value = node.value if node.value is not None else ast.Constant(value=None)
#|        elts = [ast.Constant(value=True), value] + [ast.Name(id=name, ctx=ast.Load()) for name in self.state]
#|        return ast.Return(value=ast.Tuple(elts=elts, ctx=ast.Load()))
#|
#|
#|def _extract_loop_return_source(source: str, split_at: int) -> str | None:
#|    tree = ast.parse(source)
#|    lines = source.splitlines(keepends=True)
#|    for node in _searchable_functions(tree):
#|        if _cyclo(node) < split_at:
#|            continue
#|        for index, stmt in enumerate(node.body):
#|            if not isinstance(stmt, (ast.For, ast.While)):
#|                continue
#|            if not any(isinstance(child, ast.Return) for child in ast.walk(stmt)):
#|                continue
#|            if any(isinstance(child, (ast.Yield, ast.YieldFrom, ast.FunctionDef, ast.AsyncFunctionDef)) for child in ast.walk(stmt)):
#|                continue
#|            chosen = _state_candidate(node, index, stmt, False)
#|            # A returning loop is refused by _state_candidate. Reuse its binding rules directly.
#|            later = _later_live_loads(node, index)
#|            state = sorted(name for name in (_assigned_names(stmt) & later) if name in (_assigned_before(node, index) | {arg.arg for arg in node.args.args}))
#|            args = {arg.arg for arg in list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs)}
#|            before = _assigned_before(node, index) | args
#|            if any(name not in before for name in state):
#|                continue
#|            params = sorted(name for name in (_loaded_names(stmt) | set(state)) if name in before)
#|            flag = f"_escher_flag_{node.lineno}_{index}"
#|            value = f"_escher_value_{node.lineno}_{index}"
#|            if flag in before or value in before:
#|                continue
#|            start = stmt.lineno - 1
#|            end = stmt.end_lineno
#|            block = lines[start:end]
#|            if not block:
#|                continue
#|            indent = _line_indent(block[0])
#|            helper_name = f"_escher_extract_{node.name}_{node.lineno}_{index}"
#|            packed = _PackLoopReturns(state).visit(ast.parse(textwrap.dedent("".join(block))).body[0])
#|            ast.fix_missing_locations(packed)
#|            helper_loop = ast.unparse(packed)
#|            helper = [f"\ndef {helper_name}({', '.join(params)}):\n"]
#|            for line in helper_loop.splitlines():
#|                helper.append(f"    {line}\n")
#|            finish = [ "False", "None"] + state
#|            helper.append(f"    return ({', '.join(finish)})\n")
#|            targets = [flag, value] + state
#|            call = (
#|                f"{indent}{', '.join(targets)} = {helper_name}({', '.join(params)})\n"
#|                f"{indent}if {flag}:\n"
#|                f"{indent}    return {value}\n"
#|            )
#|            new_lines = lines[:start] + [call] + lines[end:]
#|            candidate = "".join(_insert_helper(new_lines, helper))
#|            try:
#|                ast.parse(candidate)
#|            except SyntaxError:
#|                continue
#|            return candidate
#|    return None
#|
#|
#|class _PackLoopControl(ast.NodeTransformer):
#|    """Turn continue, break, and return that belong to one loop into a status tuple."""
#|
#|    def __init__(self, state: list[str]) -> None:
#|        self.state = state
#|        self.loop_depth = 0
#|
#|    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
#|        return node
#|
#|    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
#|        return node
#|
#|    def _status(self, action: str, value: ast.AST) -> ast.Return:
#|        elts = [ast.Constant(value=action), value] + [ast.Name(id=name, ctx=ast.Load()) for name in self.state]
#|        return ast.Return(value=ast.Tuple(elts=elts, ctx=ast.Load()))
#|
#|    def visit_For(self, node: ast.For) -> ast.AST:
#|        self.loop_depth += 1
#|        self.generic_visit(node)
#|        self.loop_depth -= 1
#|        return node
#|
#|    def visit_While(self, node: ast.While) -> ast.AST:
#|        self.loop_depth += 1
#|        self.generic_visit(node)
#|        self.loop_depth -= 1
#|        return node
#|
#|    def visit_Continue(self, node: ast.Continue) -> ast.AST:
#|        if self.loop_depth:
#|            return node
#|        return self._status("next", ast.Constant(value=None))
#|
#|    def visit_Break(self, node: ast.Break) -> ast.AST:
#|        if self.loop_depth:
#|            return node
#|        return self._status("break", ast.Constant(value=None))
#|
#|    def visit_Return(self, node: ast.Return) -> ast.AST:
#|        value = node.value if node.value is not None else ast.Constant(value=None)
#|        return self._status("return", value)
#|
#|
#|def _reads_before_assign(body: list[ast.stmt]) -> set[str]:
#|    """Names a loop body reads before that same iteration assigns them."""
#|    assigned: set[str] = set()
#|    incoming: set[str] = set()
#|
#|    def visit(node: ast.AST) -> None:
#|        if isinstance(node, ast.Name):
#|            if isinstance(node.ctx, ast.Load) and node.id not in assigned:
#|                incoming.add(node.id)
#|            elif isinstance(node.ctx, ast.Store):
#|                assigned.add(node.id)
#|            return
#|        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
#|            return
#|        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
#|            for generator in node.generators:
#|                visit(generator.iter)
#|            return
#|        for child in ast.iter_child_nodes(node):
#|            visit(child)
#|
#|    for stmt in body:
#|        visit(stmt)
#|    return incoming
#|
#|
#|def _extract_loop_body_source(source: str, split_at: int) -> str | None:
#|    """Move one for-loop body into a helper that reports continue, break, and return."""
#|    tree = ast.parse(source)
#|    lines = source.splitlines(keepends=True)
#|    best = None
#|    baseline = measure_source(source, split_at)
#|    before = quality({**baseline, "python_files": 1, "text_defects": 0}, True)
#|    for fn in _split_targets(tree):
#|        if _cyclo(fn) < split_at:
#|            continue
#|        args = {arg.arg for arg in list(fn.args.posonlyargs) + list(fn.args.args) + list(fn.args.kwonlyargs)}
#|        locals_ = _function_locals(fn) | args
#|        for index, stmt in enumerate(fn.body):
#|            if not isinstance(stmt, ast.For) or not isinstance(stmt.target, ast.Name):
#|                continue
#|            if any(isinstance(child, (ast.Yield, ast.YieldFrom, ast.FunctionDef, ast.AsyncFunctionDef)) for child in ast.walk(stmt)):
#|                continue
#|            if _cyclo(stmt) < 3:
#|                continue
#|            target = stmt.target.id
#|            assigned = _assigned_names(stmt)
#|            later = _later_live_loads(fn, index)
#|            incoming_reads = _reads_before_assign(stmt.body)
#|            before_names = _assigned_before(fn, index) | args | {target}
#|            if any(name not in before_names for name in incoming_reads if name in locals_):
#|                continue
#|            # Names read before this iteration assigns them, or read after the loop, must come back out.
#|            state = sorted(
#|                name for name in assigned
#|                if name != target and name in locals_ and (name in later or name in incoming_reads)
#|            )
#|            if any(name not in before_names and name not in incoming_reads for name in state):
#|                continue
#|            params = sorted(name for name in (incoming_reads | set(state) | {target}) if name in before_names or name == target)
#|            action = f"_escher_action_{fn.lineno}_{index}"
#|            value = f"_escher_value_{fn.lineno}_{index}"
#|            if action in locals_ or value in locals_:
#|                continue
#|            start = stmt.lineno - 1
#|            end = stmt.end_lineno
#|            block = lines[start:end]
#|            if not block:
#|                continue
#|            body_line = lines[stmt.body[0].lineno - 1]
#|            indent = _line_indent(body_line)
#|            helper_name = f"_escher_loop_{fn.name}_{stmt.lineno}"
#|            try:
#|                parsed_loop = ast.parse(textwrap.dedent("".join(block))).body[0]
#|            except SyntaxError:
#|                continue
#|            packer = _PackLoopControl(state)
#|            packed_body = []
#|            for item in parsed_loop.body:
#|                packed = packer.visit(item)
#|                ast.fix_missing_locations(packed)
#|                packed_body.append(packed)
#|            body_lines = []
#|            for item in packed_body:
#|                body_lines.extend(ast.unparse(item).splitlines())
#|            helper = [f"\ndef {helper_name}({', '.join(params)}):\n"]
#|            for line in body_lines:
#|                helper.append(f"    {line}\n")
#|            finish = ['"next"', "None"] + state
#|            helper.append(f"    return ({', '.join(finish)})\n")
#|            targets = [action, value] + state
#|            call_args = []
#|            for name in params:
#|                call_args.append(name)
#|            call = (
#|                f"{indent}{', '.join(targets)} = {helper_name}({', '.join(call_args)})\n"
#|                f"{indent}if {action} == \"return\":\n"
#|                f"{indent}    return {value}\n"
#|                f"{indent}if {action} == \"break\":\n"
#|                f"{indent}    break\n"
#|            )
#|            # Keep the original for-header and else, and replace only the body.
#|            header = lines[stmt.lineno - 1]
#|            new_loop = [header, call]
#|            if stmt.orelse:
#|                else_start = stmt.orelse[0].lineno - 1
#|                new_loop.append(f"{indent}else:\n")
#|                new_loop.extend(lines[else_start:stmt.end_lineno])
#|            candidate = "".join(_insert_helper(lines[: stmt.lineno - 1] + new_loop + lines[stmt.end_lineno :], helper))
#|            try:
#|                ast.parse(candidate)
#|            except SyntaxError:
#|                continue
#|            if not _helpers_are_bound(candidate):
#|                continue
#|            measured = measure_source(candidate, split_at)
#|            scored = quality({**measured, "python_files": 1, "text_defects": 0}, True)
#|            rank = (-scored, measured["high_complexity"], measured["max_cyclomatic"])
#|            if best is None or rank < best[0]:
#|                best = (rank, candidate, scored)
#|    if best is None:
#|        return None
#|    candidate = best[1]
#|    if best[2] >= before + 0.01:
#|        return candidate
#|    # The loop helper can stay above the threshold. Split it before scoring the rewrite.
#|    current = candidate
#|    for _ in range(6):
#|        nxt = _extract_inner_source(current, split_at, lookahead=False)
#|        if not nxt:
#|            break
#|        current = nxt
#|        measured = measure_source(current, split_at)
#|        if quality({**measured, "python_files": 1, "text_defects": 0}, True) >= before + 0.01:
#|            return current
#|    return None
#|
#|
#|def _split_targets(tree: ast.AST) -> list[ast.FunctionDef]:
#|    """Module-level functions and methods. Nested functions keep their closure."""
#|    found: list[ast.FunctionDef] = []
#|
#|    def visit(node: ast.AST, nested: bool) -> None:
#|        for child in ast.iter_child_nodes(node):
#|            if isinstance(child, ast.FunctionDef):
#|                if not nested:
#|                    found.append(child)
#|                visit(child, True)
#|            elif isinstance(child, ast.AsyncFunctionDef):
#|                visit(child, True)
#|            else:
#|                visit(child, nested)
#|
#|    visit(tree, False)
#|    found.sort(key=lambda fn: (-_cyclo(fn), fn.lineno))
#|    return found
#|
#|
#|def _stmt_has(stmt: ast.AST, kinds: tuple) -> bool:
#|    return any(isinstance(child, kinds) for child in ast.walk(stmt))
#|
#|
#|def _render_helper(name: str, params: list[str], block_lines: list[str], indent: str, trailer: str | None) -> list[str]:
#|    helper = [f"\ndef {name}({', '.join(params)}):\n"]
#|    for line in block_lines:
#|        helper.append("    " + line[len(indent):] if line.startswith(indent) else "    " + line)
#|    if helper and not helper[-1].endswith("\n"):
#|        helper[-1] += "\n"
#|    if trailer:
#|        helper.append(trailer)
#|    return helper
#|
#|
#|def _split_function_source(source: str, split_at: int) -> str | None:
#|    tree = ast.parse(source)
#|    lines = source.splitlines(keepends=True)
#|    for node in _split_targets(tree):
#|        original = _cyclo(node)
#|        if original < split_at or len(node.body) < 2:
#|            continue
#|        args = {arg.arg for arg in list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs)}
#|        best = None
#|        for cut in range(1, len(node.body)):
#|            candidate = _try_split_cut(source, lines, node, cut, split_at, original, args)
#|            if candidate is None:
#|                continue
#|            measured = measure_source(candidate, split_at)
#|            high = measured["high_complexity"]
#|            worst = measured["max_cyclomatic"]
#|            rank = (high, worst, -quality({**measured, "python_files": 1, "text_defects": 0}, True))
#|            if best is None or rank < best[0]:
#|                best = (rank, candidate)
#|        if best is not None:
#|            return best[1]
#|    return None
#|
#|
#|def _try_split_cut(source: str, lines: list[str], node: ast.FunctionDef, cut: int, split_at: int, original: int, args: set[str]) -> str | None:
#|    prefix = node.body[:cut]
#|    suffix = node.body[cut:]
#|    if any(_stmt_has(stmt, (ast.Break, ast.Continue, ast.Yield, ast.YieldFrom)) for stmt in prefix):
#|        return None
#|    start = prefix[0].lineno - 1
#|    end = prefix[-1].end_lineno
#|    block = lines[start:end]
#|    if not block:
#|        return None
#|    indent = _line_indent(block[0])
#|    returns = any(_stmt_has(stmt, (ast.Return,)) for stmt in prefix)
#|    live = set()
#|    for stmt in suffix:
#|        live |= _free_loads(stmt)
#|    assigned = set()
#|    needed = set()
#|    for stmt in prefix:
#|        assigned |= _assigned_names(stmt)
#|        needed |= _free_loads(stmt)
#|    state = sorted(assigned & live)
#|    # Only arguments are bound before the prefix. Locals assigned inside it are returned, not passed in.
#|    params = sorted(needed & args)
#|    if returns and any(name not in args for name in state):
#|        return None
#|    helper_name = f"_escher_split_{node.name}_{node.lineno}_{cut}"
#|    if returns:
#|        flag = f"_escher_flag_{node.lineno}_{cut}"
#|        value = f"_escher_value_{node.lineno}_{cut}"
#|        try:
#|            prefix_tree = ast.parse(textwrap.dedent("".join(block)))
#|        except SyntaxError:
#|            return None
#|        packed = _PackLoopReturns(state).visit(prefix_tree)
#|        ast.fix_missing_locations(packed)
#|        helper = [f"\ndef {helper_name}({', '.join(params)}):\n"]
#|        for line in ast.unparse(packed).splitlines():
#|            helper.append(f"    {line}\n")
#|        finish = ["False", "None"] + state
#|        helper.append(f"    return ({', '.join(finish)})\n")
#|        targets = [flag, value] + state
#|        call = (
#|            f"{indent}{', '.join(targets)} = {helper_name}({', '.join(params)})\n"
#|            f"{indent}if {flag}:\n"
#|            f"{indent}    return {value}\n"
#|        )
#|    else:
#|        trailer = None
#|        call_left = ""
#|        if len(state) == 1:
#|            trailer = f"    return {state[0]}\n"
#|            call_left = f"{state[0]} = "
#|        elif state:
#|            trailer = f"    return {', '.join(state)}\n"
#|            call_left = f"{', '.join(state)} = "
#|        helper = _render_helper(helper_name, params, block, indent, trailer)
#|        call = f"{indent}{call_left}{helper_name}({', '.join(params)})\n"
#|    candidate = "".join(_insert_helper(lines[:start] + [call] + lines[end:], helper))
#|    try:
#|        new_tree = ast.parse(candidate)
#|    except SyntaxError:
#|        return None
#|    pieces = [
#|        item for item in ast.walk(new_tree)
#|        if isinstance(item, ast.FunctionDef) and item.name in {node.name, helper_name}
#|    ]
#|    if len(pieces) < 2 or max(_cyclo(item) for item in pieces) >= original:
#|        return None
#|    return candidate
#|
#|
#|def _extract_tail_source(source: str, split_at: int) -> str | None:
#|    tree = ast.parse(source)
#|    lines = source.splitlines(keepends=True)
#|    best = None
#|    baseline_high = measure_source(source, split_at)["high_complexity"]
#|    for node in _split_targets(tree):
#|        if _cyclo(node) < split_at or len(node.body) < 3:
#|            continue
#|        args = {arg.arg for arg in list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs)}
#|        assigned = set(args)
#|        for cut in range(1, len(node.body)):
#|            assigned |= _assigned_names(node.body[cut - 1])
#|            prefix = node.body[:cut]
#|            suffix = node.body[cut:]
#|            if not any(_stmt_has(stmt, (ast.Return,)) for stmt in prefix):
#|                continue
#|            if any(_stmt_has(stmt, (ast.Break, ast.Continue, ast.Yield, ast.YieldFrom)) for stmt in suffix):
#|                continue
#|            start = suffix[0].lineno - 1
#|            end = suffix[-1].end_lineno
#|            block = lines[start:end]
#|            if not block:
#|                continue
#|            indent = _line_indent(block[0])
#|            needed = set()
#|            for stmt in suffix:
#|                needed |= _free_loads(stmt)
#|            params = sorted(name for name in needed if name in assigned)
#|            if any(name not in assigned and name not in args for name in needed if name in _function_locals(node)):
#|                continue
#|            helper_name = f"_escher_tail_{node.name}_{node.lineno}_{cut}"
#|            helper = _render_helper(helper_name, params, block, indent, None)
#|            if not any(isinstance(stmt, ast.Return) for stmt in suffix):
#|                helper.append("    return None\n")
#|            call = f"{indent}return {helper_name}({', '.join(params)})\n"
#|            candidate = "".join(_insert_helper(lines[:start] + [call] + lines[end:], helper))
#|            try:
#|                ast.parse(candidate)
#|            except SyntaxError:
#|                continue
#|            high = measure_source(candidate, split_at)["high_complexity"]
#|            worst = measure_source(candidate, split_at)["max_cyclomatic"]
#|            rank = (high, worst)
#|            if best is None or rank < best[0]:
#|                best = (rank, candidate)
#|    return None if best is None else best[1]
#|
#|
#|def _extract_inner_source(source: str, split_at: int, lookahead: bool = True) -> str | None:
#|    tree = ast.parse(source)
#|    lines = source.splitlines(keepends=True)
#|    found: list[tuple[tuple, str, float]] = []
#|    baseline = measure_source(source, split_at)
#|    before = quality({**baseline, "python_files": 1, "text_defects": 0}, True)
#|    for fn in _split_targets(tree):
#|        if _cyclo(fn) < split_at:
#|            continue
#|        locals_ = _function_locals(fn) | {arg.arg for arg in fn.args.args}
#|        nested_nodes = set()
#|        for child in ast.walk(fn):
#|            if isinstance(child, ast.FunctionDef) and child is not fn:
#|                nested_nodes.update(id(item) for item in ast.walk(child))
#|        for node in ast.walk(fn):
#|            if node is fn or not isinstance(node, ast.If) or id(node) in nested_nodes:
#|                continue
#|            if _cyclo(node) < 3:
#|                continue
#|            if any(isinstance(child, (ast.Break, ast.Continue, ast.Yield, ast.YieldFrom)) for child in ast.walk(node)):
#|                continue
#|            start = node.lineno - 1
#|            end = node.end_lineno
#|            block = lines[start:end]
#|            if not block:
#|                continue
#|            indent = _line_indent(block[0])
#|            returns = any(isinstance(child, ast.Return) for child in ast.walk(node))
#|            assigned = _assigned_names(node)
#|            later = set()
#|            for other in ast.walk(fn):
#|                if isinstance(other, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and other is not fn:
#|                    continue
#|                if isinstance(other, ast.stmt) and getattr(other, "lineno", 0) > (node.end_lineno or 0):
#|                    later |= _free_loads(other)
#|            state = sorted(assigned & later)
#|            unsafe_state = False
#|            if not returns:
#|                for name in state:
#|                    if node.orelse:
#|                        if not (_block_assigns(node.body, name) and _block_assigns(node.orelse, name)):
#|                            unsafe_state = True
#|                            break
#|                    elif not _block_assigns(node.body, name) and name not in _free_loads(node):
#|                        unsafe_state = True
#|                        break
#|            if unsafe_state:
#|                continue
#|            # A name the block may leave unchanged has to come in with its prior value.
#|            incoming = {name for name in state if not _definitely_assigned(node, name)}
#|            params = sorted((_free_loads(node) | incoming) & locals_)
#|            helper_name = f"_escher_inner_{fn.name}_{node.lineno}"
#|            if returns:
#|                flag = f"_escher_flag_{fn.lineno}_{node.lineno}"
#|                value = f"_escher_value_{fn.lineno}_{node.lineno}"
#|                try:
#|                    packed = _PackLoopReturns([]).visit(ast.parse(textwrap.dedent("".join(block))))
#|                except SyntaxError:
#|                    continue
#|                ast.fix_missing_locations(packed)
#|                helper = [f"\ndef {helper_name}({', '.join(params)}):\n"]
#|                for line in ast.unparse(packed).splitlines():
#|                    helper.append(f"    {line}\n")
#|                helper.append("    return (False, None)\n")
#|                call = (
#|                    f"{indent}{flag}, {value} = {helper_name}({', '.join(params)})\n"
#|                    f"{indent}if {flag}:\n"
#|                    f"{indent}    return {value}\n"
#|                )
#|            else:
#|                trailer = None
#|                call_left = ""
#|                if len(state) == 1:
#|                    trailer = f"    return {state[0]}\n"
#|                    call_left = f"{state[0]} = "
#|                elif state:
#|                    trailer = f"    return {', '.join(state)}\n"
#|                    call_left = f"{', '.join(state)} = "
#|                helper = _render_helper(helper_name, params, block, indent, trailer)
#|                call = f"{indent}{call_left}{helper_name}({', '.join(params)})\n"
#|            candidate = "".join(_insert_helper(lines[:start] + [call] + lines[end:], helper))
#|            try:
#|                ast.parse(candidate)
#|            except SyntaxError:
#|                continue
#|            measured = measure_source(candidate, split_at)
#|            scored = quality({**measured, "python_files": 1, "text_defects": 0}, True)
#|            new_fn = next((item for item in ast.walk(ast.parse(candidate)) if isinstance(item, ast.FunctionDef) and item.name == fn.name), None)
#|            if new_fn is None or _cyclo(new_fn) >= _cyclo(fn):
#|                continue
#|            # A single extract can leave a helper still at the threshold. The chain
#|            # keeps going and returns the rewrite only when file quality rises.
#|            rank = (-scored, measured["high_complexity"], measured["max_cyclomatic"])
#|            found.append((rank, candidate, scored))
#|    if not found:
#|        return None
#|    found.sort(key=lambda item: item[0])
#|    if found[0][2] >= before + 0.01 or not lookahead:
#|        return found[0][1]
#|    # Check the closest losing rewrites first, and stop at the first follow-up
#|    # that raises quality. Scanning every candidate made the harness time out.
#|    for _rank, candidate, _scored in found[:6]:
#|        nxt = _extract_inner_source(candidate, split_at, lookahead=False)
#|        if not nxt:
#|            continue
#|        measured = measure_source(nxt, split_at)
#|        scored = quality({**measured, "python_files": 1, "text_defects": 0}, True)
#|        if scored >= before + 0.01:
#|            return candidate
#|    return found[0][1]
#|
#|
#|def _chain_until_high_drops(source: str, split_at: int, rewriter) -> str | None:
#|    baseline = measure_source(source, split_at)["high_complexity"]
#|    current = source
#|    changed = False
#|    for _ in range(6):
#|        nxt = rewriter(current, split_at)
#|        if not nxt or nxt == current:
#|            break
#|        current = nxt
#|        changed = True
#|        measured = measure_source(current, split_at)
#|        if quality({**measured, "python_files": 1, "text_defects": 0}, True) >= quality({**measure_source(source, split_at), "python_files": 1, "text_defects": 0}, True) + 0.01:
#|            return current
#|    if not changed:
#|        return None
#|    measured = measure_source(current, split_at)
#|    if quality({**measured, "python_files": 1, "text_defects": 0}, True) >= quality({**measure_source(source, split_at), "python_files": 1, "text_defects": 0}, True) + 0.01:
#|        return current
#|    return None
#|
#|
#|def _module_bound_names(tree: ast.AST) -> set[str]:
#|    names = set(dir(__builtins__)) if not isinstance(__builtins__, dict) else set(__builtins__)
#|    names.update({"__name__", "__file__", "__doc__"})
#|    body = tree.body if isinstance(tree, ast.Module) else []
#|    for node in body:
#|        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
#|            names.add(node.name)
#|        elif isinstance(node, ast.Assign):
#|            for target in node.targets:
#|                if isinstance(target, ast.Name):
#|                    names.add(target.id)
#|        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
#|            names.add(node.target.id)
#|        elif isinstance(node, ast.Import):
#|            for alias in node.names:
#|                names.add(alias.asname or alias.name.split(".")[0])
#|        elif isinstance(node, ast.ImportFrom):
#|            for alias in node.names:
#|                if alias.name != "*":
#|                    names.add(alias.asname or alias.name)
#|    return names
#|
#|
#|def _helper_missing_names(fn: ast.AST, known: set[str]) -> set[str]:
#|    """Names a helper reads that are not parameters, locals, or module names.
#|
#|    A comprehension target is bound inside that comprehension, so a load of
#|    that target is not a missing helper argument.
#|    """
#|    params = {arg.arg for arg in list(fn.args.posonlyargs) + list(fn.args.args) + list(fn.args.kwonlyargs)}
#|    if fn.args.vararg:
#|        params.add(fn.args.vararg.arg)
#|    if fn.args.kwarg:
#|        params.add(fn.args.kwarg.arg)
#|    stored = _stored_outside_comprehensions(fn)
#|    missing: set[str] = set()
#|
#|    def collect(node: ast.AST, bound: set[str]) -> None:
#|        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node is not fn:
#|            return
#|        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
#|            inner = set(bound)
#|            for generator in node.generators:
#|                collect(generator.iter, inner)
#|                for target in ast.walk(generator.target):
#|                    if isinstance(target, ast.Name):
#|                        inner.add(target.id)
#|                for cond in generator.ifs:
#|                    collect(cond, inner)
#|            if isinstance(node, ast.DictComp):
#|                collect(node.key, inner)
#|                collect(node.value, inner)
#|            else:
#|                collect(node.elt, inner)
#|            return
#|        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id not in bound:
#|            missing.add(node.id)
#|        for child in ast.iter_child_nodes(node):
#|            collect(child, bound)
#|
#|    collect(fn, params | stored | known)
#|    return missing
#|
#|
#|def _helpers_are_bound(source: str) -> bool:
#|    """Reject a rewrite whose helper reads a name the call site never passed."""
#|    try:
#|        tree = ast.parse(source)
#|    except SyntaxError:
#|        return False
#|    known = _module_bound_names(tree)
#|    for node in ast.walk(tree):
#|        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
#|            continue
#|        if not node.name.startswith("_escher_"):
#|            continue
#|        if _helper_missing_names(node, known):
#|            return False
#|    return True
#|
#|
#|def apply_operator(name: str, source: str, split_at: int = 8) -> str | None:
#|    candidate = _apply_operator(name, source, split_at)
#|    if not candidate or candidate == source:
#|        return candidate
#|    try:
#|        ast.parse(source)
#|    except SyntaxError:
#|        return candidate
#|    if not _helpers_are_bound(candidate):
#|        return None
#|    return candidate
#|
#|
#|def _apply_operator(name: str, source: str, split_at: int = 8) -> str | None:
#|    if name == "mutable_default":
#|        return _mutable_default_source(source)
#|    if name == "bare_except":
#|        return _bare_except_source(source)
#|    if name == "unused_local":
#|        return _unused_local_source(source)
#|    if name == "none_compare":
#|        return _none_compare_source(source)
#|    if name == "split_complex":
#|        return _split_complex_source(source, split_at)
#|    if name == "extract_block":
#|        return _extract_block_source(source, split_at)
#|    if name == "extract_return":
#|        return _extract_return_source(source, split_at)
#|    if name == "extract_state":
#|        return _extract_state_source(source, split_at, False)
#|    if name == "extract_continue":
#|        return _extract_state_source(source, split_at, True)
#|    if name == "extract_loop_return":
#|        return _extract_loop_return_source(source, split_at)
#|    if name == "split_function":
#|        return _chain_until_high_drops(source, split_at, _split_function_source)
#|    if name == "extract_tail":
#|        return _chain_until_high_drops(source, split_at, _extract_tail_source)
#|    if name == "extract_inner":
#|        return _chain_until_high_drops(source, split_at, _extract_inner_source)
#|    if name == "extract_loop_body":
#|        return _extract_loop_body_source(source, split_at)
#|    if name == "unused_import":
#|        return _unused_import_source(source)
#|    if name == "text_clean":
#|        return text_clean(source)
#|    raise KeyError(name)
#|# ESCHER END operators.py
#|# ESCHER FILE policy.py
#|"""Ring 1 policy for the desk Escher program loop.
#|
#|The search reads this file. Meta-RSI may propose edits on a shadow copy.
#|The live file changes only through apply of a measured self-packet.
#|"""
#|from __future__ import annotations
#|
#|POLICY = {
#|    "policy_version": "escher-v1-program",
#|    "min_quality_gain": 0.01,
#|    "max_generations": 80,
#|    "barren_generations": 3,
#|    "wall_clock_s": 7200,
#|    "meta_rounds": 4,
#|    "meta_barren_rounds": 2,
#|    "max_files": 80,
#|    "max_file_bytes": 200_000,
#|    "complexity_split_at": 8,
#|    "operators": [
#|        "mutable_default",
#|        "bare_except",
#|        "unused_local",
#|        "none_compare",
#|        "split_complex",
#|        "extract_block",
#|        "extract_return",
#|        "extract_state",
#|        "extract_continue",
#|        "extract_loop_return",
#|        "split_function",
#|        "extract_tail",
#|        "extract_inner",
#|        "extract_loop_body",
#|        "unused_import",
#|        "text_clean",
#|    ],
#|    "harness_timeout_s": 180,
#|}
#|# ESCHER END policy.py
#|# ESCHER FILE run_lane.py
#|#!/usr/bin/env python3
#|"""Desk lane for the program loop.
#|
#|Stages a copy of the handed source, including the Escher folder itself,
#|and runs the search with Meta-RSI installed. Live files stay unchanged
#|until a tap. This lane does not stub meta and does not refuse a self-target.
#|
#|  python3 escher/run_lane.py run --source PATH
#|"""
#|from __future__ import annotations
#|
#|import argparse
#|import json
#|import shutil
#|import sys
#|from pathlib import Path
#|
#|HERE = Path(__file__).resolve().parent
#|sys.path.insert(0, str(HERE))
#|
#|from escher import cmd_run  # noqa: E402
#|
#|WORK = HERE / "runs" / "lane-work"
#|
#|
#|def stage(source: Path) -> Path:
#|    source = source.resolve()
#|    if not source.exists():
#|        raise SystemExit(f"missing source {source}")
#|    dest = WORK / source.name
#|    if dest.exists():
#|        if dest.is_dir():
#|            shutil.rmtree(dest)
#|        else:
#|            dest.unlink()
#|    dest.parent.mkdir(parents=True, exist_ok=True)
#|    if source.is_file():
#|        shutil.copy2(source, dest)
#|    else:
#|        shutil.copytree(
#|            source,
#|            dest,
#|            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "runs"),
#|        )
#|    return dest
#|
#|
#|def main(argv: list[str] | None = None) -> int:
#|    parser = argparse.ArgumentParser(description="Run the Escher program loop on a staged copy.")
#|    sub = parser.add_subparsers(dest="cmd", required=True)
#|    run_p = sub.add_parser("run")
#|    run_p.add_argument("--source", type=Path, required=True)
#|    args = parser.parse_args(argv)
#|    if args.cmd != "run":
#|        return 2
#|    staged = stage(args.source)
#|    print(json.dumps({
#|        "staged_copy": str(staged),
#|        "self_target": args.source.resolve() == HERE,
#|        "meta_installed": (HERE / "meta.py").is_file(),
#|        "live_files": "unchanged_until_tap",
#|    }))
#|    return cmd_run(staged)
#|
#|
#|if __name__ == "__main__":
#|    raise SystemExit(main())
#|# ESCHER END run_lane.py
#|# ESCHER FILE score.py
#|"""Program-quality score. Trading PnL is not a score."""
#|from __future__ import annotations
#|
#|import ast
#|from pathlib import Path
#|
#|
#|def cyclomatic(node: ast.AST) -> int:
#|    score = 1
#|    for child in ast.walk(node):
#|        if isinstance(child, (ast.If, ast.For, ast.While, ast.ExceptHandler, ast.With, ast.Assert)):
#|            score += 1
#|        elif isinstance(child, ast.BoolOp):
#|            score += max(0, len(child.values) - 1)
#|        elif isinstance(child, ast.comprehension):
#|            score += 1 + len(child.ifs)
#|    return score
#|
#|
#|def _mutable_default(default: ast.AST) -> bool:
#|    if isinstance(default, (ast.List, ast.Dict, ast.Set)):
#|        return True
#|    if isinstance(default, ast.Call) and isinstance(default.func, ast.Name):
#|        return default.func.id in {"list", "dict", "set"} and not default.args and not default.keywords
#|    return False
#|
#|
#|def measure_source(source: str, split_at: int) -> dict:
#|    tree = ast.parse(source)
#|    mutable = 0
#|    bare = 0
#|    unused = 0
#|    none_equals = 0
#|    unused_imports = _unused_imports(tree)
#|    high = 0
#|    total_cyclo = 0
#|    core_cyclo = 0
#|    functions = 0
#|    for node in ast.walk(tree):
#|        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
#|            functions += 1
#|            cyclo = cyclomatic(node)
#|            total_cyclo += cyclo
#|            core_cyclo += cyclo
#|            if cyclo >= split_at:
#|                high += 1
#|            defaults = list(node.args.defaults) + [d for d in node.args.kw_defaults if d is not None]
#|            mutable += sum(1 for default in defaults if _mutable_default(default))
#|            unused += _unused_locals(node)
#|        elif isinstance(node, ast.ExceptHandler) and node.type is None:
#|            bare += 1
#|        elif isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
#|            right = node.comparators[0]
#|            if isinstance(right, ast.Constant) and right.value is None and isinstance(node.ops[0], (ast.Eq, ast.NotEq)):
#|                none_equals += 1
#|    weaknesses = mutable + bare + unused + none_equals + unused_imports + high
#|    return {
#|        "mutable_defaults": mutable,
#|        "bare_excepts": bare,
#|        "unused_locals": unused,
#|        "none_equals": none_equals,
#|        "unused_imports": unused_imports,
#|        "high_complexity": high,
#|        "weaknesses": weaknesses,
#|        "cyclomatic": total_cyclo,
#|        "core_cyclomatic": core_cyclo,
#|        "max_cyclomatic": max(
#|            (
#|                cyclomatic(node)
#|                for node in ast.walk(tree)
#|                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
#|            ),
#|            default=0,
#|        ),
#|        "functions": functions,
#|        "text_defects": 0,
#|    }
#|
#|
#|def _unused_imports(tree: ast.AST) -> int:
#|    loaded = {
#|        node.id
#|        for node in ast.walk(tree)
#|        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
#|    }
#|    unused = 0
#|    body = tree.body if isinstance(tree, ast.Module) else []
#|    for node in body:
#|        if isinstance(node, ast.Import):
#|            for alias in node.names:
#|                name = alias.asname or alias.name.split(".")[0]
#|                if name not in loaded:
#|                    unused += 1
#|        elif isinstance(node, ast.ImportFrom):
#|            if node.module == "__future__":
#|                continue
#|            for alias in node.names:
#|                if alias.name == "*":
#|                    continue
#|                name = alias.asname or alias.name
#|                if name not in loaded:
#|                    unused += 1
#|    return unused
#|
#|
#|def _unused_locals(fn: ast.AST) -> int:
#|    assigned = []
#|    loaded = set()
#|    args = set()
#|    if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
#|        for arg in list(fn.args.args) + list(fn.args.kwonlyargs) + list(fn.args.posonlyargs):
#|            args.add(arg.arg)
#|        if fn.args.vararg:
#|            args.add(fn.args.vararg.arg)
#|        if fn.args.kwarg:
#|            args.add(fn.args.kwarg.arg)
#|    for node in ast.walk(fn):
#|        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
#|            loaded.add(node.id)
#|        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
#|            if isinstance(node.value, (ast.Constant, ast.Name)):
#|                assigned.append(node.targets[0].id)
#|    return sum(1 for name in assigned if name not in loaded and name not in args and not name.startswith("_"))
#|
#|
#|def measure_tree(root: Path, kind: str, split_at: int) -> dict:
#|    files = [root] if kind == "file" or root.is_file() else sorted(root.rglob("*.py"))
#|    totals = {
#|        "mutable_defaults": 0,
#|        "bare_excepts": 0,
#|        "unused_locals": 0,
#|        "none_equals": 0,
#|        "unused_imports": 0,
#|        "high_complexity": 0,
#|        "weaknesses": 0,
#|        "cyclomatic": 0,
#|        "core_cyclomatic": 0,
#|        "max_cyclomatic": 0,
#|        "max_cyclomatic_sum": 0,
#|        "functions": 0,
#|        "python_files": 0,
#|        "text_defects": 0,
#|    }
#|    for path in files:
#|        if path.suffix != ".py" or not path.is_file():
#|            continue
#|        rel_parts = () if kind == "file" or root.is_file() else path.relative_to(root).parts
#|        if "__pycache__" in rel_parts or "runs" in rel_parts:
#|            continue
#|        try:
#|            measured = measure_source(path.read_text(), split_at)
#|        except (SyntaxError, UnicodeDecodeError):
#|            continue
#|        totals["python_files"] += 1
#|        for key in measured:
#|            if key == "max_cyclomatic":
#|                totals[key] = max(totals[key], measured[key])
#|                totals["max_cyclomatic_sum"] += measured[key]
#|            else:
#|                totals[key] += measured[key]
#|    if kind != "file" and root.is_dir():
#|        for path in sorted(root.rglob("*")):
#|            if not path.is_file() or path.suffix == ".py":
#|                continue
#|            rel_parts = path.relative_to(root).parts
#|            if "__pycache__" in rel_parts or "runs" in rel_parts:
#|                continue
#|            try:
#|                text = path.read_text()
#|            except (UnicodeDecodeError, OSError):
#|                continue
#|            totals["text_defects"] += _text_defects(text)
#|    elif kind == "file" and root.suffix != ".py":
#|        try:
#|            totals["text_defects"] += _text_defects(root.read_text())
#|        except (UnicodeDecodeError, OSError):
#|            pass
#|    return totals
#|
#|
#|def _text_defects(text: str) -> int:
#|    defects = sum(1 for line in text.splitlines() if line.rstrip() != line)
#|    if text and not text.endswith("\n"):
#|        defects += 1
#|    return defects
#|
#|
#|def quality(measured: dict, harness_ok: bool) -> float:
#|    if not harness_ok:
#|        return 0.0
#|    return round(
#|        100.0
#|        - 8.0 * measured["weaknesses"]
#|        - 0.2 * measured.get("core_cyclomatic", measured["cyclomatic"])
#|        - 0.5 * measured.get("max_cyclomatic_sum", measured.get("max_cyclomatic", 0))
#|        - 2.0 * measured.get("text_defects", 0)
#|        - 0.01 * measured["python_files"],
#|        4,
#|    )
#|# ESCHER END score.py
#|# ESCHER FILE search.py
#|"""Search copies of a target, keep a measured improvement, revert the rest."""
#|from __future__ import annotations
#|
#|import ast
#|import difflib
#|import json
#|import shutil
#|import time
#|from pathlib import Path
#|
#|from harness import run_harness
#|from history import append_history, reverted_keys
#|import importlib.util
#|
#|from operators import apply_operator
#|from policy import POLICY
#|from score import cyclomatic, measure_source, measure_tree, quality
#|from snapshot import copy_tree_from_snapshot
#|from tcb import audit_source, new_forbidden, sha256_bytes
#|
#|ESCHER_ROOT = Path(__file__).resolve().parent
#|RING0_NAMES = {
#|    "escher.py",
#|    "tcb.py",
#|    "snapshot.py",
#|    "history.py",
#|    "operators.py",
#|    "score.py",
#|    "harness.py",
#|    "search.py",
#|    "meta.py",
#|    "manifest.json",
#|}
#|
#|
#|def _load_policy(policy: dict | None) -> dict:
#|    merged = dict(POLICY)
#|    if policy:
#|        merged.update(policy)
#|    return merged
#|
#|
#|def _python_files(target: Path, work: Path, kind: str, policy: dict) -> list[Path]:
#|    if kind == "file":
#|        return [work] if work.suffix == ".py" else []
#|    files = []
#|    for path in sorted(work.rglob("*.py")):
#|        rel_parts = path.relative_to(work).parts
#|        if "__pycache__" in rel_parts or "runs" in rel_parts:
#|            continue
#|        if path.stat().st_size > policy["max_file_bytes"]:
#|            continue
#|        files.append(path)
#|    return files
#|
#|
#|def _inventory(work: Path, kind: str) -> dict:
#|    if kind == "file":
#|        files = [work]
#|        root = work.parent
#|    else:
#|        files = [path for path in sorted(work.rglob("*")) if path.is_file()]
#|        root = work
#|    python_files = []
#|    other_files = []
#|    for path in files:
#|        rel = path.name if kind == "file" else path.relative_to(root).as_posix()
#|        if "runs" in Path(rel).parts or "__pycache__" in Path(rel).parts:
#|            continue
#|        if path.suffix == ".py":
#|            python_files.append(rel)
#|        else:
#|            other_files.append(rel)
#|    return {"python_files": python_files, "non_python_files": other_files}
#|
#|
#|def _search_files(target: Path, work: Path, kind: str, policy: dict) -> list[Path]:
#|    files = _python_files(target, work, kind, policy)
#|    if kind == "file":
#|        if work.suffix != ".py":
#|            files.append(work)
#|        return files
#|    for path in sorted(work.rglob("*")):
#|        if not path.is_file() or path.suffix == ".py":
#|            continue
#|        rel_parts = path.relative_to(work).parts
#|        if "__pycache__" in rel_parts or "runs" in rel_parts:
#|            continue
#|        if path.stat().st_size > policy["max_file_bytes"]:
#|            continue
#|        files.append(path)
#|    return files
#|
#|
#|def _load_module(path: Path, name: str):
#|    spec = importlib.util.spec_from_file_location(name, path)
#|    if spec is None or spec.loader is None:
#|        return None
#|    module = importlib.util.module_from_spec(spec)
#|    spec.loader.exec_module(module)
#|    return module
#|
#|
#|def _load_apply_path(op_path: Path):
#|    spec = importlib.util.spec_from_file_location("escher_shadow_operators", op_path)
#|    if spec is None or spec.loader is None:
#|        return apply_operator
#|    module = importlib.util.module_from_spec(spec)
#|    spec.loader.exec_module(module)
#|    return module.apply_operator
#|
#|
#|def _load_apply(work: Path, kind: str):
#|    root = work if kind == "folder" else work.parent
#|    op_path = root / "operators.py"
#|    if not (root / "search.py").is_file() or not op_path.is_file():
#|        return apply_operator
#|    spec = importlib.util.spec_from_file_location("escher_copy_operators", op_path)
#|    if spec is None or spec.loader is None:
#|        return apply_operator
#|    module = importlib.util.module_from_spec(spec)
#|    spec.loader.exec_module(module)
#|    return module.apply_operator
#|
#|
#|def refresh_copy_manifest(work: Path) -> None:
#|    man_path = work / "manifest.json" if work.is_dir() else None
#|    if man_path is None or not man_path.is_file():
#|        return
#|    man = json.loads(man_path.read_text())
#|    for entry in man.get("files", []):
#|        path = work / entry["path"]
#|        if not path.is_file():
#|            continue
#|        data = path.read_bytes()
#|        entry["bytes"] = len(data)
#|        entry["sha256"] = sha256_bytes(data)
#|    man_path.write_text(json.dumps(man, indent=2) + "\n")
#|
#|
#|def _write_diff(before: dict[str, bytes], after: dict[str, bytes]) -> tuple[str, str]:
#|    forward = []
#|    inverse = []
#|    names = sorted(set(before) | set(after))
#|    for name in names:
#|        old = before.get(name, b"").decode("utf-8", "replace").splitlines(keepends=True)
#|        new = after.get(name, b"").decode("utf-8", "replace").splitlines(keepends=True)
#|        forward.extend(difflib.unified_diff(old, new, fromfile=f"a/{name}", tofile=f"b/{name}"))
#|        inverse.extend(difflib.unified_diff(new, old, fromfile=f"b/{name}", tofile=f"a/{name}"))
#|    return "".join(forward), "".join(inverse)
#|
#|
#|def target_digest(snapshot_dir: Path) -> str:
#|    manifest = json.loads((snapshot_dir / "MANIFEST.json").read_text())
#|    blob = []
#|    for entry in manifest["files"]:
#|        blob.append(entry["path"].encode() + b"\0" + (snapshot_dir / entry["path"]).read_bytes())
#|    return sha256_bytes(b"".join(blob))
#|
#|
#|def _harness_view(harness: dict) -> dict:
#|    return {
#|        "kind": harness.get("harness_kind") or harness.get("kind"),
#|        "ok": harness.get("ok"),
#|        "detail": harness.get("detail"),
#|        "command": harness.get("command"),
#|        "exit_code": harness.get("exit_code"),
#|        "tests_ran": harness.get("tests_ran"),
#|        "fallback_from": harness.get("fallback_from"),
#|        "fallback_reason": harness.get("fallback_reason"),
#|    }
#|
#|
#|def _ring0_on_copy(target: Path, kind: str, work: Path) -> list[str]:
#|    """Ring 0 files present in the pointed item. They are searched on the copy."""
#|    if kind == "file":
#|        resolved = target.resolve()
#|        if resolved.parent == ESCHER_ROOT and resolved.name in RING0_NAMES:
#|            return [resolved.name]
#|        return []
#|    if target.resolve() != ESCHER_ROOT:
#|        return []
#|    return [name for name in sorted(RING0_NAMES) if (work / name).exists()]
#|
#|
#|KIND_OPERATORS = {
#|    "mutable_default": {"mutable_default"},
#|    "bare_except": {"bare_except"},
#|    "unused_local": {"unused_local"},
#|    "none_compare": {"none_compare"},
#|    "unused_import": {"unused_import"},
#|    "high_complexity": {"split_complex", "extract_block", "extract_return", "extract_state", "extract_continue", "extract_loop_return", "split_function", "extract_tail", "extract_inner", "extract_loop_body"},
#|    "text_defects": {"text_clean"},
#|}
#|
#|
#|def _is_bool_constant(node: ast.AST) -> bool:
#|    return isinstance(node, ast.Constant) and (node.value is True or node.value is False)
#|
#|
#|def _discover(files: list[Path], work: Path, kind: str, operators: list[str] | None = None) -> dict:
#|    """Scan every searched file for weakness kinds, including kinds with no operator yet."""
#|    counts = {
#|        "mutable_default": 0,
#|        "bare_except": 0,
#|        "unused_local": 0,
#|        "none_compare": 0,
#|        "unused_import": 0,
#|        "high_complexity": 0,
#|        "true_compare": 0,
#|        "text_defects": 0,
#|    }
#|    for path in files:
#|        try:
#|            source = path.read_text()
#|        except (UnicodeDecodeError, OSError):
#|            continue
#|        if path.suffix != ".py":
#|            counts["text_defects"] += sum(1 for line in source.splitlines() if line.rstrip() != line)
#|            continue
#|        try:
#|            tree = ast.parse(source)
#|        except SyntaxError:
#|            continue
#|        measured = measure_source(source, 8)
#|        counts["mutable_default"] += measured["mutable_defaults"]
#|        counts["bare_except"] += measured["bare_excepts"]
#|        counts["unused_local"] += measured["unused_locals"]
#|        counts["none_compare"] += measured["none_equals"]
#|        counts["unused_import"] += measured.get("unused_imports", 0)
#|        counts["high_complexity"] += measured["high_complexity"]
#|        for node in ast.walk(tree):
#|            if not isinstance(node, ast.Compare) or len(node.ops) != 1 or len(node.comparators) != 1:
#|                continue
#|            if not isinstance(node.ops[0], (ast.Eq, ast.NotEq)):
#|                continue
#|            if _is_bool_constant(node.left) or _is_bool_constant(node.comparators[0]):
#|                counts["true_compare"] += 1
#|    active = set(operators or [])
#|    counts["uncovered"] = sorted(
#|        name for name, count in counts.items()
#|        if isinstance(count, int) and count and not (KIND_OPERATORS.get(name, set()) & active)
#|    )
#|    return counts
#|
#|
#|def run_one_generation(
#|    target: Path,
#|    work: Path,
#|    kind: str,
#|    policy: dict,
#|    history_path: Path,
#|    digest: str,
#|    skipped: set,
#|    apply_fn,
#|    measure_fn,
#|    quality_fn,
#|    parent_quality: float,
#|    parent_measure: dict,
#|    parent_harness: dict,
#|    generation: int,
#|    runner_name: str,
#|) -> dict:
#|    """Search every file in the current copy once."""
#|    tried = 0
#|    kept = 0
#|    adopted = []
#|    search_mod = None
#|    files = _search_files(target, work, kind, policy)
#|    discovered = _discover(files, work, kind, policy.get("operators"))
#|    operators_for_run = list(policy["operators"])
#|    for kind_name in discovered.get("uncovered", []):
#|        for operator in sorted(KIND_OPERATORS.get(kind_name, set())):
#|            if operator not in operators_for_run:
#|                operators_for_run.append(operator)
#|    append_history(history_path, {
#|        "result": "generation",
#|        "generation": generation,
#|        "runner": runner_name,
#|        "files_searched": len(files),
#|        "discovered": discovered,
#|        "target_sha": digest,
#|    })
#|    for path in files:
#|        try:
#|            source = path.read_text()
#|        except (UnicodeDecodeError, OSError):
#|            continue
#|        operators = operators_for_run if path.suffix == ".py" else ["text_clean"]
#|        for operator in operators:
#|            rel = path.name if kind == "file" else path.relative_to(work).as_posix()
#|            path_key = f"{rel}:{operator}:{sha256_bytes(source.encode())}"
#|            if path_key in skipped:
#|                append_history(history_path, {
#|                    "path_key": path_key,
#|                    "file": rel,
#|                    "operator": operator,
#|                    "result": "skip_prior_revert",
#|                    "target_sha": digest,
#|                })
#|                continue
#|            try:
#|                candidate = apply_fn(operator, source, policy["complexity_split_at"])
#|            except Exception:
#|                candidate = None
#|            if candidate is None or candidate == source:
#|                continue
#|            tried += 1
#|            if path.suffix == ".py":
#|                audit = audit_source(candidate)
#|                forbidden = new_forbidden(source, candidate)
#|            else:
#|                audit = {"syntax_valid": True}
#|                forbidden = []
#|            if not audit["syntax_valid"] or forbidden:
#|                append_history(history_path, {
#|                    "path_key": path_key,
#|                    "file": rel,
#|                    "operator": operator,
#|                    "result": "revert",
#|                    "reason": "gate",
#|                    "forbidden": forbidden,
#|                    "target_sha": digest,
#|                })
#|                skipped.add(path_key)
#|                continue
#|            path.write_text(candidate)
#|            if kind == "folder":
#|                refresh_copy_manifest(work)
#|            harness = run_harness(target, work, kind, policy["harness_timeout_s"])
#|            measured = measure_fn(work, kind, policy["complexity_split_at"])
#|            scored = quality_fn(measured, harness["ok"])
#|            defect_fixed = measured["weaknesses"] < parent_measure["weaknesses"]
#|            hash_ok = True
#|            if (
#|                harness.get("harness_kind") == "auto_characterization"
#|                and parent_harness.get("harness_kind") == "auto_characterization"
#|                and not defect_fixed
#|            ):
#|                hash_ok = harness.get("hash") == parent_harness.get("hash")
#|            improved = (
#|                harness["ok"]
#|                and hash_ok
#|                and scored >= parent_quality + policy["min_quality_gain"]
#|            )
#|            if improved:
#|                kept += 1
#|                parent_quality = scored
#|                parent_measure = measured
#|                parent_harness = harness
#|                append_history(history_path, {
#|                    "path_key": path_key,
#|                    "file": rel,
#|                    "operator": operator,
#|                    "result": "keep",
#|                    "quality": scored,
#|                    "weaknesses": measured["weaknesses"],
#|                    "target_sha": digest,
#|                })
#|                source = candidate
#|                if kind == "folder":
#|                    refresh_copy_manifest(work)
#|                    apply_fn = _load_apply(work, kind)
#|                    if rel == "score.py":
#|                        score_mod = _load_module(work / "score.py", "escher_copy_score")
#|                        if score_mod is not None:
#|                            measure_fn = score_mod.measure_tree
#|                            quality_fn = score_mod.quality
#|                            adopted.append("score.py")
#|                    if rel == "search.py":
#|                        search_mod = _load_module(work / "search.py", "escher_copy_search")
#|                        if search_mod is not None and hasattr(search_mod, "run_one_generation"):
#|                            adopted.append("search.py")
#|                    if rel in {"operators.py", "score.py", "search.py"}:
#|                        skipped.clear()
#|            else:
#|                path.write_text(source)
#|                if kind == "folder":
#|                    refresh_copy_manifest(work)
#|                append_history(history_path, {
#|                    "path_key": path_key,
#|                    "file": rel,
#|                    "operator": operator,
#|                    "result": "revert",
#|                    "reason": "no_improvement" if harness["ok"] else "harness",
#|                    "quality": scored,
#|                    "harness_detail": harness.get("detail"),
#|                    "target_sha": digest,
#|                })
#|                skipped.add(path_key)
#|    return {
#|        "tried": tried,
#|        "kept": kept,
#|        "parent_quality": parent_quality,
#|        "parent_measure": parent_measure,
#|        "parent_harness": parent_harness,
#|        "apply_fn": apply_fn,
#|        "measure_fn": measure_fn,
#|        "quality_fn": quality_fn,
#|        "adopted": adopted,
#|        "search_mod": search_mod,
#|    }
#|
#|
#|def _still_open(best: Path, kind: str, policy: dict) -> dict:
#|    """Name weakness kinds and complex functions the current operators cannot rewrite."""
#|    files = _search_files(best, best, kind, policy)
#|    discovered = _discover(files, best, kind, policy.get("operators"))
#|    functions = []
#|    operators = list(policy.get("operators") or [])
#|    split_at = int(policy.get("complexity_split_at", 8))
#|    for path in files:
#|        if path.suffix != ".py":
#|            continue
#|        try:
#|            source = path.read_text()
#|            tree = ast.parse(source)
#|        except (OSError, UnicodeDecodeError, SyntaxError):
#|            continue
#|        measured = measure_source(source, split_at)
#|        if measured["high_complexity"] <= 0:
#|            continue
#|        rel = path.name if kind == "file" else path.relative_to(best).as_posix()
#|        for node in ast.walk(tree):
#|            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
#|                cyclo = cyclomatic(node)
#|                if cyclo >= split_at:
#|                    functions.append({"file": rel, "function": node.name, "cyclomatic": cyclo})
#|    return {
#|        "kinds": list(discovered.get("uncovered") or []),
#|        "functions": functions,
#|        "discovered": discovered,
#|    }
#|
#|
#|def search(run_dir: Path, target: Path, kind: str, policy: dict | None = None) -> dict:
#|    policy = _load_policy(policy)
#|    snapshot_dir = run_dir / "snapshot"
#|    work = run_dir / "work" / (target.name if kind == "file" else "tree")
#|    history_path = run_dir / "history.jsonl"
#|    history_path.write_text("")
#|    copy_tree_from_snapshot(snapshot_dir, work, kind, target.name)
#|    digest = target_digest(snapshot_dir)
#|    skipped = reverted_keys(digest)
#|
#|    baseline_harness = run_harness(target, work, kind, policy["harness_timeout_s"])
#|    baseline_measure = measure_tree(work, kind, policy["complexity_split_at"])
#|    baseline_quality = quality(baseline_measure, baseline_harness["ok"])
#|    parent_quality = baseline_quality
#|    parent_measure = baseline_measure
#|    parent_harness = baseline_harness
#|
#|    apply_fn = apply_operator
#|    measure_fn = measure_tree
#|    quality_fn = quality
#|    operators_file = policy.get("operators_file")
#|    if operators_file:
#|        apply_fn = _load_apply_path(Path(operators_file))
#|    adopted = []
#|    kept = 0
#|    tried = 0
#|    barren = 0
#|    generations_run = 0
#|    stop_reason = "generation_cap"
#|    started = time.monotonic()
#|    generation_runner = run_one_generation
#|    runner_name = "live_search"
#|    for _generation in range(policy["max_generations"]):
#|        if time.monotonic() - started >= policy["wall_clock_s"]:
#|            stop_reason = "wall_clock"
#|            break
#|        generations_run += 1
#|        step = generation_runner(
#|            target, work, kind, policy, history_path, digest, skipped,
#|            apply_fn, measure_fn, quality_fn, parent_quality, parent_measure, parent_harness,
#|            generations_run, runner_name,
#|        )
#|        tried += step["tried"]
#|        kept += step["kept"]
#|        parent_quality = step["parent_quality"]
#|        parent_measure = step["parent_measure"]
#|        parent_harness = step["parent_harness"]
#|        apply_fn = step["apply_fn"]
#|        measure_fn = step["measure_fn"]
#|        quality_fn = step["quality_fn"]
#|        adopted.extend(step["adopted"])
#|        if step.get("search_mod") is not None and hasattr(step["search_mod"], "run_one_generation"):
#|            generation_runner = step["search_mod"].run_one_generation
#|            runner_name = "copy_search"
#|            skipped.clear()
#|        if step["kept"]:
#|            barren = 0
#|        else:
#|            barren += 1
#|            if barren >= policy["barren_generations"]:
#|                stop_reason = "barren"
#|                break
#|    best = run_dir / "best"
#|    if best.exists():
#|        shutil.rmtree(best)
#|    if kind == "file":
#|        best.mkdir(parents=True, exist_ok=True)
#|        shutil.copy2(work, best / target.name)
#|    else:
#|        shutil.copytree(
#|            work,
#|            best,
#|            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "runs"),
#|        )
#|
#|    manifest = json.loads((snapshot_dir / "MANIFEST.json").read_text())
#|    before = {
#|        entry["path"]: (snapshot_dir / entry["path"]).read_bytes()
#|        for entry in manifest["files"]
#|    }
#|    if kind == "file":
#|        after = {target.name: (best / target.name).read_bytes()}
#|    else:
#|        after = {
#|            path.relative_to(best).as_posix(): path.read_bytes()
#|            for path in best.rglob("*")
#|            if (
#|                path.is_file()
#|                and "__pycache__" not in path.relative_to(best).parts
#|                and "runs" not in path.relative_to(best).parts
#|            )
#|        }
#|    changed = before != after
#|    forward, inverse = _write_diff(before, after)
#|    still_open = _still_open(best, kind, policy)
#|    result = {
#|        "target": str(target.resolve()),
#|        "kind": kind,
#|        "tried": tried,
#|        "kept": kept,
#|        "quality_before": baseline_quality,
#|        "quality_after": parent_quality,
#|        "weaknesses_before": baseline_measure["weaknesses"],
#|        "weaknesses_after": parent_measure["weaknesses"],
#|        "harness_kind": baseline_harness.get("harness_kind"),
#|        "harness": _harness_view(baseline_harness),
#|        "harness_after": _harness_view(parent_harness),
#|        "ring0_on_copy": _ring0_on_copy(target, kind, work if kind == "folder" else work.parent),
#|        "inventory": _inventory(work, kind),
#|        "generations_run": generations_run,
#|        "stop_reason": stop_reason,
#|        "adopted_from_copy": adopted,
#|        "changed": changed,
#|        "reverted": not changed,
#|        "still_open": still_open,
#|        "search_finished": not still_open["kinds"] and not still_open["functions"],
#|    }
#|    (run_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
#|    if changed and parent_quality > baseline_quality:
#|        packet = {
#|            "audit_status": "PENDING_DESK_AUDIT_AND_HUMAN_TAP",
#|            "applied": False,
#|            "target": str(target.resolve()),
#|            "kind": kind,
#|            "quality_before": baseline_quality,
#|            "quality_after": parent_quality,
#|            "harness_kind": parent_harness.get("harness_kind"),
#|            "forward_diff": forward,
#|            "inverse_diff": inverse,
#|            "requires_human_tap": True,
#|        }
#|        (run_dir / "packet.json").write_text(json.dumps(packet, indent=2) + "\n")
#|        result["packet"] = "PENDING_DESK_AUDIT_AND_HUMAN_TAP"
#|    else:
#|        (run_dir / "REVERTED.txt").write_text(
#|            "No measurable program improvement. Target bytes were left unchanged.\n"
#|        )
#|        result["packet"] = None
#|    return result
#|# ESCHER END search.py
#|# ESCHER FILE snapshot.py
#|"""Copy a handed target and restore those bytes later."""
#|from __future__ import annotations
#|
#|import json
#|import shutil
#|from pathlib import Path
#|
#|SKIP_DIR_NAMES = {
#|    ".git",
#|    "node_modules",
#|    "dist",
#|    "frontend-dist",
#|    "__pycache__",
#|    ".venv",
#|    "venv",
#|    ".next",
#|    "runs",
#|}
#|
#|
#|def iter_files(target: Path) -> list[Path]:
#|    target = target.resolve()
#|    if target.is_file():
#|        return [target]
#|    files = []
#|    for path in sorted(target.rglob("*")):
#|        if not path.is_file():
#|            continue
#|        if any(part in SKIP_DIR_NAMES for part in path.relative_to(target).parts):
#|            continue
#|        files.append(path)
#|    return files
#|
#|
#|def rel_key(target: Path, path: Path) -> str:
#|    target = target.resolve()
#|    path = path.resolve()
#|    if target.is_file():
#|        return target.name
#|    return path.relative_to(target).as_posix()
#|
#|
#|def write_snapshot(target: Path, snapshot_dir: Path) -> dict:
#|    target = target.resolve()
#|    snapshot_dir.mkdir(parents=True, exist_ok=True)
#|    entries = []
#|    for path in iter_files(target):
#|        key = rel_key(target, path)
#|        dest = snapshot_dir / key
#|        dest.parent.mkdir(parents=True, exist_ok=True)
#|        shutil.copy2(path, dest)
#|        entries.append({"path": key, "bytes": path.stat().st_size})
#|    manifest = {
#|        "target": str(target),
#|        "kind": "file" if target.is_file() else "folder",
#|        "files": entries,
#|    }
#|    (snapshot_dir / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
#|    return manifest
#|
#|
#|def copy_tree_from_snapshot(snapshot_dir: Path, dest_root: Path, kind: str, target_name: str) -> None:
#|    if dest_root.exists():
#|        if dest_root.is_file():
#|            dest_root.unlink()
#|        else:
#|            shutil.rmtree(dest_root)
#|    manifest = json.loads((snapshot_dir / "MANIFEST.json").read_text())
#|    if kind == "file":
#|        dest_root.parent.mkdir(parents=True, exist_ok=True)
#|        shutil.copy2(snapshot_dir / target_name, dest_root)
#|        return
#|    dest_root.mkdir(parents=True, exist_ok=True)
#|    for entry in manifest["files"]:
#|        src = snapshot_dir / entry["path"]
#|        dst = dest_root / entry["path"]
#|        dst.parent.mkdir(parents=True, exist_ok=True)
#|        shutil.copy2(src, dst)
#|
#|
#|def restore_snapshot(snapshot_dir: Path, target: Path) -> None:
#|    target = target.resolve()
#|    manifest = json.loads((snapshot_dir / "MANIFEST.json").read_text())
#|    if manifest["kind"] == "file":
#|        shutil.copy2(snapshot_dir / target.name, target)
#|        return
#|    for entry in manifest["files"]:
#|        src = snapshot_dir / entry["path"]
#|        dst = target / entry["path"]
#|        dst.parent.mkdir(parents=True, exist_ok=True)
#|        shutil.copy2(src, dst)
#|
#|
#|def tree_bytes(root: Path, kind: str) -> dict[str, bytes]:
#|    root = root.resolve()
#|    if kind == "file" or root.is_file():
#|        return {root.name: root.read_bytes()}
#|    out = {}
#|    for path in iter_files(root):
#|        out[path.relative_to(root).as_posix()] = path.read_bytes()
#|    return out
#|# ESCHER END snapshot.py
#|# ESCHER FILE tcb.py
#|"""Ring 0 checks for the desk Escher loop.
#|
#|Verifies the manifest, and rejects candidate Python that adds eval, exec,
#|subprocess, or network imports. This module is not edited by the loop.
#|"""
#|from __future__ import annotations
#|
#|import ast
#|import hashlib
#|import json
#|from pathlib import Path
#|
#|HERE = Path(__file__).resolve().parent
#|MANIFEST = HERE / "manifest.json"
#|
#|FORBIDDEN_IMPORTS = {
#|    "subprocess",
#|    "socket",
#|    "urllib",
#|    "http",
#|    "requests",
#|    "importlib",
#|    "ctypes",
#|}
#|FORBIDDEN_CALLS = {"eval", "exec", "__import__", "compile"}
#|
#|
#|def sha256_bytes(data: bytes) -> str:
#|    return hashlib.sha256(data).hexdigest()
#|
#|
#|def sha256_file(path: Path) -> str:
#|    return sha256_bytes(path.read_bytes())
#|
#|
#|def verify_manifest() -> dict:
#|    man = json.loads(MANIFEST.read_text())
#|    bad = []
#|    for entry in man["files"]:
#|        path = HERE / entry["path"]
#|        if not path.is_file():
#|            bad.append({"path": entry["path"], "error": "missing"})
#|            continue
#|        data = path.read_bytes()
#|        digest = sha256_bytes(data)
#|        if digest != entry["sha256"] or len(data) != entry["bytes"]:
#|            bad.append({
#|                "path": entry["path"],
#|                "error": "mismatch",
#|                "sha256": digest,
#|                "bytes": len(data),
#|            })
#|    return {"ok": not bad, "checked": len(man["files"]), "bad": bad}
#|
#|
#|def audit_source(source: str) -> dict:
#|    """Return an AST audit. syntax_valid is false when the source does not parse."""
#|    try:
#|        tree = ast.parse(source)
#|    except SyntaxError as exc:
#|        return {
#|            "syntax_valid": False,
#|            "candidate_valid": False,
#|            "forbidden": [f"syntax:{exc.msg}"],
#|        }
#|    forbidden = []
#|    for node in ast.walk(tree):
#|        if isinstance(node, ast.Import):
#|            for alias in node.names:
#|                root = alias.name.split(".")[0]
#|                if root in FORBIDDEN_IMPORTS:
#|                    forbidden.append(f"import:{alias.name}")
#|        elif isinstance(node, ast.ImportFrom):
#|            root = (node.module or "").split(".")[0]
#|            if root in FORBIDDEN_IMPORTS:
#|                forbidden.append(f"import:{node.module}")
#|        elif isinstance(node, ast.Call):
#|            func = node.func
#|            name = func.id if isinstance(func, ast.Name) else (
#|                func.attr if isinstance(func, ast.Attribute) else ""
#|            )
#|            if name in FORBIDDEN_CALLS:
#|                forbidden.append(f"call:{name}")
#|    return {
#|        "syntax_valid": True,
#|        "candidate_valid": not forbidden,
#|        "forbidden": forbidden,
#|    }
#|
#|
#|def new_forbidden(before: str, after: str) -> list[str]:
#|    old = set(audit_source(before)["forbidden"])
#|    new = set(audit_source(after)["forbidden"])
#|    return sorted(new - old)
#|# ESCHER END tcb.py
#|# ESCHER FILE tests/fixtures/already_clear.py
#|def add(left, right):
#|    total = left + right
#|    return total
#|# ESCHER END tests/fixtures/already_clear.py
#|# ESCHER FILE tests/fixtures/mutable_default.py
#|def collect(item, bucket=[]):
#|    bucket.append(item)
#|    return list(bucket)
#|# ESCHER END tests/fixtures/mutable_default.py
#|# ESCHER FILE tests/fixtures/notes.ts
#|export const note = "leave this TypeScript file unchanged";
#|# ESCHER END tests/fixtures/notes.ts
#|# ESCHER FILE tests/test_escher.py
#|"""Fixture tests for the desk Escher program loop."""
#|from __future__ import annotations
#|
#|import json
#|import shutil
#|import subprocess
#|import sys
#|import tempfile
#|import unittest
#|from pathlib import Path
#|
#|ESCHER = Path(__file__).resolve().parents[1]
#|REPO = ESCHER.parent
#|FIXTURES = Path(__file__).resolve().parent / "fixtures"
#|CLI = ESCHER / "escher.py"
#|
#|
#|def run_cli(*args: str) -> subprocess.CompletedProcess:
#|    return subprocess.run(
#|        [sys.executable, str(CLI), *args],
#|        cwd=str(REPO),
#|        capture_output=True,
#|        text=True,
#|        timeout=180,
#|    )
#|
#|
#|class EscherLoopTests(unittest.TestCase):
#|    def setUp(self) -> None:
#|        self.tmp = Path(tempfile.mkdtemp(prefix="escher-fixture-"))
#|
#|    def tearDown(self) -> None:
#|        shutil.rmtree(self.tmp, ignore_errors=True)
#|
#|    def _copy(self, name: str) -> Path:
#|        dest = self.tmp / name
#|        shutil.copy2(FIXTURES / name, dest)
#|        return dest
#|
#|    def test_mutable_default_is_found_and_history_records_the_path(self) -> None:
#|        target = self._copy("mutable_default.py")
#|        before = target.read_bytes()
#|        proc = run_cli("run", "--target", str(target))
#|        self.assertEqual(proc.returncode, 0, proc.stderr)
#|        result = json.loads(proc.stdout.split("Winner written")[0])
#|        self.assertFalse(result["reverted"])
#|        self.assertGreater(result["quality_after"], result["quality_before"])
#|        self.assertEqual(target.read_bytes(), before)
#|        run_dir = ESCHER / "runs" / result["run_id"]
#|        history = (run_dir / "history.jsonl").read_text()
#|        self.assertIn("mutable_default", history)
#|        self.assertIn('"result": "keep"', history)
#|        best = (run_dir / "best" / "mutable_default.py").read_text()
#|        self.assertIn("bucket=None", best)
#|        self.assertNotIn("bucket=[]", best)
#|        self.assertIn("return list(bucket)", best)
#|        packet = json.loads((run_dir / "packet.json").read_text())
#|        self.assertEqual(packet["audit_status"], "PENDING_DESK_AUDIT_AND_HUMAN_TAP")
#|        self.assertFalse(packet["applied"])
#|
#|    def test_clear_file_reverts_and_leaves_target_bytes(self) -> None:
#|        target = self._copy("already_clear.py")
#|        before = target.read_bytes()
#|        proc = run_cli("run", "--target", str(target))
#|        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
#|        self.assertIn("left unchanged", proc.stdout)
#|        self.assertEqual(target.read_bytes(), before)
#|        result_line = proc.stdout.split("No measurable")[0]
#|        result = json.loads(result_line)
#|        self.assertTrue(result["reverted"])
#|        run_dir = ESCHER / "runs" / result["run_id"]
#|        self.assertFalse((run_dir / "packet.json").exists())
#|        history = (run_dir / "history.jsonl").read_text()
#|        self.assertIn('"files_searched"', history)
#|        self.assertNotIn('"result": "keep"', history)
#|
#|    def test_non_python_file_is_left_unchanged(self) -> None:
#|        target = self._copy("notes.ts")
#|        before = target.read_bytes()
#|        proc = run_cli("run", "--target", str(target))
#|        self.assertEqual(proc.returncode, 0, proc.stderr)
#|        self.assertEqual(target.read_bytes(), before)
#|        self.assertIn("Non-Python target searched for a measured text improvement.", proc.stdout)
#|
#|    def test_revert_after_apply_restores_snapshot(self) -> None:
#|        target = self._copy("mutable_default.py")
#|        before = target.read_bytes()
#|        proc = run_cli("run", "--target", str(target))
#|        self.assertEqual(proc.returncode, 0, proc.stderr)
#|        result = json.loads(proc.stdout.split("Winner written")[0])
#|        applied = run_cli("apply", "--run", result["run_id"])
#|        self.assertEqual(applied.returncode, 0, applied.stderr)
#|        self.assertNotEqual(target.read_bytes(), before)
#|        self.assertIn("bucket=None", target.read_text())
#|        reverted = run_cli("revert", "--run", result["run_id"])
#|        self.assertEqual(reverted.returncode, 0, reverted.stderr)
#|        self.assertEqual(target.read_bytes(), before)
#|
#|    def test_ring0_verify_passes(self) -> None:
#|        proc = run_cli("verify")
#|        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
#|        report = json.loads(proc.stdout)
#|        self.assertTrue(report["ok"])
#|
#|    def test_folder_discovers_tests_inside_a_tests_directory(self) -> None:
#|        target = self.tmp / "pkg"
#|        tests = target / "tests"
#|        tests.mkdir(parents=True)
#|        (target / "collect.py").write_text(
#|            "def collect(item, bucket=[]):\n"
#|            "    bucket.append(item)\n"
#|            "    return list(bucket)\n"
#|        )
#|        (tests / "test_collect.py").write_text(
#|            "import sys\n"
#|            "import unittest\n"
#|            "from pathlib import Path\n"
#|            "sys.path.insert(0, str(Path(__file__).resolve().parents[1]))\n"
#|            "import collect\n"
#|            "class TestCollect(unittest.TestCase):\n"
#|            "    def test_explicit_bucket(self):\n"
#|            "        self.assertEqual(collect.collect('a', []), ['a'])\n"
#|        )
#|        before = (target / "collect.py").read_bytes()
#|        proc = run_cli("run", "--target", str(target))
#|        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
#|        result = json.loads(proc.stdout.split("Winner written")[0])
#|        self.assertEqual(result["harness_kind"], "tests")
#|        self.assertTrue(result["harness"]["ok"])
#|        self.assertGreaterEqual(result["harness"]["tests_ran"], 1)
#|        self.assertGreater(result["quality_before"], 0.0)
#|        self.assertFalse(result["reverted"])
#|        self.assertEqual((target / "collect.py").read_bytes(), before)
#|        best = ESCHER / "runs" / result["run_id"] / "best" / "collect.py"
#|        self.assertIn("bucket=None", best.read_text())
#|
#|    def test_zero_collected_tests_fall_back_to_characterization(self) -> None:
#|        target = self.tmp / "emptytests"
#|        tests = target / "tests"
#|        tests.mkdir(parents=True)
#|        (target / "add.py").write_text("def add(left, right):\n    return left + right\n")
#|        (tests / "test_nothing.py").write_text("VALUE = 1\n")
#|        proc = run_cli("run", "--target", str(target))
#|        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
#|        result = json.loads(proc.stdout.split("No measurable")[0])
#|        self.assertTrue(result["reverted"])
#|        self.assertEqual(result["harness_kind"], "auto_characterization")
#|        self.assertEqual(result["harness"]["fallback_from"], "tests")
#|        self.assertEqual(result["harness"]["tests_ran"], 0)
#|        self.assertIn("NO TESTS RAN", result["harness"]["fallback_reason"])
#|        self.assertGreater(result["quality_before"], 0.0)
#|
#|    def test_loop_keeps_searching_after_a_keep(self) -> None:
#|        target = self._copy("mutable_default.py")
#|        target.write_text(
#|            "def collect(item, bucket=[]):\n"
#|            "    bucket.append(item)\n"
#|            "    return list(bucket)\n"
#|            "\n"
#|            "def same(value):\n"
#|            "    return value == None\n"
#|        )
#|        proc = run_cli("run", "--target", str(target))
#|        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
#|        result = json.loads(proc.stdout.split("Winner written")[0])
#|        self.assertGreaterEqual(result["kept"], 2)
#|        self.assertGreaterEqual(result["generations_run"], 2)
#|        self.assertIn(result["stop_reason"], {"barren", "generation_cap", "wall_clock"})
#|        history = (ESCHER / "runs" / result["run_id"] / "history.jsonl").read_text()
#|        self.assertIn('"files_searched"', history)
#|        best = (ESCHER / "runs" / result["run_id"] / "best" / "mutable_default.py").read_text()
#|        self.assertIn("bucket=None", best)
#|        self.assertIn("value is None", best)
#|        self.assertIn("bucket=[]", target.read_text())
#|
#|    def test_discovery_counts_bool_compares_and_leaves_integers_alone(self) -> None:
#|        sys.path.insert(0, str(ESCHER))
#|        from search import _discover
#|        target = self.tmp / "scan"
#|        target.mkdir()
#|        (target / "flags.py").write_text(
#|            "def ready(flag):\n"
#|            "    return flag == True\n"
#|            "\n"
#|            "def zero(count):\n"
#|            "    return count == 0\n"
#|        )
#|        found = _discover([target / "flags.py"], target, "folder", ["extract_block"])
#|        self.assertEqual(found["true_compare"], 1)
#|        self.assertIn("true_compare", found["uncovered"])
#|        self.assertIn("high_complexity", found)
#|
#|    def test_extract_keeps_a_script_runnable_and_can_split_a_method(self) -> None:
#|        target = self.tmp / "scripted"
#|        tests = target / "tests"
#|        tests.mkdir(parents=True)
#|        (target / "scripted.py").write_text(
#|            "class Worker:\n"
#|            "    def decide(self, a, b, c, d, e, out):\n"
#|            "        if a:\n"
#|            "            if b:\n"
#|            "                out.append(1)\n"
#|            "        if c:\n"
#|            "            out.append(2)\n"
#|            "        if d:\n"
#|            "            out.append(3)\n"
#|            "        if e:\n"
#|            "            out.append(4)\n"
#|            "        if a and c:\n"
#|            "            out.append(5)\n"
#|            "        return out\n"
#|            "\n"
#|            "def main():\n"
#|            "    print(Worker().decide(True, True, True, True, True, []))\n"
#|            "\n"
#|            "if __name__ == \"__main__\":\n"
#|            "    main()\n"
#|        )
#|        (tests / "test_scripted.py").write_text(
#|            "import sys\n"
#|            "import unittest\n"
#|            "from pathlib import Path\n"
#|            "sys.path.insert(0, str(Path(__file__).resolve().parents[1]))\n"
#|            "import scripted\n"
#|            "class TestScripted(unittest.TestCase):\n"
#|            "    def test_decide(self):\n"
#|            "        self.assertEqual(\n"
#|            "            scripted.Worker().decide(True, True, True, True, True, []),\n"
#|            "            [1, 2, 3, 4, 5],\n"
#|            "        )\n"
#|        )
#|        proc = run_cli("run", "--target", str(target))
#|        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
#|        result = json.loads(proc.stdout.split("Winner written")[0])
#|        self.assertFalse(result["reverted"])
#|        best_path = ESCHER / "runs" / result["run_id"] / "best" / "scripted.py"
#|        best = best_path.read_text()
#|        self.assertIn("_escher_extract_", best)
#|        self.assertLess(best.index("def _escher_extract_"), best.index("if __name__"))
#|        ran = subprocess.run([sys.executable, str(best_path)], capture_output=True, text=True, timeout=30)
#|        self.assertEqual(ran.returncode, 0, ran.stderr)
#|        self.assertIn("1", ran.stdout)
#|
#|    def test_extract_return_splits_a_returning_branch(self) -> None:
#|        target = self.tmp / "returns"
#|        tests = target / "tests"
#|        tests.mkdir(parents=True)
#|        (target / "choose.py").write_text(
#|            "def choose(a, b, c, d, e, f, g):\n"
#|            "    if a:\n"
#|            "        if b:\n"
#|            "            return 1\n"
#|            "        return 2\n"
#|            "    if c:\n"
#|            "        return 3\n"
#|            "    if d:\n"
#|            "        return 4\n"
#|            "    if e:\n"
#|            "        return 5\n"
#|            "    if f:\n"
#|            "        return 6\n"
#|            "    if g:\n"
#|            "        return 7\n"
#|            "    return 0\n"
#|        )
#|        (tests / "test_choose.py").write_text(
#|            "import sys\n"
#|            "import unittest\n"
#|            "from pathlib import Path\n"
#|            "sys.path.insert(0, str(Path(__file__).resolve().parents[1]))\n"
#|            "import choose\n"
#|            "class TestChoose(unittest.TestCase):\n"
#|            "    def test_branches(self):\n"
#|            "        self.assertEqual(choose.choose(True, True, False, False, False, False, False), 1)\n"
#|            "        self.assertEqual(choose.choose(False, False, False, False, False, False, False), 0)\n"
#|        )
#|        proc = run_cli("run", "--target", str(target))
#|        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
#|        result = json.loads(proc.stdout.split("Winner written")[0])
#|        self.assertFalse(result["reverted"])
#|        best = (ESCHER / "runs" / result["run_id"] / "best" / "choose.py").read_text()
#|        self.assertIn("_escher_extract_", best)
#|        self.assertIn("return 0", (target / "choose.py").read_text())
#|
#|    def test_extract_block_improves_a_complex_function(self) -> None:
#|        target = self.tmp / "complex.py"
#|        target.write_text(
#|            "def decide(a, b, c, d, e, out):\n"
#|            "    if a:\n"
#|            "        if b:\n"
#|            "            out.append(1)\n"
#|            "    if c:\n"
#|            "        out.append(2)\n"
#|            "    if d:\n"
#|            "        out.append(3)\n"
#|            "    if e:\n"
#|            "        out.append(4)\n"
#|            "    if a and c:\n"
#|            "        out.append(5)\n"
#|            "    return out\n"
#|        )
#|        proc = run_cli("run", "--target", str(target))
#|        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
#|        result = json.loads(proc.stdout.split("Winner written")[0])
#|        self.assertFalse(result["reverted"])
#|        best = (ESCHER / "runs" / result["run_id"] / "best" / "complex.py").read_text()
#|        self.assertIn("_escher_extract_", best)
#|        self.assertIn("def decide", target.read_text())
#|        self.assertNotIn("json", best.split("def decide", 1)[0])
#|
#|    def test_text_clean_improves_a_non_python_file(self) -> None:
#|        target = self.tmp / "notes.ts"
#|        target.write_text("export const note = 1;  \n")
#|        before = target.read_bytes()
#|        proc = run_cli("run", "--target", str(target))
#|        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
#|        result = json.loads(proc.stdout.split("Winner written")[0])
#|        self.assertFalse(result["reverted"])
#|        self.assertEqual(target.read_bytes(), before)
#|        best = (ESCHER / "runs" / result["run_id"] / "best" / "notes.ts").read_text()
#|        self.assertEqual(best, "export const note = 1;\n")
#|
#|    def test_unused_import_is_removed_without_rewriting_the_file(self) -> None:
#|        target = self.tmp / "imports.py"
#|        target.write_text("import math\n\ndef add(left, right):\n    return left + right\n")
#|        proc = run_cli("run", "--target", str(target))
#|        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
#|        result = json.loads(proc.stdout.split("Winner written")[0])
#|        best = (ESCHER / "runs" / result["run_id"] / "best" / "imports.py").read_text()
#|        self.assertNotIn("import math", best)
#|        self.assertIn("return left + right", best)
#|        self.assertIn("import math", target.read_text())
#|
#|    def test_extract_inner_keeps_a_loop_target_that_a_comprehension_reuses(self) -> None:
#|        sys.path.insert(0, str(ESCHER))
#|        from operators import apply_operator
#|
#|        source = (
#|            "def scan(rows):\n"
#|            "    found = []\n"
#|            "    for child in rows:\n"
#|            "        if child and child > 0:\n"
#|            "            found.append(child)\n"
#|            "        elif child:\n"
#|            "            found.append(0)\n"
#|            "        if child and child < 0:\n"
#|            "            found.append(-1)\n"
#|            "        if child and child > 10:\n"
#|            "            found.append(10)\n"
#|            "    flags = [child for child in rows if child]\n"
#|            "    return found, flags\n"
#|        )
#|        rewritten = apply_operator("extract_inner", source, 8)
#|        self.assertIsNotNone(rewritten)
#|        self.assertIn("_escher_inner_scan_", rewritten)
#|        self.assertRegex(rewritten, r"_escher_inner_scan_\d+\([^)]*child")
#|        namespace: dict = {}
#|        exec(compile(rewritten, "scan.py", "exec"), namespace)
#|        self.assertEqual(namespace["scan"]([2, -3, 0, 12]), ([2, 0, -1, 12, 10], [2, -3, 12]))
#|        live = (ESCHER / "operators.py").read_text()
#|        again = apply_operator("extract_inner", live, 8)
#|        if again:
#|            compile(again, "operators.py", "exec")
#|            namespace = {}
#|            exec(compile(again, "operators.py", "exec"), namespace)
#|            probe = namespace["apply_operator"]("extract_inner", source, 8)
#|            self.assertIsNotNone(probe)
#|            self.assertRegex(probe, r"_escher_inner_scan_\d+\([^)]*child")
#|
#|    def test_extract_inner_keeps_a_local_the_branch_may_leave_unchanged(self) -> None:
#|        sys.path.insert(0, str(ESCHER))
#|        from operators import apply_operator
#|
#|        source = (
#|            "def keep(flag, other, value):\n"
#|            "    ok = True\n"
#|            "    if flag and other and not value:\n"
#|            "        ok = False\n"
#|            "    if ok and flag:\n"
#|            "        return 1\n"
#|            "    if ok and other:\n"
#|            "        return 2\n"
#|            "    if ok and value:\n"
#|            "        return 3\n"
#|            "    if flag or other or value:\n"
#|            "        return 4\n"
#|            "    return 0\n"
#|        )
#|        rewritten = apply_operator("extract_inner", source, 8)
#|        self.assertIsNotNone(rewritten)
#|        original: dict = {}
#|        namespace: dict = {}
#|        exec(compile(source, "keep.py", "exec"), original)
#|        exec(compile(rewritten, "keep.py", "exec"), namespace)
#|        for flag in (False, True):
#|            for other in (False, True):
#|                for value in (False, True):
#|                    self.assertEqual(namespace["keep"](flag, other, value), original["keep"](flag, other, value))
#|
#|    def test_extract_inner_returns_locals_used_later_in_the_same_block(self) -> None:
#|        sys.path.insert(0, str(ESCHER))
#|        from operators import apply_operator
#|
#|        source = (
#|            "def choose(flag, state):\n"
#|            "    trailer = None\n"
#|            "    call_left = ''\n"
#|            "    if flag:\n"
#|            "        if len(state) == 1:\n"
#|            "            trailer = state[0]\n"
#|            "            call_left = state[0]\n"
#|            "        elif state:\n"
#|            "            trailer = ','.join(state)\n"
#|            "            call_left = trailer\n"
#|            "        else:\n"
#|            "            trailer = ''\n"
#|            "            call_left = ''\n"
#|            "        call_left = call_left + '!'\n"
#|            "    elif state:\n"
#|            "        trailer = state[0]\n"
#|            "        call_left = trailer\n"
#|            "    if trailer and call_left:\n"
#|            "        return trailer + call_left\n"
#|            "    if flag or state:\n"
#|            "        return call_left\n"
#|            "    return trailer\n"
#|        )
#|        rewritten = apply_operator("extract_inner", source, 8)
#|        self.assertIsNotNone(rewritten)
#|        namespace: dict = {}
#|        exec(compile(rewritten, "choose.py", "exec"), namespace)
#|        original: dict = {}
#|        exec(compile(source, "choose.py", "exec"), original)
#|        for flag, state in ((True, ["a"]), (True, ["a", "b"]), (True, []), (False, ["z"])):
#|            self.assertEqual(namespace["choose"](flag, state), original["choose"](flag, state))
#|        self.assertRegex(rewritten, r"_escher_inner_choose_\d+\([^)]*\)")
#|        self.assertIn("trailer", rewritten.split("def choose", 1)[1].split("def _escher_inner", 1)[0])
#|
#|    def test_extract_loop_body_keeps_continue_and_return(self) -> None:
#|        sys.path.insert(0, str(ESCHER))
#|        from operators import apply_operator
#|
#|        source = (
#|            "def collect(rows):\n"
#|            "    found = []\n"
#|            "    for row in rows:\n"
#|            "        if row is None:\n"
#|            "            continue\n"
#|            "        if row < 0:\n"
#|            "            return found\n"
#|            "        if row == 0:\n"
#|            "            continue\n"
#|            "        if row > 10:\n"
#|            "            found.append(10)\n"
#|            "            continue\n"
#|            "        if row > 8:\n"
#|            "            found.append(8)\n"
#|            "            continue\n"
#|            "        if row > 6:\n"
#|            "            found.append(6)\n"
#|            "            continue\n"
#|            "        found.append(row)\n"
#|            "    return found\n"
#|        )
#|        rewritten = apply_operator("extract_loop_body", source, 8)
#|        self.assertIsNotNone(rewritten)
#|        original: dict = {}
#|        namespace: dict = {}
#|        exec(compile(source, "collect.py", "exec"), original)
#|        exec(compile(rewritten, "collect.py", "exec"), namespace)
#|        for rows in ([1, None, 2, 0, 12], [3, -1, 4], [], [11]):
#|            self.assertEqual(namespace["collect"](rows), original["collect"](rows))
#|
#|    def test_extract_inner_chains_until_a_helper_drops_below_the_threshold(self) -> None:
#|        sys.path.insert(0, str(ESCHER))
#|        from operators import apply_operator
#|        from score import measure_source, quality
#|
#|        source = (
#|            "def later(stmt, killed):\n"
#|            "    if isinstance(stmt, int):\n"
#|            "        for target in [stmt, stmt + 1]:\n"
#|            "            if target and target > 0:\n"
#|            "                killed.add(target)\n"
#|            "            elif target:\n"
#|            "                killed.add(0)\n"
#|            "    elif isinstance(stmt, str):\n"
#|            "        if stmt and stmt.strip():\n"
#|            "            killed.add(stmt)\n"
#|            "        elif stmt:\n"
#|            "            killed.add('')\n"
#|            "    if killed and stmt:\n"
#|            "        return killed\n"
#|            "    return killed\n"
#|        )
#|        before = measure_source(source, 8)
#|        rewritten = apply_operator("extract_inner", source, 8)
#|        self.assertIsNotNone(rewritten)
#|        after = measure_source(rewritten, 8)
#|        self.assertGreater(
#|            quality({**after, "python_files": 1, "text_defects": 0}, True),
#|            quality({**before, "python_files": 1, "text_defects": 0}, True),
#|        )
#|        namespace: dict = {}
#|        exec(compile(rewritten, "later.py", "exec"), namespace)
#|        self.assertEqual(namespace["later"](2, set()), {2, 3})
#|
#|    def test_folder_score_counts_each_file_peak(self) -> None:
#|        sys.path.insert(0, str(ESCHER))
#|        from score import measure_tree, quality
#|
#|        folder = self.tmp / "peaks"
#|        folder.mkdir()
#|        (folder / "worst.py").write_text(
#|            "def worst(a, b, c, d, e, f, g, h):\n"
#|            "    total = 0\n"
#|            "    if a: total += 1\n"
#|            "    if b: total += 1\n"
#|            "    if c: total += 1\n"
#|            "    if d: total += 1\n"
#|            "    if e: total += 1\n"
#|            "    if f: total += 1\n"
#|            "    if g: total += 1\n"
#|            "    if h: total += 1\n"
#|            "    return total\n"
#|        )
#|        (folder / "mild.py").write_text(
#|            "def mild(a, b, c):\n"
#|            "    total = 0\n"
#|            "    if a: total += 1\n"
#|            "    if b: total += 1\n"
#|            "    if c: total += 1\n"
#|            "    return total\n"
#|        )
#|        before = quality(measure_tree(folder, "folder", 8), True)
#|        (folder / "mild.py").write_text(
#|            "def mild(a, b, c):\n"
#|            "    return int(bool(a)) + int(bool(b)) + int(bool(c))\n"
#|        )
#|        after = quality(measure_tree(folder, "folder", 8), True)
#|        self.assertGreater(after, before)
#|
#|    def test_score_counts_flag_branches(self) -> None:
#|        sys.path.insert(0, str(ESCHER))
#|        from score import cyclomatic
#|        import ast
#|        plain = ast.parse("def f(x):\n    if x:\n        return 1\n    return 0\n").body[0]
#|        flagged = ast.parse("def f(x):\n    if _escher_flag_1_0:\n        return 1\n    return 0\n").body[0]
#|        self.assertEqual(cyclomatic(plain), cyclomatic(flagged))
#|
#|    def test_extract_state_returns_a_later_used_local(self) -> None:
#|        target = self.tmp / "state"
#|        tests = target / "tests"
#|        tests.mkdir(parents=True)
#|        (target / "accum.py").write_text(
#|            "def accum(a, b, c, d, e, f, items):\n"
#|            "    total = 0\n"
#|            "    if a:\n"
#|            "        total = total + 1\n"
#|            "    if b:\n"
#|            "        total = total + 2\n"
#|            "    if c:\n"
#|            "        total = total + 3\n"
#|            "    if d:\n"
#|            "        total = total + 4\n"
#|            "    if e:\n"
#|            "        total = total + 5\n"
#|            "    if f:\n"
#|            "        total = total + 6\n"
#|            "    for item in items:\n"
#|            "        total = total + item\n"
#|            "    return total\n"
#|        )
#|        (tests / "test_accum.py").write_text(
#|            "import sys\n"
#|            "import unittest\n"
#|            "from pathlib import Path\n"
#|            "sys.path.insert(0, str(Path(__file__).resolve().parents[1]))\n"
#|            "import accum\n"
#|            "class TestAccum(unittest.TestCase):\n"
#|            "    def test_total(self):\n"
#|            "        self.assertEqual(accum.accum(True, True, False, False, False, False, [4]), 7)\n"
#|        )
#|        proc = run_cli("run", "--target", str(target))
#|        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
#|        result = json.loads(proc.stdout.split("Winner written")[0])
#|        self.assertFalse(result["reverted"])
#|        best = (ESCHER / "runs" / result["run_id"] / "best" / "accum.py").read_text()
#|        self.assertIn("_escher_extract_", best)
#|        self.assertIn("still_open", result)
#|
#|    def test_extract_continue_keeps_loop_behavior(self) -> None:
#|        target = self.tmp / "skipper"
#|        tests = target / "tests"
#|        tests.mkdir(parents=True)
#|        (target / "skipper.py").write_text(
#|            "def collect(a, b, c, d, e, items):\n"
#|            "    out = []\n"
#|            "    if a:\n"
#|            "        out.append(1)\n"
#|            "    if b:\n"
#|            "        out.append(2)\n"
#|            "    if c:\n"
#|            "        out.append(3)\n"
#|            "    if d:\n"
#|            "        out.append(4)\n"
#|            "    if e:\n"
#|            "        out.append(5)\n"
#|            "    for item in items:\n"
#|            "        if item < 0:\n"
#|            "            continue\n"
#|            "        out.append(item)\n"
#|            "    return out\n"
#|        )
#|        (tests / "test_skipper.py").write_text(
#|            "import sys\n"
#|            "import unittest\n"
#|            "from pathlib import Path\n"
#|            "sys.path.insert(0, str(Path(__file__).resolve().parents[1]))\n"
#|            "import skipper\n"
#|            "class TestSkipper(unittest.TestCase):\n"
#|            "    def test_skip(self):\n"
#|            "        self.assertEqual(skipper.collect(True, False, False, False, False, [-1, 5]), [1, 5])\n"
#|        )
#|        proc = run_cli("run", "--target", str(target))
#|        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
#|        result = json.loads(proc.stdout.split("Winner written")[0].split("No measurable")[0])
#|        best_path = ESCHER / "runs" / result["run_id"] / "best" / "skipper.py"
#|        self.assertTrue(best_path.is_file())
#|        text = best_path.read_text()
#|        if not result["reverted"]:
#|            self.assertIn("continue", text)
#|
#|    def test_staged_escher_copy_is_recognized_as_the_self_lane(self) -> None:
#|        sys.path.insert(0, str(ESCHER))
#|        from escher import _is_escher_lane
#|
#|        staged = self.tmp / "escher"
#|        staged.mkdir()
#|        for name in ("escher.py", "operators.py", "search.py", "score.py", "meta.py"):
#|            (staged / name).write_text("# staged\n")
#|        self.assertTrue(_is_escher_lane(staged))
#|        self.assertFalse(_is_escher_lane(self.tmp))
#|
#|    def test_lane_runs_a_staged_copy_with_meta_installed(self) -> None:
#|        target = self._copy("mutable_default.py")
#|        before = target.read_bytes()
#|        proc = subprocess.run(
#|            [sys.executable, str(ESCHER / "run_lane.py"), "run", "--source", str(target)],
#|            cwd=str(REPO),
#|            capture_output=True,
#|            text=True,
#|            timeout=180,
#|        )
#|        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
#|        self.assertIn('"meta_installed": true', proc.stdout)
#|        self.assertEqual(target.read_bytes(), before)
#|
#|    def test_meta_reverts_policy_when_holdout_does_not_improve(self) -> None:
#|        before = (ESCHER / "policy.py").read_bytes()
#|        proc = run_cli("meta")
#|        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
#|        result = json.loads(proc.stdout)
#|        self.assertTrue(result["reverted"])
#|        self.assertEqual((ESCHER / "policy.py").read_bytes(), before)
#|        run_dir = ESCHER / "runs" / result["run_id"]
#|        history = (run_dir / "history.jsonl").read_text()
#|        self.assertIn('"result": "revert"', history)
#|        self.assertTrue((run_dir / "REVERTED.txt").is_file())
#|        self.assertFalse((run_dir / "packet.json").exists())
#|
#|
#|if __name__ == "__main__":
#|    unittest.main()
#|# ESCHER END tests/test_escher.py
