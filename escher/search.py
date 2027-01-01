"""Search copies of a target, keep a measured improvement, revert the rest."""
from __future__ import annotations

import difflib
import json
import shutil
from pathlib import Path

from harness import run_harness
from history import append_history, reverted_keys
from operators import apply_operator
from policy import POLICY
from score import measure_tree, quality
from snapshot import copy_tree_from_snapshot
from tcb import audit_source, new_forbidden, sha256_bytes

ESCHER_ROOT = Path(__file__).resolve().parent
RING0_NAMES = {
    "escher.py",
    "tcb.py",
    "snapshot.py",
    "history.py",
    "operators.py",
    "score.py",
    "harness.py",
    "search.py",
    "meta.py",
    "manifest.json",
}


def _load_policy(policy: dict | None) -> dict:
    merged = dict(POLICY)
    if policy:
        merged.update(policy)
    return merged


def _protected(target: Path, kind: str, work_file: Path, work_root: Path) -> bool:
    if kind == "file":
        resolved = target.resolve()
        return resolved.parent == ESCHER_ROOT and resolved.name in RING0_NAMES
    rel = work_file.relative_to(work_root)
    original = (target / rel).resolve()
    return original.parent == ESCHER_ROOT and original.name in RING0_NAMES


def _python_files(target: Path, work: Path, kind: str, policy: dict) -> list[Path]:
    if kind == "file":
        if work.suffix != ".py" or _protected(target, kind, work, work):
            return []
        return [work]
    files = []
    for path in sorted(work.rglob("*.py")):
        rel_parts = path.relative_to(work).parts
        if "__pycache__" in rel_parts or "runs" in rel_parts:
            continue
        if path.stat().st_size > policy["max_file_bytes"]:
            continue
        if _protected(target, kind, path, work):
            continue
        files.append(path)
        if len(files) >= policy["max_files"]:
            break
    return files


def _write_diff(before: dict[str, bytes], after: dict[str, bytes]) -> tuple[str, str]:
    forward = []
    inverse = []
    names = sorted(set(before) | set(after))
    for name in names:
        old = before.get(name, b"").decode("utf-8", "replace").splitlines(keepends=True)
        new = after.get(name, b"").decode("utf-8", "replace").splitlines(keepends=True)
        forward.extend(difflib.unified_diff(old, new, fromfile=f"a/{name}", tofile=f"b/{name}"))
        inverse.extend(difflib.unified_diff(new, old, fromfile=f"b/{name}", tofile=f"a/{name}"))
    return "".join(forward), "".join(inverse)


def target_digest(snapshot_dir: Path) -> str:
    manifest = json.loads((snapshot_dir / "MANIFEST.json").read_text())
    blob = []
    for entry in manifest["files"]:
        blob.append(entry["path"].encode() + b"\0" + (snapshot_dir / entry["path"]).read_bytes())
    return sha256_bytes(b"".join(blob))


def _harness_view(harness: dict) -> dict:
    return {
        "kind": harness.get("harness_kind") or harness.get("kind"),
        "ok": harness.get("ok"),
        "detail": harness.get("detail"),
        "command": harness.get("command"),
        "exit_code": harness.get("exit_code"),
        "tests_ran": harness.get("tests_ran"),
        "fallback_from": harness.get("fallback_from"),
        "fallback_reason": harness.get("fallback_reason"),
    }


def _ring0_skipped(target: Path, kind: str) -> list[str]:
    if kind == "file":
        resolved = target.resolve()
        if resolved.parent == ESCHER_ROOT and resolved.name in RING0_NAMES:
            return [resolved.name]
        return []
    skipped = []
    if target.resolve() != ESCHER_ROOT:
        return skipped
    for name in sorted(RING0_NAMES):
        if (target / name).exists():
            skipped.append(name)
    return skipped


def search(run_dir: Path, target: Path, kind: str, policy: dict | None = None) -> dict:
    policy = _load_policy(policy)
    snapshot_dir = run_dir / "snapshot"
    work = run_dir / "work" / (target.name if kind == "file" else "tree")
    history_path = run_dir / "history.jsonl"
    history_path.write_text("")
    copy_tree_from_snapshot(snapshot_dir, work, kind, target.name)
    digest = target_digest(snapshot_dir)
    skipped = reverted_keys(digest)

    baseline_harness = run_harness(target, work, kind, policy["harness_timeout_s"])
    baseline_measure = measure_tree(work, kind, policy["complexity_split_at"])
    baseline_quality = quality(baseline_measure, baseline_harness["ok"])
    parent_quality = baseline_quality
    parent_measure = baseline_measure
    parent_harness = baseline_harness

    kept = 0
    tried = 0
    for _generation in range(policy["max_generations"]):
        generation_kept = False
        for path in _python_files(target, work, kind, policy):
            source = path.read_text()
            for operator in policy["operators"]:
                rel = path.name if kind == "file" else path.relative_to(work).as_posix()
                path_key = f"{rel}:{operator}:{sha256_bytes(source.encode())}"
                if path_key in skipped:
                    append_history(history_path, {
                        "path_key": path_key,
                        "file": rel,
                        "operator": operator,
                        "result": "skip_prior_revert",
                        "target_sha": digest,
                    })
                    continue
                try:
                    candidate = apply_operator(operator, source, policy["complexity_split_at"])
                except SyntaxError:
                    candidate = None
                if candidate is None or candidate == source:
                    continue
                tried += 1
                audit = audit_source(candidate)
                forbidden = new_forbidden(source, candidate)
                if not audit["syntax_valid"] or forbidden:
                    append_history(history_path, {
                        "path_key": path_key,
                        "file": rel,
                        "operator": operator,
                        "result": "revert",
                        "reason": "gate",
                        "forbidden": forbidden,
                        "target_sha": digest,
                    })
                    skipped.add(path_key)
                    continue
                path.write_text(candidate)
                harness = run_harness(target, work, kind, policy["harness_timeout_s"])
                measured = measure_tree(work, kind, policy["complexity_split_at"])
                scored = quality(measured, harness["ok"])
                defect_fixed = measured["weaknesses"] < parent_measure["weaknesses"]
                hash_ok = True
                if (
                    harness.get("harness_kind") == "auto_characterization"
                    and parent_harness.get("harness_kind") == "auto_characterization"
                    and not defect_fixed
                ):
                    hash_ok = harness.get("hash") == parent_harness.get("hash")
                improved = (
                    harness["ok"]
                    and hash_ok
                    and scored >= parent_quality + policy["min_quality_gain"]
                )
                if improved:
                    kept += 1
                    generation_kept = True
                    parent_quality = scored
                    parent_measure = measured
                    parent_harness = harness
                    append_history(history_path, {
                        "path_key": path_key,
                        "file": rel,
                        "operator": operator,
                        "result": "keep",
                        "quality": scored,
                        "weaknesses": measured["weaknesses"],
                        "target_sha": digest,
                    })
                    source = candidate
                else:
                    path.write_text(source)
                    append_history(history_path, {
                        "path_key": path_key,
                        "file": rel,
                        "operator": operator,
                        "result": "revert",
                        "reason": "no_improvement" if harness["ok"] else "harness",
                        "quality": scored,
                        "harness_detail": harness.get("detail"),
                        "target_sha": digest,
                    })
                    skipped.add(path_key)
        if not generation_kept:
            break

    best = run_dir / "best"
    if best.exists():
        shutil.rmtree(best)
    if kind == "file":
        best.mkdir(parents=True, exist_ok=True)
        shutil.copy2(work, best / target.name)
    else:
        shutil.copytree(
            work,
            best,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "runs"),
        )

    manifest = json.loads((snapshot_dir / "MANIFEST.json").read_text())
    before = {
        entry["path"]: (snapshot_dir / entry["path"]).read_bytes()
        for entry in manifest["files"]
    }
    if kind == "file":
        after = {target.name: (best / target.name).read_bytes()}
    else:
        after = {
            path.relative_to(best).as_posix(): path.read_bytes()
            for path in best.rglob("*")
            if (
                path.is_file()
                and "__pycache__" not in path.relative_to(best).parts
                and "runs" not in path.relative_to(best).parts
            )
        }
    changed = before != after
    forward, inverse = _write_diff(before, after)
    result = {
        "target": str(target.resolve()),
        "kind": kind,
        "tried": tried,
        "kept": kept,
        "quality_before": baseline_quality,
        "quality_after": parent_quality,
        "weaknesses_before": baseline_measure["weaknesses"],
        "weaknesses_after": parent_measure["weaknesses"],
        "harness_kind": baseline_harness.get("harness_kind"),
        "harness": _harness_view(baseline_harness),
        "harness_after": _harness_view(parent_harness),
        "ring0_skipped": _ring0_skipped(target, kind),
        "changed": changed,
        "reverted": not changed,
    }
    (run_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    if changed and parent_quality > baseline_quality:
        packet = {
            "audit_status": "PENDING_DESK_AUDIT_AND_HUMAN_TAP",
            "applied": False,
            "target": str(target.resolve()),
            "kind": kind,
            "quality_before": baseline_quality,
            "quality_after": parent_quality,
            "harness_kind": parent_harness.get("harness_kind"),
            "forward_diff": forward,
            "inverse_diff": inverse,
            "requires_human_tap": True,
        }
        (run_dir / "packet.json").write_text(json.dumps(packet, indent=2) + "\n")
        result["packet"] = "PENDING_DESK_AUDIT_AND_HUMAN_TAP"
    else:
        (run_dir / "REVERTED.txt").write_text(
            "No measurable program improvement. Target bytes were left unchanged.\n"
        )
        result["packet"] = None
    return result
