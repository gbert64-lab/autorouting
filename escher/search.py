"""Search copies of a target, keep a measured improvement, revert the rest."""
from __future__ import annotations

import ast
import difflib
import json
import shutil
import time
from pathlib import Path

from harness import run_harness
from history import append_history, reverted_keys
import importlib.util

from operators import apply_operator
from policy import POLICY
from score import cyclomatic, measure_source, measure_tree, quality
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


def _python_files(target: Path, work: Path, kind: str, policy: dict) -> list[Path]:
    if kind == "file":
        return [work] if work.suffix == ".py" else []
    files = []
    for path in sorted(work.rglob("*.py")):
        rel_parts = path.relative_to(work).parts
        if "__pycache__" in rel_parts or "runs" in rel_parts:
            continue
        if path.stat().st_size > policy["max_file_bytes"]:
            continue
        files.append(path)
    return files


def _inventory(work: Path, kind: str) -> dict:
    if kind == "file":
        files = [work]
        root = work.parent
    else:
        files = [path for path in sorted(work.rglob("*")) if path.is_file()]
        root = work
    python_files = []
    other_files = []
    for path in files:
        rel = path.name if kind == "file" else path.relative_to(root).as_posix()
        if "runs" in Path(rel).parts or "__pycache__" in Path(rel).parts:
            continue
        if path.suffix == ".py":
            python_files.append(rel)
        else:
            other_files.append(rel)
    return {"python_files": python_files, "non_python_files": other_files}


def _search_files(target: Path, work: Path, kind: str, policy: dict) -> list[Path]:
    files = _python_files(target, work, kind, policy)
    if kind == "file":
        if work.suffix != ".py":
            files.append(work)
        return files
    for path in sorted(work.rglob("*")):
        if not path.is_file() or path.suffix == ".py":
            continue
        rel_parts = path.relative_to(work).parts
        if "__pycache__" in rel_parts or "runs" in rel_parts:
            continue
        if path.stat().st_size > policy["max_file_bytes"]:
            continue
        files.append(path)
    return files


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_apply_path(op_path: Path):
    spec = importlib.util.spec_from_file_location("escher_shadow_operators", op_path)
    if spec is None or spec.loader is None:
        return apply_operator
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.apply_operator


def _load_apply(work: Path, kind: str):
    root = work if kind == "folder" else work.parent
    op_path = root / "operators.py"
    if not (root / "search.py").is_file() or not op_path.is_file():
        return apply_operator
    spec = importlib.util.spec_from_file_location("escher_copy_operators", op_path)
    if spec is None or spec.loader is None:
        return apply_operator
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.apply_operator


def refresh_copy_manifest(work: Path) -> None:
    man_path = work / "manifest.json" if work.is_dir() else None
    if man_path is None or not man_path.is_file():
        return
    man = json.loads(man_path.read_text())
    for entry in man.get("files", []):
        path = work / entry["path"]
        if not path.is_file():
            continue
        data = path.read_bytes()
        entry["bytes"] = len(data)
        entry["sha256"] = sha256_bytes(data)
    man_path.write_text(json.dumps(man, indent=2) + "\n")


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


def _ring0_on_copy(target: Path, kind: str, work: Path) -> list[str]:
    """Ring 0 files present in the pointed item. They are searched on the copy."""
    if kind == "file":
        resolved = target.resolve()
        if resolved.parent == ESCHER_ROOT and resolved.name in RING0_NAMES:
            return [resolved.name]
        return []
    if target.resolve() != ESCHER_ROOT:
        return []
    return [name for name in sorted(RING0_NAMES) if (work / name).exists()]


KIND_OPERATORS = {
    "mutable_default": {"mutable_default"},
    "bare_except": {"bare_except"},
    "unused_local": {"unused_local"},
    "none_compare": {"none_compare"},
    "unused_import": {"unused_import"},
    "high_complexity": {"split_complex", "extract_block", "extract_return", "extract_state", "extract_continue", "extract_loop_return"},
    "text_defects": {"text_clean"},
}


def _is_bool_constant(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and (node.value is True or node.value is False)


def _discover(files: list[Path], work: Path, kind: str, operators: list[str] | None = None) -> dict:
    """Scan every searched file for weakness kinds, including kinds with no operator yet."""
    counts = {
        "mutable_default": 0,
        "bare_except": 0,
        "unused_local": 0,
        "none_compare": 0,
        "unused_import": 0,
        "high_complexity": 0,
        "true_compare": 0,
        "text_defects": 0,
    }
    for path in files:
        try:
            source = path.read_text()
        except (UnicodeDecodeError, OSError):
            continue
        if path.suffix != ".py":
            counts["text_defects"] += sum(1 for line in source.splitlines() if line.rstrip() != line)
            continue
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue
        measured = measure_source(source, 8)
        counts["mutable_default"] += measured["mutable_defaults"]
        counts["bare_except"] += measured["bare_excepts"]
        counts["unused_local"] += measured["unused_locals"]
        counts["none_compare"] += measured["none_equals"]
        counts["unused_import"] += measured.get("unused_imports", 0)
        counts["high_complexity"] += measured["high_complexity"]
        for node in ast.walk(tree):
            if not isinstance(node, ast.Compare) or len(node.ops) != 1 or len(node.comparators) != 1:
                continue
            if not isinstance(node.ops[0], (ast.Eq, ast.NotEq)):
                continue
            if _is_bool_constant(node.left) or _is_bool_constant(node.comparators[0]):
                counts["true_compare"] += 1
    active = set(operators or [])
    counts["uncovered"] = sorted(
        name for name, count in counts.items()
        if isinstance(count, int) and count and not (KIND_OPERATORS.get(name, set()) & active)
    )
    return counts


def run_one_generation(
    target: Path,
    work: Path,
    kind: str,
    policy: dict,
    history_path: Path,
    digest: str,
    skipped: set,
    apply_fn,
    measure_fn,
    quality_fn,
    parent_quality: float,
    parent_measure: dict,
    parent_harness: dict,
    generation: int,
    runner_name: str,
) -> dict:
    """Search every file in the current copy once."""
    tried = 0
    kept = 0
    adopted = []
    search_mod = None
    files = _search_files(target, work, kind, policy)
    discovered = _discover(files, work, kind, policy.get("operators"))
    operators_for_run = list(policy["operators"])
    for kind_name in discovered.get("uncovered", []):
        for operator in sorted(KIND_OPERATORS.get(kind_name, set())):
            if operator not in operators_for_run:
                operators_for_run.append(operator)
    append_history(history_path, {
        "result": "generation",
        "generation": generation,
        "runner": runner_name,
        "files_searched": len(files),
        "discovered": discovered,
        "target_sha": digest,
    })
    for path in files:
        try:
            source = path.read_text()
        except (UnicodeDecodeError, OSError):
            continue
        operators = operators_for_run if path.suffix == ".py" else ["text_clean"]
        for operator in operators:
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
                candidate = apply_fn(operator, source, policy["complexity_split_at"])
            except SyntaxError:
                candidate = None
            if candidate is None or candidate == source:
                continue
            tried += 1
            if path.suffix == ".py":
                audit = audit_source(candidate)
                forbidden = new_forbidden(source, candidate)
            else:
                audit = {"syntax_valid": True}
                forbidden = []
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
            if kind == "folder":
                refresh_copy_manifest(work)
            harness = run_harness(target, work, kind, policy["harness_timeout_s"])
            measured = measure_fn(work, kind, policy["complexity_split_at"])
            scored = quality_fn(measured, harness["ok"])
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
                if kind == "folder":
                    refresh_copy_manifest(work)
                    apply_fn = _load_apply(work, kind)
                    if rel == "score.py":
                        score_mod = _load_module(work / "score.py", "escher_copy_score")
                        if score_mod is not None:
                            measure_fn = score_mod.measure_tree
                            quality_fn = score_mod.quality
                            adopted.append("score.py")
                    if rel == "search.py":
                        search_mod = _load_module(work / "search.py", "escher_copy_search")
                        if search_mod is not None and hasattr(search_mod, "run_one_generation"):
                            adopted.append("search.py")
            else:
                path.write_text(source)
                if kind == "folder":
                    refresh_copy_manifest(work)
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
    return {
        "tried": tried,
        "kept": kept,
        "parent_quality": parent_quality,
        "parent_measure": parent_measure,
        "parent_harness": parent_harness,
        "apply_fn": apply_fn,
        "measure_fn": measure_fn,
        "quality_fn": quality_fn,
        "adopted": adopted,
        "search_mod": search_mod,
    }


def _still_open(best: Path, kind: str, policy: dict) -> dict:
    """Name weakness kinds and complex functions the current operators cannot rewrite."""
    files = _search_files(best, best, kind, policy)
    discovered = _discover(files, best, kind, policy.get("operators"))
    functions = []
    operators = list(policy.get("operators") or [])
    split_at = int(policy.get("complexity_split_at", 8))
    for path in files:
        if path.suffix != ".py":
            continue
        try:
            source = path.read_text()
            tree = ast.parse(source)
        except (OSError, UnicodeDecodeError, SyntaxError):
            continue
        measured = measure_source(source, split_at)
        if measured["high_complexity"] <= 0:
            continue
        rewrite = False
        for operator in operators:
            try:
                candidate = apply_operator(operator, source, split_at)
            except (SyntaxError, KeyError):
                candidate = None
            if candidate and candidate != source:
                rewrite = True
                break
        if rewrite:
            continue
        rel = path.name if kind == "file" else path.relative_to(best).as_posix()
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and not node.name.startswith("_escher_"):
                cyclo = cyclomatic(node)
                if cyclo >= split_at:
                    functions.append({"file": rel, "function": node.name, "cyclomatic": cyclo})
    return {
        "kinds": list(discovered.get("uncovered") or []),
        "functions": functions,
        "discovered": discovered,
    }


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

    apply_fn = apply_operator
    measure_fn = measure_tree
    quality_fn = quality
    operators_file = policy.get("operators_file")
    if operators_file:
        apply_fn = _load_apply_path(Path(operators_file))
    adopted = []
    kept = 0
    tried = 0
    barren = 0
    generations_run = 0
    stop_reason = "generation_cap"
    started = time.monotonic()
    generation_runner = run_one_generation
    runner_name = "live_search"
    for _generation in range(policy["max_generations"]):
        if time.monotonic() - started >= policy["wall_clock_s"]:
            stop_reason = "wall_clock"
            break
        generations_run += 1
        step = generation_runner(
            target, work, kind, policy, history_path, digest, skipped,
            apply_fn, measure_fn, quality_fn, parent_quality, parent_measure, parent_harness,
            generations_run, runner_name,
        )
        tried += step["tried"]
        kept += step["kept"]
        parent_quality = step["parent_quality"]
        parent_measure = step["parent_measure"]
        parent_harness = step["parent_harness"]
        apply_fn = step["apply_fn"]
        measure_fn = step["measure_fn"]
        quality_fn = step["quality_fn"]
        adopted.extend(step["adopted"])
        if step.get("search_mod") is not None and hasattr(step["search_mod"], "run_one_generation"):
            generation_runner = step["search_mod"].run_one_generation
            runner_name = "copy_search"
            skipped.clear()
        if step["kept"]:
            barren = 0
        else:
            barren += 1
            if barren >= policy["barren_generations"]:
                stop_reason = "barren"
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
    still_open = _still_open(best, kind, policy)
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
        "ring0_on_copy": _ring0_on_copy(target, kind, work if kind == "folder" else work.parent),
        "inventory": _inventory(work, kind),
        "generations_run": generations_run,
        "stop_reason": stop_reason,
        "adopted_from_copy": adopted,
        "changed": changed,
        "reverted": not changed,
        "still_open": still_open,
        "search_finished": not still_open["kinds"] and not still_open["functions"],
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
