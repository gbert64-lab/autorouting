"""Program-quality score. Trading PnL is not a score."""
from __future__ import annotations

import ast
from pathlib import Path


def cyclomatic(node: ast.AST) -> int:
    score = 1
    for child in ast.walk(node):
        if isinstance(child, ast.If) and isinstance(child.test, ast.Name) and child.test.id.startswith("_escher_flag"):
            continue
        if isinstance(child, (ast.If, ast.For, ast.While, ast.ExceptHandler, ast.With, ast.Assert)):
            score += 1
        elif isinstance(child, ast.BoolOp):
            score += max(0, len(child.values) - 1)
        elif isinstance(child, ast.comprehension):
            score += 1 + len(child.ifs)
    return score


def _mutable_default(default: ast.AST) -> bool:
    if isinstance(default, (ast.List, ast.Dict, ast.Set)):
        return True
    if isinstance(default, ast.Call) and isinstance(default.func, ast.Name):
        return default.func.id in {"list", "dict", "set"} and not default.args and not default.keywords
    return False


def measure_source(source: str, split_at: int) -> dict:
    tree = ast.parse(source)
    mutable = 0
    bare = 0
    unused = 0
    none_equals = 0
    unused_imports = _unused_imports(tree)
    high = 0
    total_cyclo = 0
    core_cyclo = 0
    functions = 0
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            functions += 1
            cyclo = cyclomatic(node)
            total_cyclo += cyclo
            if not node.name.startswith("_escher_"):
                core_cyclo += cyclo
            if cyclo >= split_at and not node.name.startswith("_escher_"):
                high += 1
            defaults = list(node.args.defaults) + [d for d in node.args.kw_defaults if d is not None]
            mutable += sum(1 for default in defaults if _mutable_default(default))
            unused += _unused_locals(node)
        elif isinstance(node, ast.ExceptHandler) and node.type is None:
            bare += 1
        elif isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
            right = node.comparators[0]
            if isinstance(right, ast.Constant) and right.value is None and isinstance(node.ops[0], (ast.Eq, ast.NotEq)):
                none_equals += 1
    weaknesses = mutable + bare + unused + none_equals + unused_imports + high
    return {
        "mutable_defaults": mutable,
        "bare_excepts": bare,
        "unused_locals": unused,
        "none_equals": none_equals,
        "unused_imports": unused_imports,
        "high_complexity": high,
        "weaknesses": weaknesses,
        "cyclomatic": total_cyclo,
        "core_cyclomatic": core_cyclo,
        "max_cyclomatic": max(
            (
                cyclomatic(node)
                for node in ast.walk(tree)
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and not node.name.startswith("_escher_")
            ),
            default=0,
        ),
        "functions": functions,
        "text_defects": 0,
    }


def _unused_imports(tree: ast.AST) -> int:
    loaded = {
        node.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
    }
    unused = 0
    body = tree.body if isinstance(tree, ast.Module) else []
    for node in body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.asname or alias.name.split(".")[0]
                if name not in loaded:
                    unused += 1
        elif isinstance(node, ast.ImportFrom):
            if node.module == "__future__":
                continue
            for alias in node.names:
                if alias.name == "*":
                    continue
                name = alias.asname or alias.name
                if name not in loaded:
                    unused += 1
    return unused


def _unused_locals(fn: ast.AST) -> int:
    assigned = []
    loaded = set()
    args = set()
    if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
        for arg in list(fn.args.args) + list(fn.args.kwonlyargs) + list(fn.args.posonlyargs):
            args.add(arg.arg)
        if fn.args.vararg:
            args.add(fn.args.vararg.arg)
        if fn.args.kwarg:
            args.add(fn.args.kwarg.arg)
    for node in ast.walk(fn):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            loaded.add(node.id)
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if isinstance(node.value, (ast.Constant, ast.Name)):
                assigned.append(node.targets[0].id)
    return sum(1 for name in assigned if name not in loaded and name not in args and not name.startswith("_"))


def measure_tree(root: Path, kind: str, split_at: int) -> dict:
    files = [root] if kind == "file" or root.is_file() else sorted(root.rglob("*.py"))
    totals = {
        "mutable_defaults": 0,
        "bare_excepts": 0,
        "unused_locals": 0,
        "none_equals": 0,
        "unused_imports": 0,
        "high_complexity": 0,
        "weaknesses": 0,
        "cyclomatic": 0,
        "core_cyclomatic": 0,
        "max_cyclomatic": 0,
        "functions": 0,
        "python_files": 0,
        "text_defects": 0,
    }
    for path in files:
        if path.suffix != ".py" or not path.is_file():
            continue
        rel_parts = () if kind == "file" or root.is_file() else path.relative_to(root).parts
        if "__pycache__" in rel_parts or "runs" in rel_parts:
            continue
        try:
            measured = measure_source(path.read_text(), split_at)
        except (SyntaxError, UnicodeDecodeError):
            continue
        totals["python_files"] += 1
        for key in measured:
            if key == "max_cyclomatic":
                totals[key] = max(totals[key], measured[key])
            else:
                totals[key] += measured[key]
    if kind != "file" and root.is_dir():
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.suffix == ".py":
                continue
            rel_parts = path.relative_to(root).parts
            if "__pycache__" in rel_parts or "runs" in rel_parts:
                continue
            try:
                text = path.read_text()
            except (UnicodeDecodeError, OSError):
                continue
            totals["text_defects"] += _text_defects(text)
    elif kind == "file" and root.suffix != ".py":
        try:
            totals["text_defects"] += _text_defects(root.read_text())
        except (UnicodeDecodeError, OSError):
            pass
    return totals


def _text_defects(text: str) -> int:
    defects = sum(1 for line in text.splitlines() if line.rstrip() != line)
    if text and not text.endswith("\n"):
        defects += 1
    return defects


def quality(measured: dict, harness_ok: bool) -> float:
    if not harness_ok:
        return 0.0
    return round(
        100.0
        - 8.0 * measured["weaknesses"]
        - 0.2 * measured.get("core_cyclomatic", measured["cyclomatic"])
        - 0.5 * measured.get("max_cyclomatic", 0)
        - 2.0 * measured.get("text_defects", 0)
        - 0.01 * measured["python_files"],
        4,
    )
