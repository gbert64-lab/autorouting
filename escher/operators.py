"""General AST operators for Python program fixes."""
from __future__ import annotations

import ast
import textwrap
from typing import Callable


def _mutable_kind(default: ast.AST) -> str | None:
    if isinstance(default, ast.List):
        return "[]"
    if isinstance(default, ast.Dict):
        return "{}"
    if isinstance(default, ast.Set):
        return "set()"
    if isinstance(default, ast.Call) and isinstance(default.func, ast.Name) and not default.args and not default.keywords:
        if default.func.id == "list":
            return "[]"
        if default.func.id == "dict":
            return "{}"
        if default.func.id == "set":
            return "set()"
    return None


class _MutableDefault(ast.NodeTransformer):
    def __init__(self) -> None:
        self.changed = 0

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        self.generic_visit(node)
        return self._fix(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
        self.generic_visit(node)
        return self._fix(node)

    def _fix(self, node: ast.AST) -> ast.AST:
        args = node.args
        positional = list(args.posonlyargs) + list(args.args)
        defaults = list(args.defaults)
        offset = len(positional) - len(defaults)
        inserts = []
        new_defaults = []
        for index, default in enumerate(defaults):
            kind = _mutable_kind(default)
            if kind is None:
                new_defaults.append(default)
                continue
            name = positional[offset + index].arg
            new_defaults.append(ast.Constant(value=None))
            inserts.append(_none_assign(name, kind))
            self.changed += 1
        args.defaults = new_defaults
        kw_defaults = []
        for arg, default in zip(args.kwonlyargs, args.kw_defaults):
            if default is None:
                kw_defaults.append(None)
                continue
            kind = _mutable_kind(default)
            if kind is None:
                kw_defaults.append(default)
                continue
            kw_defaults.append(ast.Constant(value=None))
            inserts.append(_none_assign(arg.arg, kind))
            self.changed += 1
        args.kw_defaults = kw_defaults
        if inserts:
            node.body = inserts + list(node.body)
        return node


def _none_assign(name: str, kind: str) -> ast.If:
    if kind == "[]":
        value: ast.AST = ast.List(elts=[], ctx=ast.Load())
    elif kind == "{}":
        value = ast.Dict(keys=[], values=[])
    else:
        value = ast.Call(func=ast.Name(id="set", ctx=ast.Load()), args=[], keywords=[])
    return ast.If(
        test=ast.Compare(
            left=ast.Name(id=name, ctx=ast.Load()),
            ops=[ast.Is()],
            comparators=[ast.Constant(value=None)],
        ),
        body=[
            ast.Assign(
                targets=[ast.Name(id=name, ctx=ast.Store())],
                value=value,
            )
        ],
        orelse=[],
    )


class _BareExcept(ast.NodeTransformer):
    def __init__(self) -> None:
        self.changed = 0

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> ast.AST:
        self.generic_visit(node)
        if node.type is None:
            node.type = ast.Name(id="Exception", ctx=ast.Load())
            self.changed += 1
        return node


class _UnusedLocal(ast.NodeTransformer):
    def __init__(self) -> None:
        self.changed = 0

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        self.generic_visit(node)
        return self._fix(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
        self.generic_visit(node)
        return self._fix(node)

    def _fix(self, node: ast.AST) -> ast.AST:
        loaded = {
            child.id
            for child in ast.walk(node)
            if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load)
        }
        new_body = []
        for stmt in node.body:
            if (
                isinstance(stmt, ast.Assign)
                and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
                and isinstance(stmt.value, (ast.Constant, ast.Name))
                and stmt.targets[0].id not in loaded
                and not stmt.targets[0].id.startswith("_")
            ):
                self.changed += 1
                continue
            new_body.append(stmt)
        if not new_body:
            new_body = [ast.Pass()]
        node.body = new_body
        return node


def _cyclo(node: ast.AST) -> int:
    score = 1
    for child in ast.walk(node):
        if isinstance(child, (ast.If, ast.For, ast.While, ast.ExceptHandler, ast.With)):
            score += 1
        elif isinstance(child, ast.BoolOp):
            score += max(0, len(child.values) - 1)
    return score


class _NoneCompare(ast.NodeTransformer):
    def __init__(self) -> None:
        self.changed = 0

    def visit_Compare(self, node: ast.Compare) -> ast.AST:
        self.generic_visit(node)
        if len(node.ops) != 1 or len(node.comparators) != 1:
            return node
        right = node.comparators[0]
        if not isinstance(right, ast.Constant) or right.value is not None:
            return node
        if isinstance(node.ops[0], ast.Eq):
            node.ops = [ast.Is()]
            self.changed += 1
        elif isinstance(node.ops[0], ast.NotEq):
            node.ops = [ast.IsNot()]
            self.changed += 1
        return node


class _SplitComplex(ast.NodeTransformer):
    def __init__(self, split_at: int) -> None:
        self.split_at = split_at
        self.changed = 0
        self._helpers: list[ast.FunctionDef] = []

    def visit_Module(self, node: ast.Module) -> ast.AST:
        self.generic_visit(node)
        if self._helpers:
            node.body.extend(self._helpers)
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        self.generic_visit(node)
        if self.changed or _cyclo(node) < self.split_at or len(node.body) < 3:
            return node
        last = node.body[-1]
        if not isinstance(last, ast.If):
            return node
        loaded = sorted({
            child.id
            for child in ast.walk(last)
            if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load)
        })
        helper_name = f"_escher_split_{node.name}"
        helper = ast.FunctionDef(
            name=helper_name,
            args=ast.arguments(
                posonlyargs=[],
                args=[ast.arg(arg=name) for name in loaded],
                kwonlyargs=[],
                kw_defaults=[],
                defaults=[],
            ),
            body=[last],
            decorator_list=[],
        )
        call = ast.Expr(
            value=ast.Call(
                func=ast.Name(id=helper_name, ctx=ast.Load()),
                args=[ast.Name(id=name, ctx=ast.Load()) for name in loaded],
                keywords=[],
            )
        )
        # A trailing if that returns must keep returning. Only split when the
        # if does not return or break, so the helper call is equivalent.
        if any(isinstance(child, (ast.Return, ast.Break, ast.Continue, ast.Yield)) for child in ast.walk(last)):
            return node
        node.body = list(node.body[:-1]) + [call]
        self._helpers.append(helper)
        self.changed += 1
        return node


def _assigned_names(node: ast.AST) -> set[str]:
    names = set()
    for child in ast.walk(node):
        if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Store):
            names.add(child.id)
    return names


def _loaded_names(node: ast.AST) -> set[str]:
    names = set()
    for child in ast.walk(node):
        if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load):
            names.add(child.id)
    return names


def _has_escape(node: ast.AST) -> bool:
    return any(
        isinstance(child, (ast.Return, ast.Break, ast.Continue, ast.Yield, ast.YieldFrom))
        for child in ast.walk(node)
    )


class _ExtractBlock(ast.NodeTransformer):
    """Extract one safe nested block from a high-complexity function."""

    def __init__(self, split_at: int) -> None:
        self.split_at = split_at
        self.changed = 0
        self._helpers: list[ast.FunctionDef] = []

    def visit_Module(self, node: ast.Module) -> ast.AST:
        self.generic_visit(node)
        if self._helpers:
            node.body.extend(self._helpers)
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        if self.changed or _cyclo(node) < self.split_at:
            return node
        for index, stmt in enumerate(list(node.body)):
            if not isinstance(stmt, (ast.If, ast.For, ast.While, ast.With)):
                continue
            if _has_escape(stmt):
                continue
            after = node.body[index + 1 :]
            assigned = _assigned_names(stmt)
            later_loads = set()
            for later in after:
                later_loads |= _loaded_names(later)
            if assigned & later_loads:
                continue
            helper_name = f"_escher_extract_{node.name}_{index}"
            params = sorted((_loaded_names(stmt) - assigned) & _function_locals(node))
            helper = ast.FunctionDef(
                name=helper_name,
                args=ast.arguments(
                    posonlyargs=[],
                    args=[ast.arg(arg=name) for name in params],
                    kwonlyargs=[],
                    kw_defaults=[],
                    defaults=[],
                ),
                body=[stmt],
                decorator_list=[],
            )
            call = ast.Expr(
                value=ast.Call(
                    func=ast.Name(id=helper_name, ctx=ast.Load()),
                    args=[ast.Name(id=name, ctx=ast.Load()) for name in params],
                    keywords=[],
                )
            )
            node.body = list(node.body[:index]) + [call] + list(after)
            self._helpers.append(helper)
            self.changed += 1
            return node
        return node


def _comprehension_targets(fn: ast.AST) -> set[str]:
    names = set()
    for child in ast.walk(fn):
        if isinstance(child, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            for generator in child.generators:
                for node in ast.walk(generator.target):
                    if isinstance(node, ast.Name):
                        names.add(node.id)
    return names


def _function_locals(fn: ast.AST) -> set[str]:
    names = set()
    if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
        for arg in list(fn.args.posonlyargs) + list(fn.args.args) + list(fn.args.kwonlyargs):
            names.add(arg.arg)
        if fn.args.vararg:
            names.add(fn.args.vararg.arg)
        if fn.args.kwarg:
            names.add(fn.args.kwarg.arg)
    bound = set(names)
    for child in ast.walk(fn):
        if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Store):
            bound.add(child.id)
        elif isinstance(child, ast.ExceptHandler) and child.name:
            bound.add(child.name)
    # Comprehension targets are not visible at the call site.
    return (bound - _comprehension_targets(fn)) | names


def _line_indent(line: str) -> str:
    return line[: len(line) - len(line.lstrip(" "))]


def _searchable_functions(tree: ast.AST) -> list[ast.FunctionDef]:
    """Top-level functions and methods. Nested functions stay in place."""
    found: list[ast.FunctionDef] = []

    def visit(node: ast.AST, nested: bool) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.FunctionDef):
                if not nested and not child.name.startswith("_escher_"):
                    found.append(child)
                visit(child, True)
            elif isinstance(child, ast.AsyncFunctionDef):
                visit(child, True)
            else:
                visit(child, nested)

    visit(tree, False)
    found.sort(key=lambda fn: (-_cyclo(fn), fn.lineno))
    return found


def _insert_helper(lines: list[str], helper: list[str]) -> list[str]:
    """Put a helper before a module main guard so a running script can call it."""
    if lines and not lines[-1].endswith("\n"):
        lines = list(lines)
        lines[-1] += "\n"
    insert_at = len(lines)
    for index, line in enumerate(lines):
        if line.startswith("if __name__"):
            insert_at = index
            break
    helper_lines = list(helper)
    if helper_lines and not helper_lines[0].startswith("\n"):
        helper_lines.insert(0, "\n")
    if helper_lines and not helper_lines[-1].endswith("\n"):
        helper_lines[-1] += "\n"
    placed = lines[:insert_at] + helper_lines
    if insert_at < len(lines):
        if placed and placed[-1].strip():
            placed.append("\n")
        placed.extend(lines[insert_at:])
    return placed


def _extract_block_source(source: str, split_at: int) -> str | None:
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    for node in _searchable_functions(tree):
        if _cyclo(node) < split_at:
            continue
        for index, stmt in enumerate(node.body):
            if not isinstance(stmt, (ast.If, ast.For, ast.While, ast.With)):
                continue
            if _has_escape(stmt):
                continue
            assigned = _assigned_names(stmt)
            later_loads = set()
            for later in node.body[index + 1 :]:
                later_loads |= _loaded_names(later)
            if assigned & later_loads:
                continue
            start = stmt.lineno - 1
            end = stmt.end_lineno
            block = lines[start:end]
            if not block:
                continue
            indent = _line_indent(block[0])
            helper_name = f"_escher_extract_{node.name}_{node.lineno}_{index}"
            params = sorted((_loaded_names(stmt) - assigned) & _function_locals(node))
            call = f"{indent}{helper_name}({', '.join(params)})\n"
            helper = [f"\ndef {helper_name}({', '.join(params)}):\n"]
            for line in block:
                helper.append("    " + line[len(indent) :] if line.startswith(indent) else "    " + line)
            if not helper[-1].endswith("\n"):
                helper[-1] += "\n"
            new_lines = lines[:start] + [call] + lines[end:]
            return "".join(_insert_helper(new_lines, helper))
    return None


def _split_complex_source(source: str, split_at: int) -> str | None:
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    for node in _searchable_functions(tree):
        if _cyclo(node) < split_at or len(node.body) < 3:
            continue
        last = node.body[-1]
        if not isinstance(last, ast.If) or _has_escape(last):
            continue
        start = last.lineno - 1
        end = last.end_lineno
        block = lines[start:end]
        if not block:
            continue
        indent = _line_indent(block[0])
        helper_name = f"_escher_split_{node.name}_{node.lineno}"
        params = sorted(_loaded_names(last) & _function_locals(node))
        call = f"{indent}{helper_name}({', '.join(params)})\n"
        helper = [f"\ndef {helper_name}({', '.join(params)}):\n"]
        for line in block:
            helper.append("    " + line[len(indent) :] if line.startswith(indent) else "    " + line)
        new_lines = lines[:start] + [call] + lines[end:]
        return "".join(_insert_helper(new_lines, helper))
    return None


def text_clean(source: str) -> str | None:
    lines = source.splitlines()
    cleaned = [line.rstrip() for line in lines]
    result = "\n".join(cleaned)
    if source.endswith("\n") or cleaned:
        result += "\n"
    if result == source:
        return None
    return result


def _apply(source: str, transformer: ast.NodeTransformer) -> str | None:
    tree = ast.parse(source)
    new_tree = transformer.visit(tree)
    ast.fix_missing_locations(new_tree)
    if getattr(transformer, "changed", 0) == 0:
        return None
    return ast.unparse(new_tree) + "\n"


OPERATORS: dict[str, Callable[..., str | None]] = {}


def _offset(source: str, lineno: int, col: int) -> int:
    lines = source.splitlines(keepends=True)
    return sum(len(line) for line in lines[: lineno - 1]) + col


def _mutable_default_source(source: str) -> str | None:
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        positional = list(node.args.posonlyargs) + list(node.args.args)
        defaults = list(node.args.defaults)
        offset = len(positional) - len(defaults)
        chosen = None
        for index, default in enumerate(defaults):
            kind = _mutable_kind(default)
            if kind is None:
                continue
            chosen = (positional[offset + index].arg, kind, default)
            break
        if chosen is None:
            for arg, default in zip(node.args.kwonlyargs, node.args.kw_defaults):
                if default is None:
                    continue
                kind = _mutable_kind(default)
                if kind is None:
                    continue
                chosen = (arg.arg, kind, default)
                break
        if chosen is None:
            continue
        name, kind, default = chosen
        start = _offset(source, default.lineno, default.col_offset)
        end = _offset(source, default.end_lineno, default.end_col_offset)
        body0 = node.body[0]
        insert_at_line = body0.lineno
        if (
            isinstance(body0, ast.Expr)
            and isinstance(body0.value, ast.Constant)
            and isinstance(body0.value.value, str)
            and len(node.body) > 1
        ):
            insert_at_line = node.body[1].lineno
        lines = source.splitlines(keepends=True)
        indent = _line_indent(lines[body0.lineno - 1])
        guard = (
            f"{indent}if {name} is None:\n"
            f"{indent}    {name} = {kind}\n"
        )
        insert_at = sum(len(line) for line in lines[: insert_at_line - 1])
        updated = source[:start] + "None" + source[end:]
        if insert_at >= end:
            insert_at += len("None") - (end - start)
        elif insert_at > start:
            return None
        return updated[:insert_at] + guard + updated[insert_at:]
    return None


def _replace_node_source(source: str, node: ast.AST, new_text: str) -> str:
    start = _offset(source, node.lineno, node.col_offset)
    end = _offset(source, node.end_lineno, node.end_col_offset)
    return source[:start] + new_text + source[end:]


def _bare_except_source(source: str) -> str | None:
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler) and node.type is None:
            lines = source.splitlines(keepends=True)
            line = lines[node.lineno - 1]
            if "except:" not in line:
                return None
            lines[node.lineno - 1] = line.replace("except:", "except Exception:", 1)
            return "".join(lines)
    return None


def _none_compare_source(source: str) -> str | None:
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Compare) or len(node.ops) != 1 or len(node.comparators) != 1:
            continue
        right = node.comparators[0]
        if not isinstance(right, ast.Constant) or right.value is not None:
            continue
        segment = ast.get_source_segment(source, node)
        if segment is None:
            return None
        if isinstance(node.ops[0], ast.Eq) and "==" in segment:
            return _replace_node_source(source, node, segment.replace("==", "is", 1))
        if isinstance(node.ops[0], ast.NotEq) and "!=" in segment:
            return _replace_node_source(source, node, segment.replace("!=", "is not", 1))
    return None


def _unused_local_source(source: str) -> str | None:
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        loaded = {
            child.id
            for child in ast.walk(node)
            if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load)
        }
        for stmt in node.body:
            if (
                isinstance(stmt, ast.Assign)
                and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
                and isinstance(stmt.value, (ast.Constant, ast.Name))
                and stmt.targets[0].id not in loaded
                and not stmt.targets[0].id.startswith("_")
                and stmt.lineno == stmt.end_lineno
            ):
                lines = source.splitlines(keepends=True)
                del lines[stmt.lineno - 1]
                if not lines:
                    return "pass\n"
                return "".join(lines)
    return None


def _unused_import_source(source: str) -> str | None:
    tree = ast.parse(source)
    loaded = {
        node.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
    }
    lines = source.splitlines(keepends=True)
    for node in tree.body:
        if not isinstance(node, (ast.Import, ast.ImportFrom)) or node.lineno != node.end_lineno:
            continue
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            continue
        names = []
        if isinstance(node, ast.Import):
            names = [alias.asname or alias.name.split(".")[0] for alias in node.names]
        else:
            names = [alias.asname or alias.name for alias in node.names if alias.name != "*"]
        if names and all(name not in loaded for name in names):
            del lines[node.lineno - 1]
            return "".join(lines)
    return None


def _return_only_if(stmt: ast.AST) -> bool:
    if not isinstance(stmt, ast.If):
        return False
    if isinstance(stmt.test, ast.Name) and stmt.test.id.startswith("_escher_flag"):
        return False
    if not any(isinstance(child, ast.Return) for child in ast.walk(stmt)):
        return False
    for child in ast.walk(stmt):
        if isinstance(child, (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.NamedExpr, ast.Break, ast.Continue, ast.Yield, ast.YieldFrom, ast.Raise, ast.Delete, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Global, ast.Nonlocal)):
            return False
    return _block_returns_or_ifs(stmt.body) and _block_returns_or_ifs(stmt.orelse)


def _block_returns_or_ifs(body: list[ast.stmt]) -> bool:
    for stmt in body:
        if isinstance(stmt, ast.Return):
            continue
        if isinstance(stmt, ast.If) and _block_returns_or_ifs(stmt.body) and _block_returns_or_ifs(stmt.orelse):
            continue
        if isinstance(stmt, ast.Pass):
            continue
        return False
    return True


class _PackReturns(ast.NodeTransformer):
    def visit_Return(self, node: ast.Return) -> ast.AST:
        value = node.value if node.value is not None else ast.Constant(value=None)
        return ast.Return(value=ast.Tuple(elts=[ast.Constant(value=True), value], ctx=ast.Load()))


def _extract_return_source(source: str, split_at: int) -> str | None:
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    for node in _searchable_functions(tree):
        if _cyclo(node) < split_at:
            continue
        taken = _function_locals(node)
        for index, stmt in enumerate(node.body):
            if not _return_only_if(stmt):
                continue
            flag = f"_escher_flag_{node.lineno}_{index}"
            value = f"_escher_value_{node.lineno}_{index}"
            if flag in taken or value in taken:
                continue
            start = stmt.lineno - 1
            end = stmt.end_lineno
            block = lines[start:end]
            if not block:
                continue
            indent = _line_indent(block[0])
            helper_name = f"_escher_extract_{node.name}_{node.lineno}_{index}"
            params = sorted(_loaded_names(stmt) & taken)
            packed = _PackReturns().visit(ast.parse(textwrap.dedent("".join(block))).body[0])
            ast.fix_missing_locations(packed)
            helper_if = ast.unparse(packed)
            helper = [f"\ndef {helper_name}({', '.join(params)}):\n"]
            for line in helper_if.splitlines():
                helper.append(f"    {line}\n")
            helper.append("    return (False, None)\n")
            call = (
                f"{indent}{flag}, {value} = {helper_name}({', '.join(params)})\n"
                f"{indent}if {flag}:\n"
                f"{indent}    return {value}\n"
            )
            new_lines = lines[:start] + [call] + lines[end:]
            return "".join(_insert_helper(new_lines, helper))
    return None


def apply_operator(name: str, source: str, split_at: int = 8) -> str | None:
    if name == "mutable_default":
        return _mutable_default_source(source)
    if name == "bare_except":
        return _bare_except_source(source)
    if name == "unused_local":
        return _unused_local_source(source)
    if name == "none_compare":
        return _none_compare_source(source)
    if name == "split_complex":
        return _split_complex_source(source, split_at)
    if name == "extract_block":
        return _extract_block_source(source, split_at)
    if name == "extract_return":
        return _extract_return_source(source, split_at)
    if name == "unused_import":
        return _unused_import_source(source)
    if name == "text_clean":
        return text_clean(source)
    raise KeyError(name)
