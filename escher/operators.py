"""General AST operators for Python program fixes."""
from __future__ import annotations

import ast
import textwrap
from typing import Callable

from score import measure_source, quality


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
        if isinstance(child, (ast.If, ast.For, ast.While, ast.ExceptHandler, ast.With, ast.Assert)):
            score += 1
        elif isinstance(child, ast.BoolOp):
            score += max(0, len(child.values) - 1)
        elif isinstance(child, ast.comprehension):
            score += 1 + len(child.ifs)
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
    skip = set()
    for child in ast.walk(node):
        if isinstance(child, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            for generator in child.generators:
                for target in ast.walk(generator.target):
                    if isinstance(target, ast.Name):
                        skip.add(id(target))
    for child in ast.walk(node):
        if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Store) and id(child) not in skip:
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


def _stored_outside_comprehensions(fn: ast.AST) -> set[str]:
    """Names stored where a later call can still see them.

    A comprehension target is local to that comprehension. The same name used
    as a loop target or assignment in the function stays a function local.
    """
    names: set[str] = set()

    def collect(node: ast.AST) -> None:
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            for generator in node.generators:
                collect(generator.iter)
                for cond in generator.ifs:
                    collect(cond)
            if isinstance(node, ast.DictComp):
                collect(node.key)
                collect(node.value)
            else:
                collect(node.elt)
            return
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.add(node.id)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            names.add(node.name)
        for child in ast.iter_child_nodes(node):
            collect(child)

    collect(fn)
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
    # Comprehension-only targets are not visible at the call site.
    return names | _stored_outside_comprehensions(fn)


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
            if _has_escape(stmt) and not (
                isinstance(stmt, (ast.If, ast.With))
                and not any(isinstance(child, (ast.Return, ast.Break, ast.Yield, ast.YieldFrom)) for child in ast.walk(stmt))
                and not _continue_escapes(stmt)
            ):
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


def _has_exit(stmt: ast.AST) -> bool:
    return any(isinstance(child, (ast.Return, ast.Yield, ast.YieldFrom, ast.Break)) for child in ast.walk(stmt))


def _continue_escapes(stmt: ast.AST) -> bool:
    if isinstance(stmt, (ast.For, ast.While)):
        return False

    def walk(node: ast.AST, in_loop: bool) -> bool:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.Continue) and not in_loop:
                return True
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            nested = in_loop or isinstance(child, (ast.For, ast.While, ast.AsyncFor))
            if walk(child, nested):
                return True
        return False

    return walk(stmt, False)


def _assigned_before(fn: ast.FunctionDef, index: int) -> set[str]:
    names = set()
    for stmt in fn.body[:index]:
        if isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name):
                    names.add(target.id)
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
            names.add(stmt.target.id)
    return names


def _definitely_assigned(stmt: ast.AST, name: str) -> bool:
    if isinstance(stmt, ast.Assign):
        return any(isinstance(target, ast.Name) and target.id == name for target in stmt.targets)
    if isinstance(stmt, ast.If) and stmt.orelse:
        return _block_assigns(stmt.body, name) and _block_assigns(stmt.orelse, name)
    if isinstance(stmt, ast.With):
        return _block_assigns(stmt.body, name)
    return False


def _block_assigns(body: list[ast.stmt], name: str) -> bool:
    return any(_definitely_assigned(stmt, name) for stmt in body)


def _free_loads(stmt: ast.AST) -> set[str]:
    free: set[str] = set()
    bound: set[str] = set()

    def visit(node: ast.AST) -> None:
        if isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Load) and node.id not in bound:
                free.add(node.id)
            elif isinstance(node.ctx, ast.Store):
                bound.add(node.id)
            return
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            for generator in node.generators:
                visit(generator.iter)
                for target in ast.walk(generator.target):
                    if isinstance(target, ast.Name):
                        bound.add(target.id)
                for cond in generator.ifs:
                    visit(cond)
            if isinstance(node, ast.DictComp):
                visit(node.key)
                visit(node.value)
            else:
                visit(node.elt)
            return
        if isinstance(node, (ast.For, ast.While)):
            if isinstance(node, ast.For):
                visit(node.iter)
                for target in ast.walk(node.target):
                    if isinstance(target, ast.Name):
                        bound.add(target.id)
            else:
                visit(node.test)
            for child in list(node.body) + list(node.orelse):
                visit(child)
            return
        for child in ast.iter_child_nodes(node):
            visit(child)

    visit(stmt)
    return free


def _later_live_loads(fn: ast.FunctionDef, index: int) -> set[str]:
    live: set[str] = set()
    killed: set[str] = set()
    for stmt in fn.body[index + 1 :]:
        live |= _free_loads(stmt) - killed
        if isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name) and target.id not in _free_loads(stmt.value):
                    killed.add(target.id)
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
            if stmt.target.id not in _free_loads(stmt.value):
                killed.add(stmt.target.id)
    return live


def _state_candidate(fn: ast.FunctionDef, index: int, stmt: ast.stmt, want_continue: bool) -> tuple[list[str], list[str]] | None:
    if not isinstance(stmt, (ast.If, ast.For, ast.While, ast.With)):
        return None
    if isinstance(stmt, (ast.For, ast.While)):
        if any(isinstance(child, (ast.Return, ast.Yield, ast.YieldFrom)) for child in ast.walk(stmt)):
            return None
    elif _has_exit(stmt) or _continue_escapes(stmt):
        return None
    has_continue = any(isinstance(child, ast.Continue) for child in ast.walk(stmt))
    if want_continue and not (isinstance(stmt, (ast.For, ast.While)) and has_continue):
        return None
    if not want_continue and _continue_escapes(stmt):
        return None
    later = _later_live_loads(fn, index)
    returned = sorted(_assigned_names(stmt) & later)
    if not returned and not want_continue:
        return None
    locals_ = _function_locals(fn)
    args = {arg.arg for arg in list(fn.args.posonlyargs) + list(fn.args.args) + list(fn.args.kwonlyargs)}
    before = _assigned_before(fn, index) | args
    loaded = _loaded_names(stmt)
    kept_returns = []
    for name in returned:
        if name not in locals_:
            return None
        if _definitely_assigned(stmt, name) or name in before:
            kept_returns.append(name)
            continue
        # A loop target or a maybe-unbound local cannot be returned.
        return None
    returned = kept_returns
    params = sorted(name for name in (loaded | set(returned)) if name in before)
    for name in params:
        if name not in before:
            return None
    return params, returned


def _extract_state_source(source: str, split_at: int, want_continue: bool) -> str | None:
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    for node in _searchable_functions(tree):
        if _cyclo(node) < split_at:
            continue
        for index, stmt in enumerate(node.body):
            chosen = _state_candidate(node, index, stmt, want_continue)
            if chosen is None:
                continue
            params, returned = chosen
            start = stmt.lineno - 1
            end = stmt.end_lineno
            block = lines[start:end]
            if not block:
                continue
            indent = _line_indent(block[0])
            helper_name = f"_escher_extract_{node.name}_{node.lineno}_{index}"
            if not returned:
                call = f"{indent}{helper_name}({', '.join(params)})\n"
            elif len(returned) == 1:
                call = f"{indent}{returned[0]} = {helper_name}({', '.join(params)})\n"
            else:
                call = f"{indent}{', '.join(returned)} = {helper_name}({', '.join(params)})\n"
            helper = [f"\ndef {helper_name}({', '.join(params)}):\n"]
            for line in block:
                helper.append("    " + line[len(indent) :] if line.startswith(indent) else "    " + line)
            if not helper[-1].endswith("\n"):
                helper[-1] += "\n"
            if returned:
                helper.append(f"    return {', '.join(returned)}\n")
            new_lines = lines[:start] + [call] + lines[end:]
            candidate = "".join(_insert_helper(new_lines, helper))
            try:
                ast.parse(candidate)
            except SyntaxError:
                continue
            return candidate
    return None


class _PackLoopReturns(ast.NodeTransformer):
    def __init__(self, state: list[str]) -> None:
        self.state = state

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        return node

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
        return node

    def visit_Return(self, node: ast.Return) -> ast.AST:
        value = node.value if node.value is not None else ast.Constant(value=None)
        elts = [ast.Constant(value=True), value] + [ast.Name(id=name, ctx=ast.Load()) for name in self.state]
        return ast.Return(value=ast.Tuple(elts=elts, ctx=ast.Load()))


def _extract_loop_return_source(source: str, split_at: int) -> str | None:
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    for node in _searchable_functions(tree):
        if _cyclo(node) < split_at:
            continue
        for index, stmt in enumerate(node.body):
            if not isinstance(stmt, (ast.For, ast.While)):
                continue
            if not any(isinstance(child, ast.Return) for child in ast.walk(stmt)):
                continue
            if any(isinstance(child, (ast.Yield, ast.YieldFrom, ast.FunctionDef, ast.AsyncFunctionDef)) for child in ast.walk(stmt)):
                continue
            chosen = _state_candidate(node, index, stmt, False)
            # A returning loop is refused by _state_candidate. Reuse its binding rules directly.
            later = _later_live_loads(node, index)
            state = sorted(name for name in (_assigned_names(stmt) & later) if name in (_assigned_before(node, index) | {arg.arg for arg in node.args.args}))
            args = {arg.arg for arg in list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs)}
            before = _assigned_before(node, index) | args
            if any(name not in before for name in state):
                continue
            params = sorted(name for name in (_loaded_names(stmt) | set(state)) if name in before)
            flag = f"_escher_flag_{node.lineno}_{index}"
            value = f"_escher_value_{node.lineno}_{index}"
            if flag in before or value in before:
                continue
            start = stmt.lineno - 1
            end = stmt.end_lineno
            block = lines[start:end]
            if not block:
                continue
            indent = _line_indent(block[0])
            helper_name = f"_escher_extract_{node.name}_{node.lineno}_{index}"
            packed = _PackLoopReturns(state).visit(ast.parse(textwrap.dedent("".join(block))).body[0])
            ast.fix_missing_locations(packed)
            helper_loop = ast.unparse(packed)
            helper = [f"\ndef {helper_name}({', '.join(params)}):\n"]
            for line in helper_loop.splitlines():
                helper.append(f"    {line}\n")
            finish = [ "False", "None"] + state
            helper.append(f"    return ({', '.join(finish)})\n")
            targets = [flag, value] + state
            call = (
                f"{indent}{', '.join(targets)} = {helper_name}({', '.join(params)})\n"
                f"{indent}if {flag}:\n"
                f"{indent}    return {value}\n"
            )
            new_lines = lines[:start] + [call] + lines[end:]
            candidate = "".join(_insert_helper(new_lines, helper))
            try:
                ast.parse(candidate)
            except SyntaxError:
                continue
            return candidate
    return None


class _PackLoopControl(ast.NodeTransformer):
    """Turn continue, break, and return that belong to one loop into a status tuple."""

    def __init__(self, state: list[str]) -> None:
        self.state = state
        self.loop_depth = 0

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        return node

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
        return node

    def _status(self, action: str, value: ast.AST) -> ast.Return:
        elts = [ast.Constant(value=action), value] + [ast.Name(id=name, ctx=ast.Load()) for name in self.state]
        return ast.Return(value=ast.Tuple(elts=elts, ctx=ast.Load()))

    def visit_For(self, node: ast.For) -> ast.AST:
        self.loop_depth += 1
        self.generic_visit(node)
        self.loop_depth -= 1
        return node

    def visit_While(self, node: ast.While) -> ast.AST:
        self.loop_depth += 1
        self.generic_visit(node)
        self.loop_depth -= 1
        return node

    def visit_Continue(self, node: ast.Continue) -> ast.AST:
        if self.loop_depth:
            return node
        return self._status("next", ast.Constant(value=None))

    def visit_Break(self, node: ast.Break) -> ast.AST:
        if self.loop_depth:
            return node
        return self._status("break", ast.Constant(value=None))

    def visit_Return(self, node: ast.Return) -> ast.AST:
        value = node.value if node.value is not None else ast.Constant(value=None)
        return self._status("return", value)


def _reads_before_assign(body: list[ast.stmt]) -> set[str]:
    """Names a loop body reads before that same iteration assigns them."""
    assigned: set[str] = set()
    incoming: set[str] = set()

    def visit(node: ast.AST) -> None:
        if isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Load) and node.id not in assigned:
                incoming.add(node.id)
            elif isinstance(node.ctx, ast.Store):
                assigned.add(node.id)
            return
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            for generator in node.generators:
                visit(generator.iter)
            return
        for child in ast.iter_child_nodes(node):
            visit(child)

    for stmt in body:
        visit(stmt)
    return incoming


def _extract_loop_body_source(source: str, split_at: int) -> str | None:
    """Move one for-loop body into a helper that reports continue, break, and return."""
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    best = None
    baseline = measure_source(source, split_at)
    before = quality({**baseline, "python_files": 1, "text_defects": 0}, True)
    for fn in _split_targets(tree):
        if _cyclo(fn) < split_at:
            continue
        args = {arg.arg for arg in list(fn.args.posonlyargs) + list(fn.args.args) + list(fn.args.kwonlyargs)}
        locals_ = _function_locals(fn) | args
        for index, stmt in enumerate(fn.body):
            if not isinstance(stmt, ast.For) or not isinstance(stmt.target, ast.Name):
                continue
            if any(isinstance(child, (ast.Yield, ast.YieldFrom, ast.FunctionDef, ast.AsyncFunctionDef)) for child in ast.walk(stmt)):
                continue
            if _cyclo(stmt) < 3:
                continue
            target = stmt.target.id
            assigned = _assigned_names(stmt)
            later = _later_live_loads(fn, index)
            incoming_reads = _reads_before_assign(stmt.body)
            before_names = _assigned_before(fn, index) | args | {target}
            if any(name not in before_names for name in incoming_reads if name in locals_):
                continue
            # Names read before this iteration assigns them, or read after the loop, must come back out.
            state = sorted(
                name for name in assigned
                if name != target and name in locals_ and (name in later or name in incoming_reads)
            )
            if any(name not in before_names and name not in incoming_reads for name in state):
                continue
            params = sorted(name for name in (incoming_reads | set(state) | {target}) if name in before_names or name == target)
            action = f"_escher_action_{fn.lineno}_{index}"
            value = f"_escher_value_{fn.lineno}_{index}"
            if action in locals_ or value in locals_:
                continue
            start = stmt.lineno - 1
            end = stmt.end_lineno
            block = lines[start:end]
            if not block:
                continue
            body_line = lines[stmt.body[0].lineno - 1]
            indent = _line_indent(body_line)
            helper_name = f"_escher_loop_{fn.name}_{stmt.lineno}"
            try:
                parsed_loop = ast.parse(textwrap.dedent("".join(block))).body[0]
            except SyntaxError:
                continue
            packer = _PackLoopControl(state)
            packed_body = []
            for item in parsed_loop.body:
                packed = packer.visit(item)
                ast.fix_missing_locations(packed)
                packed_body.append(packed)
            body_lines = []
            for item in packed_body:
                body_lines.extend(ast.unparse(item).splitlines())
            helper = [f"\ndef {helper_name}({', '.join(params)}):\n"]
            for line in body_lines:
                helper.append(f"    {line}\n")
            finish = ['"next"', "None"] + state
            helper.append(f"    return ({', '.join(finish)})\n")
            targets = [action, value] + state
            call_args = []
            for name in params:
                call_args.append(name)
            call = (
                f"{indent}{', '.join(targets)} = {helper_name}({', '.join(call_args)})\n"
                f"{indent}if {action} == \"return\":\n"
                f"{indent}    return {value}\n"
                f"{indent}if {action} == \"break\":\n"
                f"{indent}    break\n"
            )
            # Keep the original for-header and else, and replace only the body.
            header = lines[stmt.lineno - 1]
            new_loop = [header, call]
            if stmt.orelse:
                else_start = stmt.orelse[0].lineno - 1
                new_loop.append(f"{indent}else:\n")
                new_loop.extend(lines[else_start:stmt.end_lineno])
            candidate = "".join(_insert_helper(lines[: stmt.lineno - 1] + new_loop + lines[stmt.end_lineno :], helper))
            try:
                ast.parse(candidate)
            except SyntaxError:
                continue
            if not _helpers_are_bound(candidate):
                continue
            measured = measure_source(candidate, split_at)
            scored = quality({**measured, "python_files": 1, "text_defects": 0}, True)
            rank = (-scored, measured["high_complexity"], measured["max_cyclomatic"])
            if best is None or rank < best[0]:
                best = (rank, candidate, scored)
    if best is None:
        return None
    candidate = best[1]
    if best[2] >= before + 0.01:
        return candidate
    # The loop helper can stay above the threshold. Split it before scoring the rewrite.
    current = candidate
    for _ in range(6):
        nxt = _extract_inner_source(current, split_at, lookahead=False)
        if not nxt:
            break
        current = nxt
        measured = measure_source(current, split_at)
        if quality({**measured, "python_files": 1, "text_defects": 0}, True) >= before + 0.01:
            return current
    return None


def _split_targets(tree: ast.AST) -> list[ast.FunctionDef]:
    """Module-level functions and methods. Nested functions keep their closure."""
    found: list[ast.FunctionDef] = []

    def visit(node: ast.AST, nested: bool) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.FunctionDef):
                if not nested:
                    found.append(child)
                visit(child, True)
            elif isinstance(child, ast.AsyncFunctionDef):
                visit(child, True)
            else:
                visit(child, nested)

    visit(tree, False)
    found.sort(key=lambda fn: (-_cyclo(fn), fn.lineno))
    return found


def _stmt_has(stmt: ast.AST, kinds: tuple) -> bool:
    return any(isinstance(child, kinds) for child in ast.walk(stmt))


def _render_helper(name: str, params: list[str], block_lines: list[str], indent: str, trailer: str | None) -> list[str]:
    helper = [f"\ndef {name}({', '.join(params)}):\n"]
    for line in block_lines:
        helper.append("    " + line[len(indent):] if line.startswith(indent) else "    " + line)
    if helper and not helper[-1].endswith("\n"):
        helper[-1] += "\n"
    if trailer:
        helper.append(trailer)
    return helper


def _split_function_source(source: str, split_at: int) -> str | None:
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    for node in _split_targets(tree):
        original = _cyclo(node)
        if original < split_at or len(node.body) < 2:
            continue
        args = {arg.arg for arg in list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs)}
        best = None
        for cut in range(1, len(node.body)):
            candidate = _try_split_cut(source, lines, node, cut, split_at, original, args)
            if candidate is None:
                continue
            measured = measure_source(candidate, split_at)
            high = measured["high_complexity"]
            worst = measured["max_cyclomatic"]
            rank = (high, worst, -quality({**measured, "python_files": 1, "text_defects": 0}, True))
            if best is None or rank < best[0]:
                best = (rank, candidate)
        if best is not None:
            return best[1]
    return None


def _try_split_cut(source: str, lines: list[str], node: ast.FunctionDef, cut: int, split_at: int, original: int, args: set[str]) -> str | None:
    prefix = node.body[:cut]
    suffix = node.body[cut:]
    if any(_stmt_has(stmt, (ast.Break, ast.Continue, ast.Yield, ast.YieldFrom)) for stmt in prefix):
        return None
    start = prefix[0].lineno - 1
    end = prefix[-1].end_lineno
    block = lines[start:end]
    if not block:
        return None
    indent = _line_indent(block[0])
    returns = any(_stmt_has(stmt, (ast.Return,)) for stmt in prefix)
    live = set()
    for stmt in suffix:
        live |= _free_loads(stmt)
    assigned = set()
    needed = set()
    for stmt in prefix:
        assigned |= _assigned_names(stmt)
        needed |= _free_loads(stmt)
    state = sorted(assigned & live)
    # Only arguments are bound before the prefix. Locals assigned inside it are returned, not passed in.
    params = sorted(needed & args)
    if returns and any(name not in args for name in state):
        return None
    helper_name = f"_escher_split_{node.name}_{node.lineno}_{cut}"
    if returns:
        flag = f"_escher_flag_{node.lineno}_{cut}"
        value = f"_escher_value_{node.lineno}_{cut}"
        try:
            prefix_tree = ast.parse(textwrap.dedent("".join(block)))
        except SyntaxError:
            return None
        packed = _PackLoopReturns(state).visit(prefix_tree)
        ast.fix_missing_locations(packed)
        helper = [f"\ndef {helper_name}({', '.join(params)}):\n"]
        for line in ast.unparse(packed).splitlines():
            helper.append(f"    {line}\n")
        finish = ["False", "None"] + state
        helper.append(f"    return ({', '.join(finish)})\n")
        targets = [flag, value] + state
        call = (
            f"{indent}{', '.join(targets)} = {helper_name}({', '.join(params)})\n"
            f"{indent}if {flag}:\n"
            f"{indent}    return {value}\n"
        )
    else:
        trailer = None
        call_left = ""
        if len(state) == 1:
            trailer = f"    return {state[0]}\n"
            call_left = f"{state[0]} = "
        elif state:
            trailer = f"    return {', '.join(state)}\n"
            call_left = f"{', '.join(state)} = "
        helper = _render_helper(helper_name, params, block, indent, trailer)
        call = f"{indent}{call_left}{helper_name}({', '.join(params)})\n"
    candidate = "".join(_insert_helper(lines[:start] + [call] + lines[end:], helper))
    try:
        new_tree = ast.parse(candidate)
    except SyntaxError:
        return None
    pieces = [
        item for item in ast.walk(new_tree)
        if isinstance(item, ast.FunctionDef) and item.name in {node.name, helper_name}
    ]
    if len(pieces) < 2 or max(_cyclo(item) for item in pieces) >= original:
        return None
    return candidate


def _extract_tail_source(source: str, split_at: int) -> str | None:
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    best = None
    baseline_high = measure_source(source, split_at)["high_complexity"]
    for node in _split_targets(tree):
        if _cyclo(node) < split_at or len(node.body) < 3:
            continue
        args = {arg.arg for arg in list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs)}
        assigned = set(args)
        for cut in range(1, len(node.body)):
            assigned |= _assigned_names(node.body[cut - 1])
            prefix = node.body[:cut]
            suffix = node.body[cut:]
            if not any(_stmt_has(stmt, (ast.Return,)) for stmt in prefix):
                continue
            if any(_stmt_has(stmt, (ast.Break, ast.Continue, ast.Yield, ast.YieldFrom)) for stmt in suffix):
                continue
            start = suffix[0].lineno - 1
            end = suffix[-1].end_lineno
            block = lines[start:end]
            if not block:
                continue
            indent = _line_indent(block[0])
            needed = set()
            for stmt in suffix:
                needed |= _free_loads(stmt)
            params = sorted(name for name in needed if name in assigned)
            if any(name not in assigned and name not in args for name in needed if name in _function_locals(node)):
                continue
            helper_name = f"_escher_tail_{node.name}_{node.lineno}_{cut}"
            helper = _render_helper(helper_name, params, block, indent, None)
            if not any(isinstance(stmt, ast.Return) for stmt in suffix):
                helper.append("    return None\n")
            call = f"{indent}return {helper_name}({', '.join(params)})\n"
            candidate = "".join(_insert_helper(lines[:start] + [call] + lines[end:], helper))
            try:
                ast.parse(candidate)
            except SyntaxError:
                continue
            high = measure_source(candidate, split_at)["high_complexity"]
            worst = measure_source(candidate, split_at)["max_cyclomatic"]
            rank = (high, worst)
            if best is None or rank < best[0]:
                best = (rank, candidate)
    return None if best is None else best[1]


def _extract_inner_source(source: str, split_at: int, lookahead: bool = True) -> str | None:
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    found: list[tuple[tuple, str, float]] = []
    baseline = measure_source(source, split_at)
    before = quality({**baseline, "python_files": 1, "text_defects": 0}, True)
    for fn in _split_targets(tree):
        if _cyclo(fn) < split_at:
            continue
        locals_ = _function_locals(fn) | {arg.arg for arg in fn.args.args}
        nested_nodes = set()
        for child in ast.walk(fn):
            if isinstance(child, ast.FunctionDef) and child is not fn:
                nested_nodes.update(id(item) for item in ast.walk(child))
        for node in ast.walk(fn):
            if node is fn or not isinstance(node, ast.If) or id(node) in nested_nodes:
                continue
            if _cyclo(node) < 3:
                continue
            if any(isinstance(child, (ast.Break, ast.Continue, ast.Yield, ast.YieldFrom)) for child in ast.walk(node)):
                continue
            start = node.lineno - 1
            end = node.end_lineno
            block = lines[start:end]
            if not block:
                continue
            indent = _line_indent(block[0])
            returns = any(isinstance(child, ast.Return) for child in ast.walk(node))
            assigned = _assigned_names(node)
            later = set()
            for other in ast.walk(fn):
                if isinstance(other, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and other is not fn:
                    continue
                if isinstance(other, ast.stmt) and getattr(other, "lineno", 0) > (node.end_lineno or 0):
                    later |= _free_loads(other)
            state = sorted(assigned & later)
            unsafe_state = False
            if not returns:
                for name in state:
                    if node.orelse:
                        if not (_block_assigns(node.body, name) and _block_assigns(node.orelse, name)):
                            unsafe_state = True
                            break
                    elif not _block_assigns(node.body, name) and name not in _free_loads(node):
                        unsafe_state = True
                        break
            if unsafe_state:
                continue
            # A name the block may leave unchanged has to come in with its prior value.
            incoming = {name for name in state if not _definitely_assigned(node, name)}
            params = sorted((_free_loads(node) | incoming) & locals_)
            helper_name = f"_escher_inner_{fn.name}_{node.lineno}"
            if returns:
                flag = f"_escher_flag_{fn.lineno}_{node.lineno}"
                value = f"_escher_value_{fn.lineno}_{node.lineno}"
                try:
                    packed = _PackLoopReturns([]).visit(ast.parse(textwrap.dedent("".join(block))))
                except SyntaxError:
                    continue
                ast.fix_missing_locations(packed)
                helper = [f"\ndef {helper_name}({', '.join(params)}):\n"]
                for line in ast.unparse(packed).splitlines():
                    helper.append(f"    {line}\n")
                helper.append("    return (False, None)\n")
                call = (
                    f"{indent}{flag}, {value} = {helper_name}({', '.join(params)})\n"
                    f"{indent}if {flag}:\n"
                    f"{indent}    return {value}\n"
                )
            else:
                trailer = None
                call_left = ""
                if len(state) == 1:
                    trailer = f"    return {state[0]}\n"
                    call_left = f"{state[0]} = "
                elif state:
                    trailer = f"    return {', '.join(state)}\n"
                    call_left = f"{', '.join(state)} = "
                helper = _render_helper(helper_name, params, block, indent, trailer)
                call = f"{indent}{call_left}{helper_name}({', '.join(params)})\n"
            candidate = "".join(_insert_helper(lines[:start] + [call] + lines[end:], helper))
            try:
                ast.parse(candidate)
            except SyntaxError:
                continue
            measured = measure_source(candidate, split_at)
            scored = quality({**measured, "python_files": 1, "text_defects": 0}, True)
            new_fn = next((item for item in ast.walk(ast.parse(candidate)) if isinstance(item, ast.FunctionDef) and item.name == fn.name), None)
            if new_fn is None or _cyclo(new_fn) >= _cyclo(fn):
                continue
            # A single extract can leave a helper still at the threshold. The chain
            # keeps going and returns the rewrite only when file quality rises.
            rank = (-scored, measured["high_complexity"], measured["max_cyclomatic"])
            found.append((rank, candidate, scored))
    if not found:
        return None
    found.sort(key=lambda item: item[0])
    if found[0][2] >= before + 0.01 or not lookahead:
        return found[0][1]
    # Check the closest losing rewrites first, and stop at the first follow-up
    # that raises quality. Scanning every candidate made the harness time out.
    for _rank, candidate, _scored in found[:6]:
        nxt = _extract_inner_source(candidate, split_at, lookahead=False)
        if not nxt:
            continue
        measured = measure_source(nxt, split_at)
        scored = quality({**measured, "python_files": 1, "text_defects": 0}, True)
        if scored >= before + 0.01:
            return candidate
    return found[0][1]


def _chain_until_high_drops(source: str, split_at: int, rewriter) -> str | None:
    baseline = measure_source(source, split_at)["high_complexity"]
    current = source
    changed = False
    for _ in range(6):
        nxt = rewriter(current, split_at)
        if not nxt or nxt == current:
            break
        current = nxt
        changed = True
        measured = measure_source(current, split_at)
        if quality({**measured, "python_files": 1, "text_defects": 0}, True) >= quality({**measure_source(source, split_at), "python_files": 1, "text_defects": 0}, True) + 0.01:
            return current
    if not changed:
        return None
    measured = measure_source(current, split_at)
    if quality({**measured, "python_files": 1, "text_defects": 0}, True) >= quality({**measure_source(source, split_at), "python_files": 1, "text_defects": 0}, True) + 0.01:
        return current
    return None


def _module_bound_names(tree: ast.AST) -> set[str]:
    names = set(dir(__builtins__)) if not isinstance(__builtins__, dict) else set(__builtins__)
    names.update({"__name__", "__file__", "__doc__"})
    body = tree.body if isinstance(tree, ast.Module) else []
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    names.add(target.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name != "*":
                    names.add(alias.asname or alias.name)
    return names


def _helper_missing_names(fn: ast.AST, known: set[str]) -> set[str]:
    """Names a helper reads that are not parameters, locals, or module names.

    A comprehension target is bound inside that comprehension, so a load of
    that target is not a missing helper argument.
    """
    params = {arg.arg for arg in list(fn.args.posonlyargs) + list(fn.args.args) + list(fn.args.kwonlyargs)}
    if fn.args.vararg:
        params.add(fn.args.vararg.arg)
    if fn.args.kwarg:
        params.add(fn.args.kwarg.arg)
    stored = _stored_outside_comprehensions(fn)
    missing: set[str] = set()

    def collect(node: ast.AST, bound: set[str]) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node is not fn:
            return
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            inner = set(bound)
            for generator in node.generators:
                collect(generator.iter, inner)
                for target in ast.walk(generator.target):
                    if isinstance(target, ast.Name):
                        inner.add(target.id)
                for cond in generator.ifs:
                    collect(cond, inner)
            if isinstance(node, ast.DictComp):
                collect(node.key, inner)
                collect(node.value, inner)
            else:
                collect(node.elt, inner)
            return
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id not in bound:
            missing.add(node.id)
        for child in ast.iter_child_nodes(node):
            collect(child, bound)

    collect(fn, params | stored | known)
    return missing


def _helpers_are_bound(source: str) -> bool:
    """Reject a rewrite whose helper reads a name the call site never passed."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return False
    known = _module_bound_names(tree)
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if not node.name.startswith("_escher_"):
            continue
        if _helper_missing_names(node, known):
            return False
    return True


def apply_operator(name: str, source: str, split_at: int = 8) -> str | None:
    candidate = _apply_operator(name, source, split_at)
    if not candidate or candidate == source:
        return candidate
    try:
        ast.parse(source)
    except SyntaxError:
        return candidate
    if not _helpers_are_bound(candidate):
        return None
    return candidate


def _apply_operator(name: str, source: str, split_at: int = 8) -> str | None:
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
    if name == "extract_state":
        return _extract_state_source(source, split_at, False)
    if name == "extract_continue":
        return _extract_state_source(source, split_at, True)
    if name == "extract_loop_return":
        return _extract_loop_return_source(source, split_at)
    if name == "split_function":
        return _chain_until_high_drops(source, split_at, _split_function_source)
    if name == "extract_tail":
        return _chain_until_high_drops(source, split_at, _extract_tail_source)
    if name == "extract_inner":
        return _chain_until_high_drops(source, split_at, _extract_inner_source)
    if name == "extract_loop_body":
        return _extract_loop_body_source(source, split_at)
    if name == "unused_import":
        return _unused_import_source(source)
    if name == "text_clean":
        return text_clean(source)
    raise KeyError(name)
