"""General AST operators for Python program fixes."""
from __future__ import annotations

import ast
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


def _function_locals(fn: ast.AST) -> set[str]:
    names = set()
    if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
        for arg in list(fn.args.posonlyargs) + list(fn.args.args) + list(fn.args.kwonlyargs):
            names.add(arg.arg)
        if fn.args.vararg:
            names.add(fn.args.vararg.arg)
        if fn.args.kwarg:
            names.add(fn.args.kwarg.arg)
    for child in ast.walk(fn):
        if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Store):
            names.add(child.id)
    return names


def _line_indent(line: str) -> str:
    return line[: len(line) - len(line.lstrip(" "))]


def _extract_block_source(source: str, split_at: int) -> str | None:
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef) or _cyclo(node) < split_at:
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
            helper_name = f"_escher_extract_{node.name}_{index}"
            params = sorted((_loaded_names(stmt) - assigned) & _function_locals(node))
            call = f"{indent}{helper_name}({', '.join(params)})\n"
            helper = [f"\ndef {helper_name}({', '.join(params)}):\n"]
            for line in block:
                helper.append("    " + line[len(indent) :] if line.startswith(indent) else "    " + line)
            if not helper[-1].endswith("\n"):
                helper[-1] += "\n"
            new_lines = lines[:start] + [call] + lines[end:]
            if new_lines and not new_lines[-1].endswith("\n"):
                new_lines[-1] += "\n"
            return "".join(new_lines + helper)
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


def apply_operator(name: str, source: str, split_at: int = 8) -> str | None:
    if name == "mutable_default":
        return _apply(source, _MutableDefault())
    if name == "bare_except":
        return _apply(source, _BareExcept())
    if name == "unused_local":
        return _apply(source, _UnusedLocal())
    if name == "none_compare":
        return _apply(source, _NoneCompare())
    if name == "split_complex":
        return _apply(source, _SplitComplex(split_at))
    if name == "extract_block":
        return _extract_block_source(source, split_at)
    if name == "text_clean":
        return text_clean(source)
    raise KeyError(name)
