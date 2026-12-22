"""Static source index for the two upstream distributions. Never imports inspected code.

Names are resolved through lexical definitions, explicit imports, simple aliases and
known constructors. A call edge is a static candidate, never a runtime observation.
Unknown, external and dynamically dispatched Python calls are retained at their sites.
"""

from __future__ import annotations

import ast
import re
import textwrap
import tokenize
from collections import defaultdict
from dataclasses import dataclass, field
from importlib.util import resolve_name
from typing import TYPE_CHECKING, Any

from ._native import index_native
from ._references import notebook_python, read_notebook, references_in_docs, sphinx_targets
from .phases import PHASES, classify

if TYPE_CHECKING:
    from pathlib import Path

type Resolution = tuple[int, bool]
type Trail = frozenset[tuple[_Scope, str]]
type Definition = ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef


PY = {".py", ".pyi"}
NATIVE = {".cpp", ".hpp", ".cc", ".c", ".h", ".cxx", ".hxx"}
TEXT = PY | {
    ".md",
    ".mdx",
    ".rst",
    ".txt",
    ".ipynb",
    ".js",
    ".mjs",
    ".ts",
    ".css",
    ".toml",
    ".yaml",
    ".yml",
    ".html",
    ".bib",
}
REGISTER = {"register", "delayed_register", "multi_register", "register_factory"}
REGIONS = {
    "tests": "test",
    "examples": "example",
    "docs": "doc",
    "tutorials": "example",
    "experiments": "experiment",
}


def _read(path: Path) -> str:
    if path.suffix in PY:
        with tokenize.open(path) as handle:
            return handle.read()
    data = path.read_bytes()
    if b"\x00" in data:
        message = "Binary input is not a source file."
        raise ValueError(message)
    return data.decode("utf-8-sig")


def _signature(node: Definition) -> str:
    params = getattr(node, "type_params", [])
    head = node.name + ("[" + ", ".join(map(ast.unparse, params)) + "]" if params else "")
    if isinstance(node, ast.ClassDef):
        args = ", ".join(map(ast.unparse, node.bases + node.keywords))
        return f"class {head}" + (f"({args})" if args else "")
    prefix = "async " if isinstance(node, ast.AsyncFunctionDef) else ""
    ret = " -> " + ast.unparse(node.returns) if node.returns else ""
    return f"{prefix}def {head}({ast.unparse(node.args)}){ret}"


def _short(expr: ast.AST) -> str:
    while isinstance(expr, ast.Subscript):
        expr = expr.value
    return getattr(expr, "id", getattr(expr, "attr", ""))


def _details(node: Definition | ast.Module) -> str:
    doc = ast.get_docstring(node) or ""
    return " ".join(doc.partition("\n\n")[0].split())


@dataclass(eq=False)
class _Scope:
    """Lexical bindings collected before the resolution pass."""

    nid: int
    parent: _Scope | None
    kind: str
    names: dict[str, list[int | str | Resolution | ast.expr | None]] = field(
        default_factory=lambda: defaultdict(list)
    )
    exports: set[str] | None = None

    def lexical(self, name: str) -> _Scope | None:
        outer: _Scope | None = self
        while outer:
            if name in outer.names:
                return outer
            outer = outer.parent
            while outer and outer.kind == "class":
                outer = outer.parent
        return None


class _Scan(ast.NodeVisitor):
    """Save lexical names before resolving references, including forward imports."""

    def __init__(self, index: _Index, package: str, fid: int, root: _Scope | None = None) -> None:
        self.idx = index
        self.package, self.fid = package, fid
        self.scope = root or _Scope(-1, None, "module")
        self.production = root is not None
        self.sites: list[tuple[_Scope, ast.expr]] = []
        self.imports: list[tuple[_Scope, str, str, str, int, bool]] = []
        self.bases: list[tuple[int, _Scope, ast.expr]] = []
        self.aliases: list[tuple[_Scope, str, ast.expr | None, int]] = []
        self.decorators: list[tuple[int, _Scope, ast.expr, int]] = []

    def definition(self, node: Definition) -> None:
        outer = self.scope
        is_class = isinstance(node, ast.ClassDef)
        kind = "class" if is_class else "method" if outer.kind == "class" else "function"
        if self.production:
            q = self.idx.nodes[outer.nid]["q"] + "." + node.name
            nid = self.idx.add(
                q,
                kind,
                self.fid,
                node.lineno,
                node.end_lineno,
                outer.nid,
                _signature(node),
                _details(node),
            )
            if node.decorator_list:
                # Links keep the def/class line. Source excerpts include decorators.
                self.idx.nodes[nid]["start"] = node.decorator_list[0].lineno
            if isinstance(node, ast.ClassDef):
                if any(_short(b) == "Protocol" for b in node.bases):
                    self.idx.protocols.add(nid)
                if any(_short(b) == "ABC" for b in node.bases) or any(
                    k.arg == "metaclass" and _short(k.value) == "ABCMeta" for k in node.keywords
                ):
                    self.idx.abcs.add(nid)
                for d in node.decorator_list:
                    if (
                        isinstance(d, ast.Call)
                        and _short(d.func) == "dataclass"
                        and any(
                            k.arg == "slots"
                            and isinstance(k.value, ast.Constant)
                            and k.value.value is True
                            for k in d.keywords
                        )
                    ):
                        self.idx.slotted.add(nid)
                self.bases.extend((nid, outer, b) for b in node.bases)
            elif any(
                _short(d)
                in {
                    "abstractmethod",
                    "abstractclassmethod",
                    "abstractstaticmethod",
                    "abstractproperty",
                }
                for d in node.decorator_list
            ):
                self.idx.nodes[nid]["abstract"] = True
            if any(_short(d) == "overload" for d in node.decorator_list):
                self.idx.stubs.add(nid)
            if any(
                _short(d) in {"property", "cached_property", "abstractproperty"}
                for d in node.decorator_list
            ):
                self.idx.properties.add(nid)
                self.idx.nodes[nid]["property"] = True
            for dec in node.decorator_list:
                head = dec.func if isinstance(dec, ast.Call) else dec
                if isinstance(head, ast.Attribute) and head.attr in REGISTER:
                    self.decorators.append((nid, outer, head.value, dec.lineno))
            outer.names[node.name].append(nid)
        else:
            nid = -1
            outer.names[node.name].append(None)
        # Decorators, defaults and bases evaluate in the enclosing scope.
        for key, value in ast.iter_fields(node):
            if key != "body":
                if isinstance(value, ast.AST):
                    self.visit(value)
                elif isinstance(value, list):
                    for child in value:
                        if isinstance(child, ast.AST):
                            self.visit(child)
        inner = self.scope = _Scope(nid, outer, kind)
        if self.production:
            self.idx.scopes[nid] = inner
        if not isinstance(node, ast.ClassDef):
            self.parameters(node.args)
            positional = node.args.posonlyargs + node.args.args
            decorators = {_short(d) for d in node.decorator_list}
            if kind == "method" and positional and "staticmethod" not in decorators:
                inner.names[positional[0].arg] = [(outer.nid, "classmethod" not in decorators)]
        for statement in node.body:
            self.visit(statement)
        self.scope = outer

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.definition(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.definition(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.definition(node)

    def parameters(self, args: ast.arguments) -> None:
        for arg in [*args.args, *args.posonlyargs, *args.kwonlyargs, args.vararg, args.kwarg]:
            if arg:
                self.scope.names[arg.arg].append(None)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        self.visit(node.args)
        previous = self.scope
        self.scope = _Scope(self.scope.nid, self.scope, "lambda")
        self.parameters(node.args)
        self.visit(node.body)
        self.scope = previous

    def comprehension(
        self, node: ast.ListComp | ast.SetComp | ast.GeneratorExp | ast.DictComp
    ) -> None:
        previous = self.scope
        self.scope = _Scope(self.scope.nid, self.scope, "comprehension")
        self.generic_visit(node)
        self.scope = previous

    def visit_ListComp(self, node: ast.ListComp) -> None:
        self.comprehension(node)

    def visit_SetComp(self, node: ast.SetComp) -> None:
        self.comprehension(node)

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
        self.comprehension(node)

    def visit_DictComp(self, node: ast.DictComp) -> None:
        self.comprehension(node)

    def visit_Import(self, node: ast.Import) -> None:
        for item in node.names:
            name = item.asname or item.name.split(".")[0]
            self.scope.names[name].append(item.name if item.asname else name)
            self.imports.append(
                (self.scope, name, item.name, "", item.lineno, item.asname == item.name)
            )

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        target = node.module or ""
        if node.level:
            try:
                target = resolve_name("." * node.level + target, self.package)
            except (ImportError, ValueError):
                return
        for item in node.names:
            name = item.asname or item.name
            path = target if item.name == "*" else target + "." + item.name
            self.scope.names[name].append(path)
            self.imports.append(
                (self.scope, name, path, target, item.lineno, item.asname == item.name)
            )

    def assign(self, node: ast.NamedExpr | ast.AnnAssign | ast.Assign) -> None:
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        for target in targets:
            if isinstance(target, ast.Name):
                if target.id == "__all__" and isinstance(
                    node.value, (ast.List, ast.Tuple, ast.Set)
                ):
                    self.scope.exports = {
                        c.value
                        for c in node.value.elts
                        if isinstance(c, ast.Constant) and isinstance(c.value, str)
                    }
                self.scope.names[target.id].append(node.value)
                if self.production and self.scope.kind == "class":
                    # A generated slot or a value in the class dictionary can
                    # override an abstract property. A plain annotation cannot.
                    slot = (
                        self.scope.nid in self.idx.slotted
                        and isinstance(node, ast.AnnAssign)
                        and _short(node.annotation) != "ClassVar"
                    )
                    field_call = (
                        isinstance(node.value, ast.Call) and _short(node.value.func) == "field"
                    )
                    if slot or (node.value is not None and not field_call):
                        self.idx.fields[self.scope.nid].add(target.id)
                if self.production and self.scope.kind in {"package", "module"}:
                    self.aliases.append((self.scope, target.id, node.value, node.lineno))
            else:
                self.visit(target)
        if node.value:
            self.visit(node.value)
        if isinstance(node, ast.AnnAssign):
            self.visit(node.annotation)

    def visit_Assign(self, node: ast.Assign) -> None:
        self.assign(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self.assign(node)

    def visit_NamedExpr(self, node: ast.NamedExpr) -> None:
        self.assign(node)

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            self.scope.names[node.id].append(None)
        elif not self.production and isinstance(node.ctx, ast.Load):
            self.sites.append((self.scope, node))

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if not self.production and isinstance(node.ctx, ast.Load):
            self.sites.append((self.scope, node))
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        self.sites.append((self.scope, node))
        self.generic_visit(node)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        if node.name:
            self.scope.names[node.name].append(None)
        self.generic_visit(node)

    def visit_MatchAs(self, node: ast.MatchAs) -> None:
        if node.name:
            self.scope.names[node.name].append(None)
        self.generic_visit(node)


class _Index:
    """Resolve references within a complete inventory of both source trees."""

    def __init__(self) -> None:
        self.files: list[dict[str, Any]] = []
        self.nodes: list[dict[str, Any]] = []
        self.scans: list[_Scan] = []
        self.edges: set[tuple[int, int, str, int]] = set()
        self.refs: set[tuple[int, int, int]] = set()
        # Multiple calls of the same symbol on one line are separate sites.
        self.call_edges: list[tuple[int, int, str, int]] = []
        # Usage records distinguish call syntax from imports and prose mentions.
        self.usage: list[tuple[int, int, int, int, bool]] = []
        self.modules: dict[str, int] = {}
        self.scopes: dict[int, _Scope] = {}
        self.parents: defaultdict[int, list[int]] = defaultdict(list)
        self.protocols: set[int] = set()
        self.stubs: set[int] = set()
        self.abcs: set[int] = set()
        self.slotted: set[int] = set()
        self.properties: set[int] = set()
        self.fields: defaultdict[int, set[str]] = defaultdict(set)
        self.order: dict[int, tuple[int, ...]] = {}
        self.opaque: dict[int, int] = {}
        self.native: dict[Path, int] = {}
        self.native_api: dict[str, int] = {}
        self.cached: dict[tuple[_Scope, str], Resolution] = {}

    def add(
        self,
        q: str,
        kind: str,
        fid: int,
        line: int = 1,
        end: int | None = None,
        parent: int | None = None,
        sig: str = "",
        doc: str = "",
    ) -> int:
        nid = len(self.nodes)
        if end is None:
            end = max(1, len(self.files[fid]["source"].splitlines()))
        self.nodes.append(
            {
                "id": nid,
                "q": q,
                "name": q.rsplit(".", 1)[-1],
                "kind": kind,
                "file": fid,
                "line": line,
                "end": end,
                "parent": parent,
                "sig": sig,
                "doc": doc,
                "abstract": False,
                "aliases": [],
                "unresolved": [],
            }
        )
        return nid

    def edge(self, src: int, dst: int | None, kind: str, line: int) -> None:
        if dst is not None and kind == "call":
            self.call_edges.append((src, dst, kind, line))
        elif dst is not None and src != dst:
            self.edges.add((src, dst, kind, line))

    def file(self, root: Path, path: Path, lib: str, role: str) -> int:
        error = ""
        cells = []
        try:
            if path.is_symlink():
                source, error = "", "Symbolic links are not followed."
            elif path.suffix == ".ipynb":
                source, cells = read_notebook(path)
            else:
                source = _read(path)
        except (OSError, ValueError, SyntaxError, KeyError, TypeError) as exc:
            source, error = "", type(exc).__name__ + " reading source"
        fid = len(self.files)
        self.files.append(
            {
                "lib": lib,
                "path": path.relative_to(root).as_posix(),
                "source": source,
                "role": role,
                "error": error,
                "cells": cells,
            }
        )
        return fid

    def inventory(self, lib: str, root: Path) -> None:
        src = root / "src"
        if not src.is_dir():
            message = f"Missing src directory for {lib}."
            raise FileNotFoundError(message)
        for path in sorted(src.rglob("*")):
            if (
                not path.is_file()
                or "__pycache__" in path.parts
                or path.suffix in {".pyc", ".so", ".pyd", ".dll", ".dylib", ".o"}
                or path.relative_to(src).as_posix() == "shapiq/_version.py"
            ):
                continue
            suffix = path.suffix.lower()
            role = "code" if suffix in PY else "native" if suffix in NATIVE else "other"
            fid = self.file(root, path, lib, role)
            relative = path.relative_to(src)
            if role == "native":
                self.native[path] = fid
            if role != "code":
                continue
            package = path.stem == "__init__"
            kind = "package" if package else "module"
            q = ".".join(relative.parent.parts if package else relative.with_suffix("").parts)
            package_name = q if package else q.rpartition(".")[0]
            nid = self.add(q, kind, fid)
            if q not in self.modules or suffix != ".pyi":
                self.modules[q] = nid
            self.scopes[nid] = _Scope(nid, None, kind)
            try:
                tree = ast.parse(self.files[fid]["source"])
            except (SyntaxError, ValueError) as exc:
                self.files[fid]["error"] = str(exc)
                continue
            self.nodes[nid]["doc"] = _details(tree)
            scan = _Scan(self, package_name, fid, self.scopes[nid])
            scan.visit(tree)
            self.scans.append(scan)

    def target(self, path: str, trail: Trail = frozenset()) -> int | None:
        parent, _, name = path.rpartition(".")
        if parent in self.modules:
            # A package may export a callable with the same name as its submodule.
            # Resolve the package attribute for "from package import name" but
            # start at the actual submodule for "from package.name import name".
            scope = self.scopes[self.modules[parent]]
            if name in scope.names and (scope, name) not in trail:
                return self.member(scope.nid, name, trail)
        if path in self.modules:
            return self.modules[path]
        if path in self.native_api:
            return self.native_api[path]
        if parent:
            base = self.target(parent, trail)
            if base is not None:
                return self.member(base, name, trail)
        return None

    def imported(self, path: str, prefix: str) -> int | None:
        if not prefix and path in self.modules:
            return self.modules[path]
        return self.target(path)

    def member(self, base: int, name: str, trail: Trail) -> int | None:
        if base not in self.scopes:
            return self.native_api.get(self.nodes[base]["q"] + "." + name)
        scope = self.scopes[base]
        if scope.kind in {"function", "method"}:
            return None  # Local names are not attributes of their enclosing function.
        if name in scope.names:
            value = self.bound(scope, name, trail)
            return value[0] if value and not value[1] else None
        if scope.kind in {"module", "package"}:
            return self.modules.get(self.nodes[base]["q"] + "." + name)
        return self.inherited(base, name, trail)

    def inherited(self, base: int, name: str, trail: Trail) -> int | None:
        for parent in self.order.get(base, ())[1:]:
            if name in self.scopes[parent].names:
                return self.member(parent, name, trail)
        return None

    def bound(self, scope: _Scope, name: str, trail: Trail) -> Resolution | None:
        key = (scope, name)
        if key in trail or len(trail) > 40:
            return None
        if key in self.cached:
            return self.cached[key]
        trail = trail | {key}
        results = set()
        for value in scope.names[name]:
            if isinstance(value, int):
                if value in self.stubs:
                    continue
                result = (value, False)
            elif isinstance(value, str):
                dst = self.target(value, trail)
                result = (dst, False) if dst is not None else None
            elif isinstance(value, tuple):
                result = value
            elif isinstance(value, ast.expr):
                result = self.expr(scope, value, trail)
            else:
                result = None
            if result is None or result[0] < 0:
                return None
            results.add(result)
        if len(results) == 1:
            answer = results.pop()
            self.cached[key] = answer
            return answer
        return None

    def expr(self, scope: _Scope, node: ast.expr, trail: Trail = frozenset()) -> Resolution | None:
        if isinstance(node, ast.Name):
            local = scope.lexical(node.id)
            return self.bound(local, node.id, trail) if local else None
        if isinstance(node, ast.Attribute):
            if (
                isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Name)
                and node.value.func.id == "super"
                and not node.value.args
                and not scope.lexical("super")
                and scope.kind == "method"
                and scope.parent
            ):
                # With unknown bases a super() call may refer to external code.
                base = scope.parent.nid
                # A known first base defining the method directly still
                # precedes any unrelated external bases declared after it.
                known_first = (
                    self.opaque.get(base, 0) > 0
                    and node.attr in self.scopes[self.parents[base][0]].names
                )
                if base not in self.opaque or known_first:
                    dst = self.inherited(base, node.attr, trail)
                    if dst is not None:
                        return dst, False
                return None
            base = self.expr(scope, node.value, trail)
            if base:
                dst = self.member(base[0], node.attr, trail)
                if dst is not None:
                    return dst, False
        if isinstance(node, ast.Call):
            target = self.expr(scope, node.func, trail)
            if target and not target[1] and self.nodes[target[0]]["kind"] == "class":
                return target[0], True
        return None

    def called(self, scope: _Scope, call: ast.Call) -> int | None:
        value = self.expr(scope, call.func)
        if value:
            dst = self.member(value[0], "__call__", frozenset()) if value[1] else value[0]
            if (
                dst is not None
                and dst not in self.properties
                and self.nodes[dst]["kind"] not in {"module", "package"}
            ):
                return dst
        return None

    def reexport(self, owner: int, target: int | None, name: str, line: int) -> None:
        if target is None or name == "*":
            return
        self.edge(owner, target, "reexport", line)
        public_name = f"{self.nodes[owner]['q']}.{name}"
        exported = self.nodes[target]
        if public_name != exported["q"] and public_name not in exported["aliases"]:
            exported["aliases"].append(public_name)

    def links(self) -> None:
        for scan in self.scans:
            for scope, name, path, prefix, line, explicit in scan.imports:
                dst = self.imported(path, prefix)
                self.edge(
                    scope.nid, dst if dst is not None else self.target(prefix), "import", line
                )
                if scope.kind in {"module", "package"} and (
                    name in scope.exports
                    if scope.exports is not None
                    else explicit or (scope.kind == "package" and not name.startswith("_"))
                ):
                    self.reexport(scope.nid, dst, name, line)
            for scope, name, value, line in scan.aliases:
                if name in (scope.exports or ()) and isinstance(value, (ast.Name, ast.Attribute)):
                    dst = self.expr(scope, value)
                    if dst and not dst[1]:
                        self.reexport(scope.nid, dst[0], name, line)
            for nid, scope, base in scan.bases:
                raw = base
                while isinstance(raw, ast.Subscript):
                    raw = raw.value
                dst = self.expr(scope, raw)
                if dst and self.nodes[dst[0]]["kind"] == "class" and not dst[1]:
                    self.parents[nid].append(dst[0])
                    self.edge(nid, dst[0], "inherit", base.lineno)
                elif _short(base) not in {"ABC", "Protocol", "object", "Generic"}:
                    self.opaque.setdefault(nid, len(self.parents[nid]))
        self.abstract_classes()
        for scan in self.scans:
            # A registration is evidence of a declared alternative, not a call
            # from a dispatcher to this particular implementation at runtime.
            for nid, scope, receiver, line in scan.decorators:
                dispatcher = self.expr(scope, receiver)
                if dispatcher and not dispatcher[1]:
                    self.edge(nid, dispatcher[0], "register", line)
            for scope, call in scan.sites:
                if not isinstance(call, ast.Call):
                    continue
                dst = self.called(scope, call)
                if dst is not None:
                    self.edge(scope.nid, dst, "call", call.lineno)
                else:
                    self.nodes[scope.nid]["unresolved"].append(
                        [ast.unparse(call.func), call.lineno]
                    )

    def linearize(self, nid: int) -> tuple[int, ...]:
        """C3 order over known internal bases only. Never guess a cyclic MRO."""
        if nid in self.order:
            return self.order[nid]
        self.order[nid] = ()
        parents = self.parents.get(nid, [])
        seqs = [list(self.linearize(base)) for base in parents]
        if not all(seqs):
            return ()
        seqs.append(list(parents))
        order = [nid]
        while any(seqs):
            head = next((s[0] for s in seqs if s and not any(s[0] in t[1:] for t in seqs)), None)
            if head is None:
                return ()
            order.append(head)
            for seq in seqs:
                if seq and seq[0] == head:
                    seq.pop(0)
        self.order[nid] = tuple(order)
        return self.order[nid]

    def abstract_classes(self) -> None:
        # A method marker is not sufficient to prevent instantiation without
        # an ABC-compatible metaclass (see the shapiq.Explainer facade).
        declarations = defaultdict(dict)
        for nid, fields in self.fields.items():
            declarations[nid].update(dict.fromkeys(fields, False))
        for node in self.nodes:
            if node["kind"] == "method" and node["id"] not in self.stubs:
                declarations[node["parent"]][node["name"]] = node["abstract"]
        roots = self.abcs | self.protocols
        for node in self.nodes:
            if node["kind"] == "class":
                nid = node["id"]
                order = self.linearize(nid) or (nid,)
                effective = {}
                for base in reversed(order):
                    effective.update(declarations[base])
                node["abstract"] = nid in self.protocols or (
                    not roots.isdisjoint(order) and any(effective.values())
                )

    def code_refs(self, tree: ast.Module, fid: int, offset: int = 0) -> None:
        scan = _Scan(self, "", fid)
        scan.visit(tree)
        # Keep negative tests as such. A raised exception is not a recipe
        # for obtaining a prediction or a valid explanation.
        negative = set()
        for stmt in ast.walk(tree):
            if isinstance(stmt, (ast.With, ast.AsyncWith)) and any(
                isinstance(item.context_expr, ast.Call)
                and _short(item.context_expr.func)
                in {"raises", "assertRaises", "assertRaisesRegex"}
                for item in stmt.items
            ):
                negative.update(range(stmt.lineno, (stmt.end_lineno or stmt.lineno) + 1))
        for _, _, q, parent, line, _ in scan.imports:
            dst = self.imported(q, parent)
            if dst is None:
                dst = self.target(parent)
            if dst is not None:
                self.refs.add((dst, fid, offset + line))
        for scope, expr in scan.sites:
            if isinstance(expr, ast.Call):
                dst = self.called(scope, expr)
                if dst is not None:
                    self.refs.add((dst, fid, offset + expr.lineno))
                    self.usage.append(
                        (
                            dst,
                            fid,
                            offset + expr.lineno,
                            offset + (expr.end_lineno or expr.lineno),
                            expr.lineno in negative,
                        )
                    )
            else:
                value = self.expr(scope, expr)
                if (
                    value
                    and not value[1]
                    and self.nodes[value[0]]["kind"] not in {"module", "package"}
                ):
                    self.refs.add((value[0], fid, offset + expr.lineno))
                    if value[0] in self.properties and isinstance(expr, ast.Attribute):
                        base = self.expr(scope, expr.value)
                        if base and base[1]:
                            self.usage.append(
                                (
                                    value[0],
                                    fid,
                                    offset + expr.lineno,
                                    offset + (expr.end_lineno or expr.lineno),
                                    expr.lineno in negative,
                                )
                            )

    def references(self, lib: str, root: Path) -> None:
        paths = {
            f: role
            for folder, role in REGIONS.items()
            for f in (root / folder).rglob("*")
            if f.is_file() and f.suffix.lower() in TEXT
        }
        paths.update({f: "doc" for f in root.glob("README.*") if f.suffix.lower() in TEXT})
        roots = {q for q in self.modules if "." not in q}
        pattern = re.compile(
            r"(?<![\w.])(?:"
            + "|".join(map(re.escape, sorted(roots)))
            + r")(?:\.\w+)+(?::[A-Za-z_]\w*)?"
        )
        for path, default_role in sorted(paths.items()):
            role = default_role
            if "tests" in path.relative_to(root).parts:
                role = "test"
            elif path.name.startswith("README."):
                role = "doc"
            fid = self.file(root, path, lib, role)
            file = self.files[fid]
            source = file["source"]
            parts = []
            if path.suffix in PY or path.suffix == ".ipynb":
                try:
                    tree = ast.parse(
                        notebook_python(source, file["cells"]) if file["cells"] else source
                    )
                except (ValueError, SyntaxError) as exc:
                    file["error"] = str(exc)
                else:
                    self.code_refs(tree, fid)
                    parts.extend(
                        (expr.lineno - 1, expr.value)
                        for expr in ast.walk(tree)
                        if (
                            isinstance(expr, ast.Constant)
                            and isinstance(expr.value, str)
                            and "import " in expr.value
                            and expr.end_lineno is not None
                            and expr.end_lineno > expr.lineno
                            and expr.value.count("\n") == expr.end_lineno - expr.lineno
                        )
                    )
            else:
                parts = list(references_in_docs(source))
                if path.suffix == ".rst":
                    for line, name in sphinx_targets(source, roots):
                        target = self.target(name)
                        if target is not None:
                            self.refs.add((target, fid, line))
            for start, code in parts:
                try:
                    fragment = ast.parse(textwrap.dedent(code))
                except (SyntaxError, ValueError):
                    continue  # Incomplete snippets may still contain qualified names.
                self.code_refs(fragment, fid, start)
            for line, text in enumerate(source.splitlines(), 1):
                for match in pattern.finditer(text):
                    dst = self.target(match.group().replace(":", "."))
                    if dst is not None:
                        self.refs.add((dst, fid, line))


def analyze(roots: dict[str, Path]) -> dict[str, Any]:
    """Collect definitions, relationships and evidence without running inspected code.

    Args:
        roots: Filtered source snapshots keyed by library. Each contains a src directory.

    Returns:
        Stable zero-based file and node IDs, one-based source lines, directed relationships,
        reference sites, observed call syntax and pipeline roles. Unresolved expressions
        remain with their lexical owner. No import or registration implies a runtime call.
    """
    index = _Index()
    for lib, root in sorted(roots.items()):
        index.inventory(lib, root)
    for node in index.nodes:
        if node["kind"] in {"package", "module"}:
            node["parent"] = index.modules.get(node["q"].rpartition(".")[0])
    index_native(index, roots)
    index.links()
    for lib, root in sorted(roots.items()):
        index.references(lib, root)
    for node in index.nodes:
        file = index.files[node["file"]]
        phases, reason, backend = classify(file["lib"], file["path"], node["q"], node["kind"])
        node["aliases"].sort()
        node.update(phases=phases, why=reason, backend=backend)
    return {
        "nodes": index.nodes,
        "files": index.files,
        "edges": [list(edge) for edge in sorted([*index.edges, *index.call_edges])],
        "refs": [list(ref) for ref in sorted(index.refs)],
        "usage": [list(site) for site in sorted(index.usage)],
        "phases": PHASES,
    }
