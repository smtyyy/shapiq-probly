"""Index native definitions, local includes and unambiguous Python bindings."""

from __future__ import annotations

import bisect
import re
from collections import defaultdict
from os.path import normpath
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .analysis import _Index

# Heuristic C/C++ scanner. Retain all source files even where constructs cannot
# be parsed. Resolve Python exports only via PyMethodDef and local #include paths.
_TOKENS = re.compile(r"""//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'""", re.DOTALL)
_MASK = re.compile(_TOKENS.pattern + r"|^[ \t]*#(?:\\\n|[^\n])*", re.MULTILINE | re.DOTALL)
_TYPENAME = re.compile(
    r"^(?:template\s*<[^>]+>\s*)?(struct|class|enum(?: class)?|namespace)"
    r"\s+(\w+)(?:\s*:[^=]+)?$"
)
_SIGNATURE = re.compile(
    r"(operator(?:[!<=>]+|\(\))|\b\w+)\s*\((?:[^()]|\([^()]*\))*\)"
    r"\s*(?:(?:const|override|noexcept)\s*)*(?::.*)?$",
    re.DOTALL,
)
_BIND = re.compile(r'\{\s*"(\w+)"\s*,\s*(\w+)\s*,\s*METH_')
_INCLUDE = re.compile(r'^\s*#\s*include\s+"([^"]+)"', re.MULTILINE)


def _blank(token: re.Match[str]) -> str:
    return re.sub(r"[^\n]", " ", token[0])


def _without_comments(source: str) -> str:
    return _TOKENS.sub(
        lambda token: _blank(token) if token[0].startswith("/") else token[0], source
    )


def _native_definitions(idx: _Index, fid: int, root: int) -> None:
    source = idx.files[fid]["source"]
    masked = _MASK.sub(_blank, source)
    starts = [i for i, c in enumerate(source) if c == "\n"]
    frames: list[tuple[int | None, bool, str]] = [(root, False, "")]
    alternate_inits = {}
    pos = 0
    for hit in re.finditer(r"[;{}]", masked):
        chunk = masked[pos : hit.start()]
        pos = hit.end()
        if hit.group() == ";":
            continue
        if hit.group() == "}":
            if len(frames) > 1:
                nid, _, _ = frames.pop()
                if nid is not None:
                    idx.nodes[nid]["end"] = bisect.bisect_left(starts, hit.start()) + 1
                    for alias in alternate_inits.get(nid, []):
                        idx.nodes[alias]["end"] = idx.nodes[nid]["end"]
            continue
        decl = re.sub(r"^\s*(public|protected|private)\s*:\s*", "", chunk).lstrip()
        offset = hit.start() - len(decl)
        heads = list(re.finditer(r"PyMODINIT_FUNC\s+(\w+)\(void\)", decl))
        head = heads[0].group() if heads else " ".join(decl.split())
        type_match = _TYPENAME.match(head)
        if frames[-1][1] and not type_match:
            frames.append((None, True, ""))
            continue
        method = _SIGNATURE.search(head)
        if type_match and type_match[1] == "namespace":
            frames.append((None, False, type_match[2] + "."))
            continue
        if type_match:
            name = type_match[2]
        elif (
            method
            and "=" not in head[: method.start()]
            and method[1] not in {"if", "while", "for", "switch", "catch"}
        ):
            name = method[1]
        else:
            frames.append((None, True, ""))
            continue
        prefix = ""
        for parent, _, namespace in reversed(frames):
            prefix = namespace + prefix
            if parent is not None:
                break
        if parent is None:
            continue
        q = idx.nodes[parent]["q"] + "." + prefix + name
        line = bisect.bisect_left(starts, offset) + 1
        nid = idx.add(q, "native", fid, line, line, parent, head)
        for alternate in heads[1:]:
            altline = bisect.bisect_left(starts, offset + alternate.start()) + 1
            alias = idx.add(
                idx.nodes[parent]["q"] + "." + alternate[1],
                "native",
                fid,
                altline,
                altline,
                parent,
                alternate.group(),
            )
            alternate_inits.setdefault(nid, []).append(alias)
        frames.append((nid, not type_match, ""))


def index_native(idx: _Index, roots: dict[str, Path]) -> None:
    """Attach native code to packages and register visible Python extension functions."""
    includes = defaultdict(list)
    file_nodes = {}
    uncommented = {}
    definitions = defaultdict(lambda: defaultdict(list))
    for path, fid in idx.native.items():
        src = roots[idx.files[fid]["lib"]] / "src"
        stem = path.relative_to(src).with_suffix("")
        q = ".".join(stem.parts)
        if stem.name == stem.parent.name:
            q = q.rpartition(".")[0]
        parent = q.rpartition(".")[0]
        while parent and parent not in idx.modules:
            parent = parent.rpartition(".")[0]
        nid = idx.add(q, "native", fid, parent=idx.modules.get(parent), sig=path.name)
        file_nodes[path] = nid
        uncommented[path] = _without_comments(idx.files[fid]["source"])
        _native_definitions(idx, fid, nid)
        for node in idx.nodes[nid + 1 :]:
            if node["parent"] == nid:
                definitions[nid][node["name"]].append(node["id"])

    for path, source in uncommented.items():
        nid = file_nodes[path]
        for hit in _INCLUDE.finditer(source):
            dst = file_nodes.get(Path(normpath(path.parent / hit[1])))
            if dst is not None:
                includes[nid].append(dst)
                idx.edge(nid, dst, "import", source.count("\n", 0, hit.start(1)) + 1)
    for path, source in uncommented.items():
        nid = file_nodes[path]
        if "PyMethodDef" not in source:
            continue
        seen, pending = set(), [nid]
        while pending:
            item = pending.pop()
            if item not in seen:
                seen.add(item)
                pending.extend(includes[item])
        q = idx.nodes[nid]["q"]
        idx.native_api[q] = nid
        for match in _BIND.finditer(source):
            public, name = match.groups()
            candidates = [
                child
                for file_node in seen
                for child in definitions[file_node].get(name, [])
                if "PyObject" in idx.nodes[child]["sig"]
            ]
            line = source.count("\n", 0, match.start()) + 1
            if len(candidates) == 1:
                idx.native_api[q + "." + public] = candidates[0]
                idx.edge(nid, candidates[0], "binding", line)
            else:
                idx.nodes[nid]["unresolved"].append([name, line])
