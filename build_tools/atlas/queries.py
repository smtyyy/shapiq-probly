"""Bounded read-only queries shared by terminal users and MCP clients."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from .snapshot import load

if TYPE_CHECKING:
    from pathlib import Path

    from .snapshot import Index


def _page(items: list[dict], offset: int, limit: int) -> dict:
    if offset < 0 or not 1 <= limit <= 50:
        msg = "Use a nonnegative offset and a limit between 1 and 50."
        raise ValueError(msg)
    return {"total": len(items), "offset": offset, "items": items[offset : offset + limit]}


def _location(file: dict, line: int) -> dict:
    result = {"lib": file["lib"], "path": file["path"], "line": line, "role": file["role"]}
    for cell in file.get("cells", []):
        if cell["start"] <= line <= cell["end"]:
            result["cell"] = cell["cell"]
            result["cell_line"] = line - cell["start"] + 1
    return result


def _describe(index: Index, node: dict) -> dict:
    return {
        "symbol": node["q"],
        "id": f"{index['basis']}:{node['id']}",
        "kind": node["kind"],
        "phases": node["phases"],
        "end": node["end"],
        **_location(index["files"][node["file"]], node["line"]),
    }


def _resolve(index: Index, symbol: str) -> dict:
    if ":" in symbol:
        basis, _, number = symbol.partition(":")
        if basis == index["basis"] and number.isdecimal() and int(number) < len(index["nodes"]):
            return index["nodes"][int(number)]
        msg = "Unknown or stale symbol ID. Search the current index again."
        raise ValueError(msg)
    matches = [n for n in index["nodes"] if symbol in (n["q"], n["name"], *n.get("aliases", []))]
    if len(matches) != 1:
        msg = f"{len(matches)} definitions for {symbol!r}. Use an ID from search_symbols."
        raise ValueError(msg)
    return matches[0]


@dataclass(frozen=True)
class Queries:
    """Resolve the current snapshot before each request, including in long-lived sessions."""

    root: Path

    def get_status(self) -> dict[str, object]:
        """Check the worktree, indexed commits and fingerprint before citing results."""
        index = load(self.root)
        return {
            "worktree": str(self.root.resolve()),
            "basis": index["basis"],
            "schema": index["schema"],
            "projects": {lib: p["commit"] for lib, p in index["projects"].items()},
            "symbols": len(index["nodes"]),
            "files": len(index["files"]),
        }

    def get_pipeline(self, phase: str = "") -> dict[str, object]:
        """List the pipelines or inspect one phase and its inputs, outputs and entry points."""
        index = load(self.root)
        phase = phase.casefold()
        phases = [p for p in index["phases"] if not phase or p["id"] == phase]
        if not phases:
            msg = "Unknown pipeline phase. Call get_pipeline without a filter to list choices."
            raise ValueError(msg)
        return {
            "basis": index["basis"],
            "phases": phases,
            "bridges": [
                b for b in index["bridges"] if not phase or phase in (b["source"], b["target"])
            ],
        }

    def search_symbols(
        self, query: str = "", phase: str = "", offset: int = 0, limit: int = 12
    ) -> dict[str, object]:
        """Find symbols by words in qualified names, aliases, signatures and paths, optionally by phase."""
        index = load(self.root)
        phase = phase.casefold()
        words = query.casefold().split()
        hits = []
        for n in index["nodes"]:
            if phase and phase not in n["phases"]:
                continue
            names = [n["name"], n["q"], *n.get("aliases", [])]
            text = " ".join(
                [*names, n.get("sig") or "", index["files"][n["file"]]["path"]]
            ).casefold()
            if all(word in text for word in words):
                rank = 0 if query in names else 1 if query.casefold() in n["q"].casefold() else 2
                hits.append((rank, n))
        hits.sort(key=lambda hit: (hit[0], len(hit[1]["q"]), hit[1]["q"]))
        return {
            "basis": index["basis"],
            **_page([_describe(index, n) for _, n in hits], offset, limit),
        }

    def search_code(self, query: str, offset: int = 0, limit: int = 12) -> dict[str, object]:
        """Find a literal in code, tests, documentation, examples and experiments."""
        if not query.strip():
            msg = "Provide a literal to search for."
            raise ValueError(msg)
        index = load(self.root)
        token = query.casefold()
        hits = [
            {**_location(f, line), "text": text.strip()[:300]}
            for f in index["files"]
            for line, text in enumerate(f["source"].splitlines(), 1)
            if token in text.casefold()
        ]
        return {"basis": index["basis"], **_page(hits, offset, limit)}

    def get_symbol(self, symbol: str) -> dict[str, object]:
        """Inspect the exact definition, signature, docstring and phase assignments of a symbol."""
        index = load(self.root)
        node = _resolve(index, symbol)
        return {
            **_describe(index, node),
            **{key: node.get(key) for key in ("sig", "doc", "why", "aliases")},
        }

    def get_source(self, symbol: str, offset: int = 0, limit: int = 40) -> dict[str, object]:
        """Read a window of a definition. Offset is relative to the definition's first line."""
        index = load(self.root)
        n = _resolve(index, symbol)
        start = n.get("start", n["line"])
        lines = index["files"][n["file"]]["source"].splitlines()[start - 1 : n["end"]]
        return {
            **_describe(index, n),
            **_page(
                [{"line": i, "text": s[:1200]} for i, s in enumerate(lines, start)], offset, limit
            ),
        }

    def get_dependencies(self, symbol: str, offset: int = 0, limit: int = 15) -> dict[str, object]:
        """Trace incoming and outgoing static relationships. These are not runtime observations."""
        index = load(self.root)
        n = _resolve(index, symbol)
        key = n["id"]
        items = []
        for src, dst, kind, line in index["edges"]:
            if key in (src, dst):
                neighbor = index["nodes"][dst if key == src else src]
                items.append(
                    {
                        **_describe(index, neighbor),
                        "direction": "out" if key == src else "in",
                        "relation": kind,
                        "site": _location(index["files"][index["nodes"][src]["file"]], line),
                    }
                )
        return {**_describe(index, n), **_page(items, offset, limit)}

    def get_examples(self, symbol: str, offset: int = 0, limit: int = 15) -> dict[str, object]:
        """Find references in tests, documentation, examples and experiments, without claiming coverage."""
        index = load(self.root)
        n = _resolve(index, symbol)
        sites = {(fid, line): "reference" for key, fid, line in index["refs"] if key == n["id"]}
        for key, fid, line, _, negative in index["usage"]:
            if key == n["id"]:
                sites[fid, line] = "expected error" if negative else "call"
        priority = {"example": 0, "experiment": 1, "test": 2, "doc": 3}
        items = []
        for (fid, line), kind in sites.items():
            file = index["files"][fid]
            lines = file["source"].splitlines()
            items.append(
                {
                    **_location(file, line),
                    "kind": kind,
                    "text": lines[line - 1][:300] if 0 < line <= len(lines) else "",
                }
            )
        items.sort(
            key=lambda hit: (hit["kind"] != "call", priority.get(hit["role"], len(priority)))
        )
        return {**_describe(index, n), **_page(items, offset, limit)}
