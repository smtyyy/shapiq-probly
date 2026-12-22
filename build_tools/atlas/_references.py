"""Read code cells and documentation references without executing any inputs."""

from __future__ import annotations

import json
import re
import textwrap
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


def read_notebook(path: Path) -> tuple[str, list[dict[str, int]]]:
    """Extract code alone and map rendered lines to original one-based cell numbers."""
    notebook = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(notebook, dict) or not isinstance(notebook.get("cells"), list):
        message = "A notebook must provide a list of cells."
        raise TypeError(message)
    lines: list[str] = []
    cells: list[dict[str, int]] = []
    for number, cell in enumerate(notebook["cells"], start=1):
        if cell["cell_type"] != "code":
            continue
        chunks = cell["source"]
        if isinstance(chunks, str):
            source = chunks
        elif isinstance(chunks, list):
            source = "".join(chunks)
        else:
            message = "Notebook source must be a string or a list of strings."
            raise TypeError(message)
        if lines:
            lines.append("")
        lines.append(f"# Code cell {number}")
        start = len(lines) + 1
        lines.extend(source.splitlines() or [""])
        cells.append({"cell": number, "start": start, "end": len(lines)})
    return "\n".join(lines), cells


def notebook_python(source: str, cells: list[dict[str, int]]) -> str:
    """Mask shell commands and IPython magic cells only for static Python parsing."""
    lines = source.split("\n")
    for cell in cells:
        start, end = cell["start"] - 1, cell["end"]
        magic = lines[start].lstrip().startswith("%%")
        for position in range(start, end):
            if magic or lines[position].lstrip().startswith(("%", "!", "?")):
                lines[position] = ""
    return "\n".join(lines)


def _block_end(lines: list[str], start: int, indent: int) -> int:
    return next(
        (
            i
            for i in range(start, len(lines))
            if lines[i].strip() and len(lines[i]) - len(lines[i].lstrip()) <= indent
        ),
        len(lines),
    )


_CODE = re.compile(
    r"\s*\.\.\s+(?:code(?:-block)?::\s*(?:python3?|py)|jupyter-execute::)\s*", re.IGNORECASE
)
_FENCE = re.compile(
    r"\s*(`{3,}|~{3,})\s*(?:python3?|py|\{code-cell\}\s*python3?)\s*", re.IGNORECASE
)


def references_in_docs(source: str) -> Iterator[tuple[int, str]]:
    """Yield zero-based line offsets and Python snippets from RST and Markdown."""
    lines = source.splitlines()
    for pos, line in enumerate(lines):
        start = pos + 1
        fence = _FENCE.fullmatch(line)
        if fence:
            end = next(
                (i for i in range(start, len(lines)) if lines[i].strip() == fence[1]), len(lines)
            )
        elif _CODE.fullmatch(line):
            end = _block_end(lines, start, len(line) - len(line.lstrip()))
        else:
            continue
        while start < end and (not lines[start].strip() or lines[start].lstrip().startswith(":")):
            start += 1
        if start < end:
            yield start, textwrap.dedent("\n".join(lines[start:end]))


_MODULE = re.compile(r"\s*\.\.\s+(?:(?:py:)?(?:currentmodule|module)|automodule)::\s*([\w.]+)\s*")
_ROLE = re.compile(r":(?:py:)?(?:class|func|meth|attr|mod|obj|data|exc):`([^`]+)`")
_SUMMARY = re.compile(r"\s*\.\.\s+autosummary::\s*")


def sphinx_targets(source: str, roots: set[str]) -> Iterator[tuple[int, str]]:
    """Find Sphinx object links and autosummary entries in the current module."""
    module = ""
    summary_end = 0
    lines = source.splitlines()
    for position, line in enumerate(lines):
        if match := _MODULE.fullmatch(line):
            module = "" if match[1] == "None" else match[1]
            if module:
                yield position + 1, module
            continue
        if _SUMMARY.fullmatch(line):
            summary_end = _block_end(lines, position + 1, len(line) - len(line.lstrip()))
            continue
        names = _ROLE.findall(line)
        if position < summary_end and re.fullmatch(r"[~.\w]+", line.strip()):
            names.append(line.strip())
        for name in names:
            target = name.rsplit("<", 1)[-1].rstrip(">").lstrip("~.").removesuffix("()")
            if module and target.partition(".")[0] not in roots:
                target = module + "." + target
            yield position + 1, target
