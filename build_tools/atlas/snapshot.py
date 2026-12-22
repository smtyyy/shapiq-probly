"""Build the shared source index and publish complete revisions atomically."""

from __future__ import annotations

import json
import re
import tempfile
import tomllib
from pathlib import Path
from typing import Any

from filelock import FileLock

from .analysis import analyze
from .sources import (
    FORK,
    HERE,
    PROBLY,
    fingerprint,
    head,
    probly_commit,
    reference_files,
    working_files,
)

type Index = dict[str, Any]
SCHEMA = 1


def output_dir(root: Path) -> Path:
    """Return the directory served by the worktree's local atlas preview."""
    return root / ".local-checks/atlas/site"


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as file:
        file.write(text)
    Path(file.name).replace(path)


def _attach_bridges(index: Index, config: Path) -> None:
    """Add reviewed connections from this source tree, never from a branch name."""
    rules = tomllib.loads(config.read_text(encoding="utf-8")) if config.is_file() else {}
    bindings = rules.get("bindings", {})
    for node in index["nodes"]:
        name = node["q"]
        match = max(
            (key for key in bindings if name == key or name.startswith(key + ".")),
            key=len,
            default=None,
        )
        if match:
            node.update(phases=bindings[match], why=f"Integration role of {match}")
    index["bridges"] = rules.get("bridge", [])
    check_graph(index, set(bindings))


def check_graph(index: Index, required: set[str]) -> None:
    """Check all named anchors and ensure every connection belongs to this revision."""
    phases = {p["id"]: p for p in index["phases"]}
    symbols = {n["q"] for n in index["nodes"]}
    roles: dict[str, set[str]] = {}
    for node in index["nodes"]:
        roles.setdefault(node["q"], set()).update(node["phases"])
    problems = [f"{f['path']}: {f['error']}" for f in index["files"] if f.get("error")]
    anchors = required.copy()
    for phase in phases.values():
        anchors.update(phase["anchors"])
    for bridge in index["bridges"]:
        anchors.update(bridge["anchors"])
        ends = {bridge["source"], bridge["target"]}
        evidence = {role for name in bridge["anchors"] for role in roles.get(name, ())}
        if len(ends) != 2 or not (ends <= phases.keys() and ends <= evidence):
            problems.append(f"Invalid phase transition: {bridge['title']}")
    for node in index["nodes"]:
        if set(node["phases"]) - phases.keys():
            problems.append(f"Unknown phase for {node['q']}")
        if node["q"].startswith(("shapiq.probly", "shapiq_games.probly")) and not node["phases"]:
            problems.append(f"Unmapped integration symbol: {node['q']}")
    problems.extend(f"Missing atlas anchor: {name}" for name in sorted(anchors - symbols))
    if problems:
        raise ValueError("\n".join(problems))


def _build(files: dict[Path, bytes], root: Path, revision: str, pin: str, *, local: bool) -> Index:
    trees = {"shapiq": files, "probly": reference_files(root, pin)}
    projects = {}
    with tempfile.TemporaryDirectory() as folder:
        paths = {}
        for lib, tree in trees.items():
            dest = Path(folder) / lib
            paths[lib] = dest
            for path, data in tree.items():
                target = dest / path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
            commit = revision if lib == "shapiq" else pin
            notices = {"LICENSE": tree[Path("LICENSE")].decode()}
            if lib == "shapiq":
                notices["Additional notices"] = (HERE / "NOTICE.txt").read_text(encoding="utf-8")
            projects[lib] = {
                "repo": FORK if lib == "shapiq" else PROBLY,
                "commit": commit,
                "local": local and lib == "shapiq",
                "version": commit[:8],
                "licenses": notices,
            }
        index = analyze(paths)
    index.update(projects=projects, schema=SCHEMA)
    _attach_bridges(index, root / "build_tools/atlas/bridges.toml")
    return index


def _version(root: Path, *, public: bool) -> tuple[dict[Path, bytes], str, str, str]:
    revision = head(root)
    pin = probly_commit(root)
    files = working_files(root)
    generator = {
        path.relative_to(HERE): path.read_bytes()
        for pattern in ("*.py", "*.txt", "*.toml", "web/*")
        for path in HERE.glob(pattern)
        if path.is_file()
    }
    scope = "published" if public else str(root.resolve())
    basis = fingerprint(files, str(SCHEMA), revision, pin, fingerprint(generator), scope)
    return files, revision, pin, basis


def _index(root: Path, *, public: bool) -> Index:
    """Call under the worktree lock, including the final write."""
    path = output_dir(root).parent / "index.json"
    files, revision, pin, basis = _version(root, public=public)
    if public:
        from .sources import committed_files, require_clean_checkout

        require_clean_checkout(root)
        if files != committed_files(root, revision):
            msg = "The publication inputs differ from the committed source."
            raise ValueError(msg)
    elif path.exists():
        try:
            previous = json.loads(path.read_bytes())
        except json.JSONDecodeError:
            previous = {}
        if previous.get("basis") == basis:
            return previous
    index = _build(files, root, revision, pin, local=not public)
    if basis != _version(root, public=public)[-1]:
        msg = "Sources changed during indexing. Retry on the current revision."
        raise RuntimeError(msg)
    index["basis"] = basis
    if not public:
        _write(path, json.dumps(index, ensure_ascii=False, separators=(",", ":")))
    return index


def _lock(root: Path) -> FileLock:
    folder = output_dir(root).parent
    folder.mkdir(parents=True, exist_ok=True)
    return FileLock(folder / "index.lock", timeout=120)


def load(root: Path) -> Index:
    """Read the current worktree, refreshing stale data before serving a query."""
    with _lock(root):
        return _index(root, public=False)


def render(index: Index) -> str:
    """Embed a single index as inert JSON. Never interpret markers inside user code."""
    web = HERE / "web"
    template = (web / "index.html").read_text(encoding="utf-8")
    if not re.search(
        r'<meta\s+name="robots"\s+content="noindex(?:,\s*nofollow)?"', template, re.IGNORECASE
    ):
        msg = "The atlas must opt out of search indexing."
        raise ValueError(msg)
    payload = json.dumps(index, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    payload = payload.replace("&", r"\u0026").replace("<", r"\u003c").replace(">", r"\u003e")
    parts = {"MODEL": payload}
    for ext, name in (("css", "STYLE"), ("js", "APP")):
        parts[name] = "\n".join(p.read_text(encoding="utf-8") for p in sorted(web.glob("*." + ext)))
    if any(template.count(f"/*{key}*/") != 1 or not part for key, part in parts.items()):
        msg = "Missing or ambiguous atlas template content."
        raise ValueError(msg)
    return re.sub(r"/\*(STYLE|APP|MODEL)\*/", lambda m: parts[m[1]], template)


def build_html(root: Path, *, public: bool = False) -> Path:
    """Write the self-contained page, separating local output and deployment artifacts."""
    folder = output_dir(root)
    with _lock(root):
        index = _index(root, public=public)
        target = (folder.parent / "public" if public else folder) / "index.html"
        stamp = folder.parent / "rendered"
        if (
            not public
            and target.is_file()
            and stamp.is_file()
            and stamp.read_bytes() == index["basis"].encode()
        ):
            return target
        _write(target, render(index))
        if not public:
            _write(stamp, index["basis"])
        return target
