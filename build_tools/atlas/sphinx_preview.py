"""Build the complete Sphinx site and publish only successful, consistent revisions."""

from __future__ import annotations

import asyncio
import hashlib
import json
import shutil
import sys
from pathlib import Path

from filelock import FileLock, Timeout

from ._garage_assets import PREVIEW_FILES, verify_assets

_SOURCE_DIRS = ("src", "examples", "docs/source")
_GENERATED = {"generated", "auto_examples", "gen_modules", "sg_execution_times.rst"}


def source_file(path: Path) -> bool:
    """Identify authored inputs relative to the worktree, excluding Sphinx's own writes."""
    if any(part.startswith(".") or part.endswith(".egg-info") for part in path.parts):
        return False
    if "__pycache__" in path.parts or path.suffix in {".pyc", ".pyo"}:
        return False
    if path in PREVIEW_FILES:
        return True
    if path.parts[:2] == ("docs", "source"):
        return not (
            (len(path.parts) > 2 and path.parts[2] in _GENERATED)
            or (path.parts[2:3] == ("demos",) and "compute" in path.parts)
        )
    return path.parts[0] in {"src", "examples", "pyproject.toml", "uv.lock"}


def inputs(root: Path) -> dict[str, str]:
    """Fingerprint dependencies across restarts, including same-size, same-second edits."""
    files = [root / "pyproject.toml", root / "uv.lock"]
    for folder in _SOURCE_DIRS:
        for directory, children, names in (root / folder).walk():
            children[:] = [d for d in children if source_file((directory / d).relative_to(root))]
            files.extend(directory / name for name in names)
    revision = {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in files
        if source_file(path.relative_to(root)) and path.is_file() and not path.is_symlink()
    }
    verify_assets(root, revision)
    return revision


def record_build(root: Path, revision: dict[str, str]) -> None:
    """Record successful inputs only after the entire strict HTML build has finished."""
    marker = root / "docs/build/.verified.json"
    pending = marker.with_suffix(".tmp")
    pending.write_text(json.dumps(revision, sort_keys=True), encoding="utf-8")
    pending.replace(marker)


def _previous(build: Path) -> dict[str, str]:
    if not (build / "html/index.html").is_file():
        return {}
    try:
        version = json.loads((build / ".verified.json").read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}
    return version if isinstance(version, dict) else {}


def _full_run(changed: set[str]) -> bool:
    # Gallery caches hash the example script, not the modules or data that it imports.
    for name in changed:
        if name.startswith("docs/source/") and not name.endswith(".py"):
            continue
        if name.startswith("examples/") and Path(name).match("plot_*.py"):
            continue
        return True
    return False


def _stage(root: Path, *, fresh: bool, changed: dict[str, str]) -> Path:
    """Keep edits during a long example run and stale generated pages out of that run."""
    build = root / "docs/build"
    workspace = build / ".sphinx"
    pending = build / ".pending"
    if pending.exists():
        shutil.rmtree(pending)
    if fresh:
        if workspace.exists():
            shutil.rmtree(workspace)
    else:
        shutil.copytree(build / "html", pending)
    for name, digest in changed.items():
        target = workspace / name
        target.parent.mkdir(parents=True, exist_ok=True)
        content = (root / name).read_bytes()
        if hashlib.sha256(content).hexdigest() != digest:
            msg = f"{name} changed while preparing the documentation. Another update is required."
            raise RuntimeError(msg)
        target.write_bytes(content)
    return workspace / "docs/source"


async def _sphinx(source: Path, output: Path, *, fresh: bool) -> None:
    arguments = ["-m", "sphinx", "-W", "--keep-going", "-b", "html"]
    if fresh:
        arguments.append("-E")
    else:
        arguments.extend(["-D", "sphinx_gallery_conf.run_stale_examples=False"])
    process = await asyncio.create_subprocess_exec(
        sys.executable, "-B", *arguments, ".", str(output), cwd=source
    )
    try:
        result = await process.wait()
    except asyncio.CancelledError:
        if process.returncode is None:
            process.terminate()
            try:
                await asyncio.wait_for(process.wait(), timeout=5)
            except TimeoutError:
                process.kill()
                await process.wait()
        raise
    if result:
        msg = f"Sphinx failed (exit {result}). See the build log in the terminal."
        raise RuntimeError(msg)


def _publish(build: Path) -> None:
    """Replace the served directory between requests. Roll back on a failed rename."""
    current, previous = build / "html", build / ".previous"
    if current.exists():
        current.rename(previous)
    try:
        (build / ".pending").rename(current)
    except OSError:
        if previous.exists():
            previous.rename(current)
        raise


async def build(root: Path, *, force: bool = False) -> Path:
    """Update docs after edits, reusing verified examples only when safe.

    Args:
        root: Worktree containing the project and its isolated development environment.
        force: Run the entire gallery even if the existing build is still current.

    Returns:
        The entry page of the last successful build.

    Raises:
        RuntimeError: Another build is running, or Sphinx failed.
    """
    build_dir = root / "docs/build"
    build_dir.mkdir(parents=True, exist_ok=True)
    lock = FileLock(build_dir / ".sphinx.lock")
    while True:
        try:
            lock.acquire(blocking=False)
            break
        except Timeout as exc:
            if force:
                msg = "A documentation build is already running in this worktree."
                raise RuntimeError(msg) from exc
            await asyncio.sleep(0.5)
    try:
        previous = build_dir / ".previous"
        if previous.exists():
            if (build_dir / "html").exists():
                await asyncio.to_thread(shutil.rmtree, previous)
            else:
                previous.rename(build_dir / "html")
        revision = await asyncio.to_thread(inputs, root)
        before = _previous(build_dir)
        index = build_dir / "html/index.html"
        if before == revision and before and index.is_file() and not force:
            return index
        changed = {path: digest for path, digest in revision.items() if before.get(path) != digest}
        fresh = (
            force
            or not before
            or bool(before.keys() - revision.keys())
            or _full_run(set(changed))
            or not (build_dir / ".sphinx/docs/source").is_dir()
        )
        (build_dir / ".verified.json").unlink(missing_ok=True)
        source = await asyncio.to_thread(
            _stage, root, fresh=fresh, changed=revision if fresh else changed
        )
        await _sphinx(source, build_dir / ".pending", fresh=fresh)
        if revision != await asyncio.to_thread(inputs, root):
            msg = "Sources changed while building. Another update is required."
            raise RuntimeError(msg)
        _publish(build_dir)
        record_build(root, revision)
        if previous.exists():
            await asyncio.to_thread(shutil.rmtree, previous)
    finally:
        lock.release()
    return index


def full_build(root: Path) -> None:
    """Run the regular strict Sphinx build with every gallery example."""
    page = asyncio.run(build(root, force=True))
    sys.stdout.write(f"Published HTML in {page.parent}.\n")
