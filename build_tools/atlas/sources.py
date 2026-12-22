"""Read the current checkout and the exact official probly tree without importing either."""

from __future__ import annotations

import hashlib
import io
import json
import re
import shutil
import subprocess
import tarfile
import tomllib
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator

HERE = Path(__file__).resolve().parent
PROBLY = "pwhofman/probly"
FORK = "smtyyy/shapiq-probly"
FOLDERS = ("src", "tests", "docs/source", "examples", "tutorials", "experiments")
SUFFIXES = frozenset(
    [
        ".py",
        ".pyi",
        ".c",
        ".cc",
        ".cpp",
        ".h",
        ".hpp",
        ".cxx",
        ".hxx",
        ".md",
        ".mdx",
        ".rst",
        ".ipynb",
        ".js",
        ".mjs",
        ".ts",
        ".css",
        ".html",
        ".yaml",
        ".yml",
        ".toml",
        ".bib",
        ".txt",
    ]
)
_ARTIFACTS = frozenset({"data", "outputs", "models", "results"})


def excluded(path: Path) -> bool:
    """Ignore caches everywhere while retaining packages such as src/probly/models."""
    if any(part.startswith(".") or part in {"node_modules", "__pycache__"} for part in path.parts):
        return True
    return path.parts[0] != "src" and bool(_ARTIFACTS.intersection(path.parts))


def _git(root: Path, *args: str) -> bytes:
    git = shutil.which("git")
    if not git:
        msg = "Install Git to use the developer atlas."
        raise RuntimeError(msg)
    return subprocess.check_output([git, *args], cwd=root)  # noqa: S603


def head(root: Path) -> str:
    """Identify the exact Git checkout, including detached commits."""
    return _git(root, "rev-parse", "HEAD").decode().strip()


def probly_commit(root: Path) -> str:
    """Resolve the single active source of truth for the reference revision."""
    settings = root / "build_tools/atlas/reference.toml"
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    extra = project["project"].get("optional-dependencies", {}).get("probly")
    if settings.is_file() and extra is None:
        commit = tomllib.loads(settings.read_text(encoding="utf-8"))["commit"]
    elif not settings.exists() and extra:
        packages = tomllib.loads((root / "uv.lock").read_text(encoding="utf-8"))["package"]
        sources = [p["source"].get("git", "") for p in packages if p["name"] == "probly"]
        url = f"https://github.com/{PROBLY}.git"
        commit = sources[0].partition("#")[2] if len(sources) == 1 else ""
        if (
            sources != [f"{url}?rev={commit}#{commit}"]
            or f"probly @ git+{url}@{commit}" not in extra
        ):
            msg = "The probly dependency and lockfile must pin the same upstream revision."
            raise ValueError(msg)
    else:
        msg = "Specify exactly one probly source: the reference or the locked extra."
        raise ValueError(msg)
    if not re.fullmatch("[0-9a-f]{40}", commit):
        msg = "Expected a full probly commit ID."
        raise ValueError(msg)
    return commit


def _allowed(path: Path) -> bool:
    if path == Path("LICENSE"):
        return True
    if not any(path.is_relative_to(folder) for folder in FOLDERS):
        return False
    if excluded(path):
        return False
    if path.name in {"data.js", "figures-data.js", "sg_execution_times.rst", "_version.py"}:
        return False
    return path.name == "py.typed" or path.suffix in SUFFIXES


def _source(path: Path, data: bytes) -> bytes:
    if path.suffix != ".ipynb":
        return data
    cells = json.loads(data)["cells"]
    return json.dumps(
        {"cells": [{"cell_type": c["cell_type"], "source": c["source"]} for c in cells]}
    ).encode()


def working_files(root: Path) -> dict[Path, bytes]:
    """Read saved files, respecting Git ignores and refusing links outside the checkout."""
    paths = _git(
        root,
        "ls-files",
        "-z",
        "--cached",
        "--others",
        "--exclude-standard",
        "--",
        "LICENSE",
        *FOLDERS,
    )
    files = {}
    for raw in sorted(set(paths.split(b"\0"))):
        path = Path(raw.decode())
        entry = root / path
        if _allowed(path) and entry.is_file() and entry.resolve() == entry:
            files[path] = _source(path, entry.read_bytes())
    return files


def _archive(repo: Path, commit: str) -> Iterator[tuple[Path, bytes]]:
    content = _git(repo, "archive", "--format=tar", commit)
    with tarfile.open(fileobj=io.BytesIO(content), mode="r:") as archive:
        for member in archive:
            path = Path(member.name)
            if member.isfile() and _allowed(path):
                stream = archive.extractfile(member)
                if stream is not None:
                    yield path, _source(path, stream.read())


def committed_files(root: Path, revision: str) -> dict[Path, bytes]:
    """Independently verify that all files in a public snapshot came from the commit."""
    return dict(_archive(root, revision))


def reference_files(root: Path, commit: str) -> dict[Path, bytes]:
    """Fetch a single pinned tree once. Never execute upstream scripts or checkout hooks."""
    repo = root / ".local-checks/atlas/probly.git"
    if not repo.exists():
        _git(root, "init", "--bare", "--quiet", str(repo))
    if (
        commit
        not in _git(repo, "for-each-ref", "--format=%(objectname)", "refs/atlas")
        .decode()
        .splitlines()
    ):
        _git(
            repo,
            "fetch",
            "--quiet",
            "--depth=1",
            "--no-tags",
            f"https://github.com/{PROBLY}.git",
            f"{commit}:refs/atlas/{commit}",
        )
    return dict(_archive(repo, commit))


def fingerprint(files: dict[Path, bytes], *versions: str) -> str:
    """Distinguish source, generator, and schema changes even if the Git revision is unchanged."""
    digest = hashlib.sha256(json.dumps(versions).encode())
    for path in sorted(files):
        digest.update(path.as_posix().encode() + b"\0" + hashlib.sha256(files[path]).digest())
    return digest.hexdigest()


def require_clean_checkout(root: Path) -> None:
    """Keep local edits out of the Pages artifact."""
    if _git(root, "status", "--porcelain", "--untracked-files=all"):
        msg = "Publish from a clean Git checkout without local files."
        raise RuntimeError(msg)
