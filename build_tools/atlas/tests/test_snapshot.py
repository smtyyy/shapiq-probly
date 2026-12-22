"""Exercise the same saved source changes in the browser payload, CLI and real MCP."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import TextContent

from .. import analysis, snapshot, sources
from ..queries import Queries

PIN = "a" * 40
PROJECT = "[project]\nname = 'fixture'\n"
PHASES = [{"id": "s2", "anchors": ["shapiq.game.Game"]}, {"id": "p0", "anchors": []}]


def _git(root: Path, *args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=root, text=True).strip()


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    for name in ("GIT_DIR", "GIT_INDEX_FILE", "GIT_WORK_TREE", "GIT_COMMON_DIR"):
        monkeypatch.delenv(name, raising=False)
    root = (tmp_path / "atlas checkout").resolve()
    for folder in ("src/shapiq", "tests", "build_tools/atlas", "experiments"):
        (root / folder).mkdir(parents=True)
    (root / "LICENSE").write_text("Test license", encoding="utf-8")
    (root / ".gitignore").write_text(".local-checks/\nsecret.py\n", encoding="utf-8")
    (root / "src/shapiq/game.py").write_text(
        "class Game:\n    def score(self):\n        return 1\n", encoding="utf-8"
    )
    (root / "tests/test_game.py").write_text(
        "from shapiq.game import Game\nassert Game().score() == 1\n", encoding="utf-8"
    )
    (root / "pyproject.toml").write_text(PROJECT, encoding="utf-8")
    (root / "build_tools/atlas/reference.toml").write_text(f'commit = "{PIN}"', encoding="utf-8")
    _git(root, "init", "--quiet")
    _git(root, "add", ".")
    _git(
        root,
        "-c",
        "user.email=test@example.org",
        "-c",
        "user.name=Atlas",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-qm",
        "fixture",
    )
    monkeypatch.setattr(analysis, "PHASES", PHASES)
    monkeypatch.setattr(
        snapshot,
        "reference_files",
        lambda *_: {Path("LICENSE"): b"Fixture", Path("src/probly/__init__.py"): b""},
    )
    return root


def _model(path):
    text = path.read_text(encoding="utf-8")
    assert '<meta name="robots" content="noindex' in text
    content = text.split('id="model">', 1)[1].split("</script>", 1)[0]
    return json.loads(content)


def test_reference_must_match_exact_lock_and_official_source(checkout):
    assert sources.probly_commit(checkout) == PIN
    url = "https://github.com/pwhofman/probly.git"
    (checkout / "pyproject.toml").write_text(
        f"{PROJECT}[project.optional-dependencies]\nprobly = ['probly @ git+{url}@{PIN}']",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="exactly one"):
        sources.probly_commit(checkout)
    (checkout / "build_tools/atlas/reference.toml").unlink()
    for repo, sha in ((url.replace("pwhofman", "fork"), PIN), (url, "b" * 40), (url, PIN)):
        (checkout / "uv.lock").write_text(
            f"[[package]]\nname = 'probly'\nsource = {{git = '{repo}?rev={sha}#{sha}'}}",
            encoding="utf-8",
        )
        if sha == PIN and repo == url:
            assert sources.probly_commit(checkout) == PIN
        else:
            with pytest.raises(ValueError, match="lockfile"):
                sources.probly_commit(checkout)


def test_publication_isolated_from_untracked_files_and_private_outputs(checkout):
    clean = _model(snapshot.build_html(checkout, public=True))
    assert clean["projects"]["shapiq"]["commit"] == _git(checkout, "rev-parse", "HEAD")
    assert not clean["projects"]["shapiq"]["local"]
    for folder in ("models", "outputs", "data", "results"):
        path = checkout / "experiments" / folder
        path.mkdir()
        (path / "local.py").write_text("PRIVATE", encoding="utf-8")
    (checkout / "src/secret.py").write_text("PRIVATE", encoding="utf-8")
    (checkout / "experiments/input.ipynb").write_text(
        json.dumps(
            {
                "cells": [
                    {
                        "cell_type": "code",
                        "source": ["print('</script>/*STYLE*/')"],
                        "outputs": ["PRIVATE"],
                        "metadata": {"secret": "PRIVATE"},
                    }
                ],
                "metadata": {"secret": "PRIVATE"},
            }
        ),
        encoding="utf-8",
    )
    page = snapshot.build_html(checkout)
    model = _model(page)
    assert "PRIVATE" not in page.read_text(encoding="utf-8")
    assert any("</script>/*STYLE*/" in f["source"] for f in model["files"])
    assert str(checkout) not in page.read_text(encoding="utf-8")
    with pytest.raises(RuntimeError, match="clean"):
        snapshot.build_html(checkout, public=True)


def test_unresolved_integration_cannot_be_published(checkout):
    bridge = checkout / "build_tools/atlas/bridges.toml"
    bridge.write_text(
        '[[bridge]]\ntitle="Invalid"\nsource="s2"\ntarget="s2"\nanchors=["lost"]', encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Missing atlas anchor: lost"):
        snapshot.load(checkout)
    bridge.write_text('[bindings]\n"shapiq.game"=["invalid"]', encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown phase"):
        snapshot.load(checkout)


def test_packages_named_models_are_distinct_from_local_model_artifacts(checkout):
    module = Path("src/shapiq/models/predictor.py")
    (checkout / module.parent).mkdir()
    (checkout / module).write_text("class Predictor: pass", encoding="utf-8")
    assert module in sources.working_files(checkout)


def test_worktrees_do_not_share_handles(checkout, tmp_path):
    other = tmp_path / "other"
    shutil.copytree(checkout, other)
    symbol = Queries(checkout).get_symbol("Game")
    assert isinstance(symbol["id"], str)
    with pytest.raises(ValueError, match="stale"):
        Queries(other).get_source(symbol["id"])
    with pytest.raises(ValueError, match="limit"):
        Queries(other).search_code("Game", limit=51)


def test_mcp_cli_and_html_follow_saved_edits(checkout):
    # Use the real entry points with the same small offline reference in each process.
    script = f"""
import sys
from pathlib import Path
sys.path.insert(0, {str(sources.HERE.parent)!r})
import dev
from atlas import snapshot, analysis
analysis.PHASES = {PHASES!r}
snapshot.reference_files = lambda *_: {{Path("LICENSE"): b"Fixture", Path("src/probly/__init__.py"): b""}}
dev.ROOT = Path.cwd()
raise SystemExit(dev.main())
"""
    args = ["-c", script, "atlas"]
    client = StdioServerParameters(command=sys.executable, args=[*args, "mcp"], cwd=checkout)
    expected = json.loads(
        subprocess.check_output(
            [sys.executable, *args, "search", "score"], cwd=checkout, env=os.environ.copy()
        )
    )
    model = _model(snapshot.build_html(checkout))
    assert model["basis"] == expected["basis"]

    async def verify():
        async with stdio_client(client) as (read, write), ClientSession(read, write) as session:
            await session.initialize()
            tools = (await session.list_tools()).tools
            assert all(t.annotations and t.annotations.readOnlyHint for t in tools)
            result = await session.call_tool("search_symbols", {"query": "score"})
            assert result.structuredContent == expected
            symbol = expected["items"][0]
            assert symbol["path"] == "src/shapiq/game.py"
            assert symbol["line"] == 2
            call = {"symbol": symbol["id"]}
            before = await session.call_tool("get_source", call)
            assert before.structuredContent is not None
            assert before.structuredContent["items"][-1]["text"].strip() == "return 1"
            target = checkout / symbol["path"]
            target.write_text(
                target.read_text(encoding="utf-8").replace("1", "2"), encoding="utf-8"
            )
            stale = await session.call_tool("get_source", call)
            assert isinstance(stale.content[0], TextContent)
            assert stale.isError and "stale" in stale.content[0].text
            after = await session.call_tool("get_source", {"symbol": symbol["symbol"]})
            assert after.structuredContent is not None
            assert after.structuredContent["items"][-1]["text"].strip() == "return 2"
            new = _model(snapshot.build_html(checkout))
            assert after.structuredContent["id"].startswith(new["basis"] + ":")
            assert new["basis"] != model["basis"]
            target.write_text("class Game:\n    pass\n", encoding="utf-8")
            gone = await session.call_tool("search_symbols", {"query": "score"})
            assert gone.structuredContent is not None
            assert gone.structuredContent["total"] == 0

    asyncio.run(verify())
