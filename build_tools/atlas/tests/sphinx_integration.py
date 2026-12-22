"""Opt-in local server and Sphinx-Gallery integration. Run explicitly with pytest after setup --docs."""

from __future__ import annotations

import asyncio
import shutil
import subprocess
import sys
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import pytest
from aiohttp import ClientSession

from .. import live, sphinx_preview

if TYPE_CHECKING:
    from pathlib import Path


def _project(root: Path) -> None:
    docs = root / "docs/source"
    examples = root / "examples"
    docs.mkdir(parents=True)
    examples.mkdir()
    (root / "src").mkdir()
    (docs / "conf.py").write_text(
        """import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
project = "Preview check"
extensions = ["sphinx.ext.autodoc", "sphinx_gallery.gen_gallery"]
sphinx_gallery_conf = {
    "examples_dirs": ["../../examples"],
    "gallery_dirs": ["auto_examples"],
    "run_stale_examples": True,
    "abort_on_example_error": True,
}
""",
        encoding="utf-8",
    )
    (docs / "index.rst").write_text(
        "API\n===\n\n.. autofunction:: sample.score\n\n.. toctree::\n\n   auto_examples/index\n",
        encoding="utf-8",
    )
    (examples / "README.rst").write_text("Gallery\n=======\n", encoding="utf-8")
    (examples / "plot_score.py").write_text(
        '''"""Calculate a score
=================

Render the current implementation.
"""

from sample import score
import matplotlib.pyplot as plt

print("Result:", score())
plt.plot([0, 1], [0, score()])
plt.ylim(0, 10)
plt.show()
''',
        encoding="utf-8",
    )


def _result(root: Path) -> tuple[str, str, bytes]:
    html = root / "docs/build/html"
    return (
        (html / "index.html").read_text(encoding="utf-8"),
        (html / "auto_examples/plot_score.html").read_text(encoding="utf-8"),
        (html / "_images/sphx_glr_plot_score_001.png").read_bytes(),
    )


def test_gallery_tracks_imported_code_and_recovers(tmp_path: Path) -> None:
    root = tmp_path / "source with spaces"
    _project(root)
    code = root / "src/sample.py"
    code.write_text('def score():\n    """First score."""\n    return 3\n', encoding="utf-8")
    sphinx_preview.full_build(root)
    first = _result(root)
    assert "First score." in first[0]
    assert "Result: 3" in first[1]
    docs = root / "docs/source/index.rst"
    docs.write_text(docs.read_text(encoding="utf-8") + "\nNew text.\n", encoding="utf-8")
    asyncio.run(sphinx_preview.build(root))
    updated = _result(root)
    assert "New text." in updated[0]
    assert updated[2] == first[2]
    code.write_text('def score():\n    """Other score."""\n    return 8\n', encoding="utf-8")
    asyncio.run(sphinx_preview.build(root))
    after = _result(root)
    assert "Other score." in after[0]
    assert "Result: 8" in after[1]
    assert first[2] != after[2]
    clean = tmp_path / "fresh"
    shutil.copytree(root, clean, ignore=shutil.ignore_patterns("build"))
    subprocess.run(
        [sys.executable, "-m", "sphinx", "-W", "-b", "html", "docs/source", "docs/build/html"],
        cwd=clean,
        check=True,
    )
    reference = _result(clean)
    assert "Other score." in reference[0]
    assert "Result: 8" in reference[1]
    assert after[2] == reference[2]

    original = code.read_text(encoding="utf-8")
    code.write_text("syntax error!", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Sphinx failed"):
        asyncio.run(sphinx_preview.build(root))
    assert _result(root) == after
    code.write_text(original, encoding="utf-8")
    asyncio.run(sphinx_preview.build(root))
    assert _result(root)[2] == reference[2]


def test_ports_serve_only_their_own_site(tmp_path: Path) -> None:
    async def run() -> None:
        views = []
        for name in ("Atlas", "Documentation"):
            folder = tmp_path / name
            folder.mkdir()
            page = f"<html><body>{name}</body></html>"
            (folder / "index.html").write_text(page, encoding="utf-8")
            (folder / "extra.js").write_text("private", encoding="utf-8")
            (folder / ".buildinfo").write_text("private", encoding="utf-8")
            views.append(live._Preview(name, folder, AsyncMock()))

        async with (
            live._listen(views[0], 0) as atlas_url,
            live._listen(views[1], int(atlas_url.split(":")[-1].strip("/"))) as docs_url,
            ClientSession() as client,
        ):
            assert atlas_url != docs_url
            for view, url in zip(views, (atlas_url, docs_url), strict=True):
                async with client.get(url) as response:
                    html = await response.text()
                    assert view.name in html
                    assert view.revision in html
                    assert "location.reload()" in html
                    assert response.headers["Cache-Control"] == "no-store"
                async with client.get(url + "__preview") as response:
                    assert (await response.json())["revision"] == view.revision
                async with client.get(url, headers={"Host": "invalid.example"}) as response:
                    assert response.status == 403
                async with client.get(url + ".buildinfo") as response:
                    assert response.status == 404
                async with client.get(url + "extra.js") as response:
                    assert response.status == (404 if view.name == "Atlas" else 200)
                async with client.post(url) as response:
                    assert response.status == 405

    asyncio.run(run())
