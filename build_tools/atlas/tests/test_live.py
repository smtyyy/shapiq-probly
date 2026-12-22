"""Small offline preview checks independent of Sphinx, large examples and browser binaries."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from filelock import FileLock

from .. import live, sphinx_preview


def test_failed_updates_keep_last_revision_and_coalesce_saves(tmp_path: Path) -> None:
    async def run() -> None:
        calls = 0
        started = asyncio.Event()
        saved = asyncio.Event()
        failed = asyncio.Event()
        repaired = asyncio.Event()
        page = tmp_path / "index.html"
        page.write_text("Old", encoding="utf-8")

        async def edit() -> Path:
            nonlocal calls
            calls += 1
            if calls == 1:
                started.set()
                await saved.wait()
                return page
            if calls == 2:
                failed.set()
                msg = "Invalid source"
                raise ValueError(msg)
            page.write_text("New", encoding="utf-8")
            repaired.set()
            return page

        view = live._Preview("Atlas", tmp_path, edit)
        async with asyncio.timeout(5), asyncio.TaskGroup() as tasks:
            task = tasks.create_task(view.update())
            await started.wait()
            for _ in range(10):
                view.pending.set()
            saved.set()
            await failed.wait()
            assert calls == 2
            assert "Invalid source" in view.message
            assert page.read_text(encoding="utf-8") == "Old"
            revision = view.revision
            view.pending.set()
            await repaired.wait()
            assert not view.message
            assert view.revision != revision
            assert page.read_text(encoding="utf-8") == "New"
            task.cancel()

    asyncio.run(run())


def test_duplicate_uses_existing_session(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = tmp_path / ".local-checks/atlas"
    folder.mkdir(parents=True)
    links = folder / "live.txt"
    links.write_text("URLs of the running preview", encoding="utf-8")
    with FileLock(folder / "live.lock"):
        live.serve(tmp_path)
    assert links.is_file()
    assert links.read_text(encoding="utf-8") == capsys.readouterr().out


@pytest.mark.parametrize(
    "name",
    [
        "docs/source/sg_execution_times.rst",
        "docs/source/auto_examples/example.py",
        "docs/source/generated/entry.rst",
        "docs/source/gen_modules/backreferences/module.examples",
        "src/shapiq/__pycache__/module.pyc",
        "experiments/test/outputs/model.pt",
    ],
)
def test_generated_files_do_not_trigger_a_build(name: str) -> None:
    assert not sphinx_preview.source_file(Path(name))
    assert not live._watched(Path(name))


def test_input_dependencies_and_removals(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runs = []

    async def sphinx(source: Path, output: Path, *, fresh: bool) -> None:
        runs.append(fresh)
        if (source / "invalid.rst").exists():
            msg = "Invalid source"
            raise RuntimeError(msg)
        await asyncio.to_thread(output.mkdir, exist_ok=True)
        (output / "index.html").write_text(str(len(runs)), encoding="utf-8")

    monkeypatch.setattr(sphinx_preview, "_sphinx", sphinx)
    for name in ("docs/source", "src", "examples"):
        (tmp_path / name).mkdir(parents=True)
    doc = tmp_path / "docs/source/index.rst"
    doc.write_text("Example", encoding="utf-8")
    page = asyncio.run(sphinx_preview.build(tmp_path))
    assert page.read_text(encoding="utf-8") == "1"
    asyncio.run(sphinx_preview.build(tmp_path))
    assert runs == [True]

    for path in [
        "docs/source/index.rst",
        "examples/plot_example.py",
        "src/helper.py",
        "examples/util_dependency.py",
        "examples/reference.csv",
        "uv.lock",
    ]:
        (tmp_path / path).write_text("Change", encoding="utf-8")
        asyncio.run(sphinx_preview.build(tmp_path))
    assert runs == [True, False, False, True, True, True, True]

    invalid = tmp_path / "docs/source/invalid.rst"
    invalid.touch()
    with pytest.raises(RuntimeError, match="Invalid source"):
        asyncio.run(sphinx_preview.build(tmp_path))
    assert page.read_text(encoding="utf-8") == "7"
    invalid.unlink()
    (tmp_path / "examples/plot_example.py").unlink()
    asyncio.run(sphinx_preview.build(tmp_path))
    assert page.read_text(encoding="utf-8") == "9"
    assert runs[-1]


def test_staging_rejects_mixed_inputs(tmp_path: Path) -> None:
    page = tmp_path / "docs/source/index.rst"
    page.parent.mkdir(parents=True)
    page.write_text("Old", encoding="utf-8")
    initial = sphinx_preview.inputs(tmp_path)
    page.write_text("New", encoding="utf-8")
    with pytest.raises(RuntimeError, match="changed while preparing"):
        sphinx_preview._stage(tmp_path, fresh=True, changed=initial)
