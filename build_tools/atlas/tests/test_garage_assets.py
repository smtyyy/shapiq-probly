"""Validate the actual published bundle without ML imports or raw prediction archives."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from ..sphinx_preview import inputs, source_file


def test_partial_demo_update_is_rejected(tmp_path: Path) -> None:
    demo = Path("docs/source/demos/probly")
    source = Path(__file__).resolve().parents[3] / demo
    target = tmp_path / demo
    shutil.copytree(source / "assets", target / "assets")
    (target / "compute").mkdir()
    for name in ("scenes.toml", "garage_solo.png", "README.md"):
        shutil.copyfile(source / "compute" / name, target / "compute" / name)
        assert source_file(demo / "compute" / name)
    baseline = inputs(tmp_path)
    for name in ("scenes.toml", "garage_solo.png", "README.md"):
        assert (demo / "compute" / name).as_posix() in baseline
    assert not source_file(demo / "compute/train_heads.py")
    photo = target / "compute/garage_solo.png"
    photo.write_bytes(b"partial")
    with pytest.raises(ValueError, match=r"garage_solo\.png"):
        inputs(tmp_path)
    shutil.copyfile(source / "compute/garage_solo.png", photo)
    for name in ("garage-parts.json", "garage.png", "training.json", "data.js"):
        path = target / "assets" / name
        path.write_text("partial", encoding="utf-8")
        with pytest.raises(ValueError, match=name):
            inputs(tmp_path)
        shutil.copyfile(source / "assets" / name, path)
    entry = target / "assets/data.js"
    entry.write_text(
        entry.read_text(encoding="utf-8").replace("garage.png", "new.png"), encoding="utf-8"
    )
    with pytest.raises(ValueError, match=r"data\.js"):
        inputs(tmp_path)
    shutil.copyfile(source / "assets/data.js", entry)
    (target / "assets" / "predictions.json").unlink()
    with pytest.raises(ValueError, match=r"predictions\.json"):
        inputs(tmp_path)
    shutil.copyfile(source / "assets/predictions.json", target / "assets/predictions.json")
    assert inputs(tmp_path) == baseline
