"""Optional imports distinguish missing packages from errors inside installed packages."""

from __future__ import annotations

import pytest

from shapiq_games import _optional


@pytest.mark.parametrize("missing", ["example", "example.module"])
def test_missing_package_names_the_extra(monkeypatch, missing):
    def missing_module(name):
        raise ModuleNotFoundError(name, name=missing)

    monkeypatch.setattr(_optional.importlib, "import_module", missing_module)
    with pytest.raises(ImportError, match=r"example.module.*testing.*shapiq\[games\]"):
        _optional.require("example.module", purpose="testing")


@pytest.mark.parametrize("error", [ModuleNotFoundError(name="dependency"), ImportError("bad ABI")])
def test_broken_installation_keeps_original_error(monkeypatch, error):
    def broken_module(name):
        raise error

    monkeypatch.setattr(_optional.importlib, "import_module", broken_module)
    with pytest.raises(ImportError) as caught:
        _optional.require("example")
    assert caught.value is error
