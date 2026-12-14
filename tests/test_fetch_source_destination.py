"""The external-runtime fetchers must refuse a pre-planted destination link.

``Path.exists()`` follows symlinks, so a broken symlink at the destination
passed the "must start absent" check and ``extractall`` then wrote through
the link to wherever it pointed.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

pytestmark = pytest.mark.unit

SUITES = ("avalanche_native_suite", "loss_of_plasticity_mnist")


def _module(suite: str) -> ModuleType:
    path = Path("external_runtimes") / suite / "fetch_source.py"
    spec = importlib.util.spec_from_file_location(f"{suite}_fetch_source_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("suite", SUITES)
def test_broken_symlink_destination_is_refused_before_download(
    suite: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _module(suite)
    destination = tmp_path / "source"
    destination.symlink_to(tmp_path / "elsewhere")  # broken: exists() is False
    assert not destination.exists()
    monkeypatch.setattr(module, "SOURCE_DIRECTORY", destination)
    monkeypatch.setattr(module, "_ARCHIVE_PATH", tmp_path / "archive.tar.gz")

    def _no_download() -> None:
        raise AssertionError("download must not start")

    monkeypatch.setattr(module, "_download", _no_download)
    with pytest.raises(ValueError, match="must start absent"):
        module.main()


@pytest.mark.parametrize("suite", SUITES)
def test_broken_symlink_archive_path_is_refused_before_download(
    suite: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _module(suite)
    archive = tmp_path / "archive.tar.gz"
    archive.symlink_to(tmp_path / "elsewhere.tar.gz")
    monkeypatch.setattr(module, "SOURCE_DIRECTORY", tmp_path / "source")
    monkeypatch.setattr(module, "_ARCHIVE_PATH", archive)

    def _no_download() -> None:
        raise AssertionError("download must not start")

    monkeypatch.setattr(module, "_download", _no_download)
    with pytest.raises(ValueError, match="must start absent"):
        module.main()
