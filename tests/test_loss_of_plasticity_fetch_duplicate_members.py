from __future__ import annotations

import importlib.util
import io
import tarfile
from pathlib import Path
from types import ModuleType

import pytest

pytestmark = pytest.mark.unit

ROOT = Path("external_runtimes/loss_of_plasticity_mnist")


def _fetch_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "lop_fetch_source_test", ROOT / "fetch_source.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_extract_rejects_duplicate_member_paths_before_extraction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fetch = _fetch_module()
    archive_path = tmp_path / "source.tar.gz"
    root = f"loss-of-plasticity-{fetch.SOURCE_COMMIT}"
    with tarfile.open(archive_path, mode="w:gz") as archive:
        for payload in (b"first", b"second"):
            info = tarfile.TarInfo(f"{root}/module.py")
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
    monkeypatch.setattr(fetch, "_ARCHIVE_PATH", archive_path)
    with pytest.raises(ValueError, match="duplicate member path"):
        fetch._extract()
