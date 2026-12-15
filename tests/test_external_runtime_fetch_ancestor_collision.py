from __future__ import annotations

import importlib.util
import io
import tarfile
from pathlib import Path
from types import ModuleType

import pytest

pytestmark = pytest.mark.unit

SUITES = ("avalanche_native_suite", "loss_of_plasticity_mnist")


def _module(suite: str) -> ModuleType:
    path = Path("external_runtimes") / suite / "fetch_source.py"
    spec = importlib.util.spec_from_file_location(f"{suite}_fetch_source", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _archive(path: Path, root: str, members: list[tuple[str, bytes]]) -> None:
    with tarfile.open(path, mode="w:gz") as archive:
        for name, data in members:
            info = tarfile.TarInfo(f"{root}/{name}")
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))


@pytest.mark.parametrize("suite", SUITES)
@pytest.mark.parametrize(
    "members",
    [
        [("a", b"x"), ("a/b", b"y")],
        [("a/b", b"y"), ("a", b"x")],
        [("a/b/c", b"y"), ("a/b", b"x")],
    ],
)
def test_extract_rejects_file_ancestor_collision_before_extracting(
    suite: str,
    members: list[tuple[str, bytes]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _module(suite)
    archive_path = tmp_path / "source.tar.gz"
    _archive(archive_path, module.SOURCE_DIRECTORY.name, members)
    monkeypatch.setattr(module, "_ARCHIVE_PATH", archive_path)
    with pytest.raises(ValueError, match="ancestor of another member"):
        module._extract()
