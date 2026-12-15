"""Corrupt reward archives must fail as ValueError, not zipfile tracebacks."""

from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path
from types import ModuleType

import pytest

from alberta_framework.benchmarks import (
    _foragax_open_screen_scorer as scorer_v2,
)
from alberta_framework.benchmarks import (
    _foragax_open_screen_scorer_v3 as scorer_v3,
)

pytestmark = pytest.mark.unit


def _payload(tmp_path: Path, archive_bytes: bytes) -> Path:
    data_dir = tmp_path / "result" / "data"
    data_dir.mkdir(parents=True)
    (data_dir / "0.npz").write_bytes(archive_bytes)
    return tmp_path


def _unsupported_compression_archive() -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_STORED) as archive:
        archive.writestr("rewards.npy", b"x" * 100)
    data = bytearray(buffer.getvalue())
    # Rewrite the local and central compression method to an unknown id;
    # zipfile then raises NotImplementedError when the member is opened.
    data[8:10] = (99).to_bytes(2, "little")
    central = data.find(b"PK\x01\x02")
    data[central + 10 : central + 12] = (99).to_bytes(2, "little")
    return bytes(data)


@pytest.mark.parametrize("scorer", [scorer_v2, scorer_v3])
@pytest.mark.parametrize(
    "archive_bytes",
    [b"not a zip archive at all", _unsupported_compression_archive()],
)
def test_corrupt_archive_is_a_value_error(
    scorer: ModuleType, archive_bytes: bytes, tmp_path: Path
) -> None:
    payload_root = _payload(tmp_path, archive_bytes)
    with pytest.raises(ValueError, match="corrupt or unsupported NPZ archive"):
        scorer.score_archives(payload_root, "result", [0], 1)


def test_v2_main_reports_corrupt_archive_as_exit_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload_root = _payload(tmp_path, b"not a zip archive at all")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "scorer",
            "--payload-root",
            str(payload_root),
            "--result-root",
            "result",
            "--horizon",
            "1",
            "--seed",
            "0",
        ],
    )
    with pytest.raises(SystemExit) as excinfo:
        scorer_v2.main()
    assert excinfo.value.code == 2
