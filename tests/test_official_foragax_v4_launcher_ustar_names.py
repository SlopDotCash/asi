"""USTAR member-name gate for the official Foragax v4 launcher."""

from __future__ import annotations

from pathlib import Path

import pytest

from alberta_framework.benchmarks import _official_foragax_v4_launcher as launcher

pytestmark = pytest.mark.unit


def _output_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, Path]:
    monkeypatch.setattr(launcher, "OUTPUT_ROOT", tmp_path)
    stdout_log = tmp_path / "stdout.log"
    stderr_log = tmp_path / "stderr.log"
    stdout_log.write_bytes(b"out")
    stderr_log.write_bytes(b"err")
    results = tmp_path / "official-results"
    results.mkdir()
    return stdout_log, stderr_log


def test_output_members_rejects_name_ustar_cannot_encode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stdout_log, stderr_log = _output_root(tmp_path, monkeypatch)
    # A single path component over the 100-byte USTAR name field cannot be
    # split into prefix/name, so tarfile raises ValueError while writing.
    (tmp_path / "official-results" / ("a" * 101)).write_bytes(b"x")

    with pytest.raises(launcher.LauncherError, match="not USTAR-encodable"):
        launcher._output_members(stdout_log, stderr_log)


def test_output_members_accepts_encodable_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stdout_log, stderr_log = _output_root(tmp_path, monkeypatch)
    (tmp_path / "official-results" / "result.json").write_bytes(b"{}")

    members = launcher._output_members(stdout_log, stderr_log)

    assert [name for name, _path in members] == [
        "official-results/result.json",
        "stdout.log",
        "stderr.log",
    ]
