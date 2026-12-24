"""Captured workload logs must pass the same output-member checks."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from alberta_framework.benchmarks import _official_foragax_v4_launcher as launcher


def _output_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    monkeypatch.setattr(launcher, "OUTPUT_ROOT", tmp_path)
    stdout_log = tmp_path / "stdout.log"
    stderr_log = tmp_path / "stderr.log"
    stdout_log.write_bytes(b"out")
    stderr_log.write_bytes(b"err")
    return stdout_log, stderr_log


def test_regular_logs_are_collected_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stdout_log, stderr_log = _output_root(tmp_path, monkeypatch)
    (tmp_path / "result.bin").write_bytes(b"data")
    members = launcher._output_members(stdout_log, stderr_log)
    assert [name for name, _ in members] == ["result.bin", "stdout.log", "stderr.log"]


def test_hardlinked_log_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stdout_log, stderr_log = _output_root(tmp_path, monkeypatch)
    os.link(stdout_log, tmp_path / "alias.log")
    with pytest.raises(launcher.LauncherError, match="unsafe workload output"):
        launcher._output_members(stdout_log, stderr_log)


def test_oversized_log_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stdout_log, stderr_log = _output_root(tmp_path, monkeypatch)
    monkeypatch.setattr(launcher, "_MAX_MEMBER_BYTES", 2)
    with pytest.raises(launcher.LauncherError, match="unsafe workload output"):
        launcher._output_members(stdout_log, stderr_log)
