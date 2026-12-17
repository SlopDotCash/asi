"""The launcher member bound must trip during traversal, not after sorting it."""

from __future__ import annotations

from pathlib import Path

import pytest

from alberta_framework.benchmarks import _official_foragax_v4_launcher as launcher

pytestmark = pytest.mark.unit


def test_output_members_aborts_traversal_once_member_bound_is_exceeded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(launcher, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr(launcher, "_MAX_MEMBERS", 4)
    stdout_log = tmp_path / "stdout.log"
    stderr_log = tmp_path / "stderr.log"
    stdout_log.write_bytes(b"out")
    stderr_log.write_bytes(b"err")
    for index in range(3):
        (tmp_path / f"result-{index}.bin").write_bytes(b"data")

    # Three result files plus the two captured logs exceed the bound of four;
    # the third result must trip it during the walk.
    with pytest.raises(launcher.LauncherError, match="too many members"):
        launcher._output_members(stdout_log, stderr_log)


def test_output_members_keeps_sorted_order_within_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(launcher, "OUTPUT_ROOT", tmp_path)
    stdout_log = tmp_path / "stdout.log"
    stderr_log = tmp_path / "stderr.log"
    stdout_log.write_bytes(b"out")
    stderr_log.write_bytes(b"err")
    (tmp_path / "b.bin").write_bytes(b"b")
    (tmp_path / "a.bin").write_bytes(b"a")

    members = launcher._output_members(stdout_log, stderr_log)

    assert [name for name, _path in members] == [
        "a.bin",
        "b.bin",
        "stdout.log",
        "stderr.log",
    ]
