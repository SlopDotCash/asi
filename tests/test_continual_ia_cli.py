"""Overwrite-refusal contract of the continual-IA evidence CLI.

The pinned canonical artifact ``outputs/continual_ia/evidence.json`` is
immutable.  Generation must refuse the pinned path and any already-existing
file BEFORE the frozen 30-seed benchmark runs.  Happy-path generation and
verification are covered in ``test_continual_ia_evidence.py``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from alberta_framework.evaluation import continual_ia_cli
from alberta_framework.evaluation.continual_ia import ContinualIAReport

pytestmark = pytest.mark.unit

_REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def _forbidden_run(**_: object) -> ContinualIAReport:
    raise AssertionError("the frozen benchmark must not run when output is refused")


def test_bare_invocation_requires_explicit_output_before_benchmark(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(_REPOSITORY_ROOT)
    pinned = continual_ia_cli.DEFAULT_OUTPUT.resolve()
    assert pinned.is_file()
    original = pinned.read_bytes()
    monkeypatch.setattr(
        continual_ia_cli,
        "run_continual_ia_benchmark",
        _forbidden_run,
    )

    status = continual_ia_cli.main([])
    emitted = json.loads(capsys.readouterr().out)

    assert status == 2
    assert emitted["valid"] is False
    assert emitted["accepted"] is False
    assert "generation requires --output with a new path" in emitted["errors"][0]
    assert "pass --output with a new path" in emitted["errors"][0]
    assert pinned.read_bytes() == original


def test_reserved_canonical_path_is_refused_even_when_missing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    reserved = tmp_path / "reserved" / "evidence.json"
    assert not reserved.exists()
    monkeypatch.setattr(continual_ia_cli, "DEFAULT_OUTPUT", reserved)
    monkeypatch.setattr(
        continual_ia_cli,
        "run_continual_ia_benchmark",
        _forbidden_run,
    )

    status = continual_ia_cli.main(["--output", str(reserved)])
    emitted = json.loads(capsys.readouterr().out)

    assert status == 2
    assert emitted["valid"] is False
    assert "pinned canonical artifact path" in emitted["errors"][0]
    assert not reserved.exists()


def test_existing_output_path_is_refused_before_benchmark(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = tmp_path / "existing.json"
    sentinel = b"existing artifact must survive"
    path.write_bytes(sentinel)
    monkeypatch.setattr(
        continual_ia_cli,
        "run_continual_ia_benchmark",
        _forbidden_run,
    )

    status = continual_ia_cli.main(["--output", str(path)])
    emitted = json.loads(capsys.readouterr().out)

    assert status == 2
    assert emitted["valid"] is False
    assert "existing output path" in emitted["errors"][0]
    assert path.read_bytes() == sentinel


def test_verify_reports_missing_artifact_with_status_one(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    missing = tmp_path / "missing.json"

    status = continual_ia_cli.main(["--verify", str(missing)])
    emitted = json.loads(capsys.readouterr().out)

    assert status == 1
    assert emitted["valid"] is False
    assert emitted["accepted"] is False
    assert "No such file or directory" in emitted["errors"][0]


def test_verify_treats_missing_validator_dependency_as_invalid(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    artifact_path = tmp_path / "artifact.json"
    monkeypatch.setattr(
        continual_ia_cli,
        "load_ia_evidence_artifact",
        lambda path: {"loaded_from": str(path)},
    )

    def missing_dependency(artifact: object) -> object:
        del artifact
        raise FileNotFoundError("registered source dependency is missing")

    monkeypatch.setattr(
        continual_ia_cli,
        "validate_ia_evidence_artifact",
        missing_dependency,
    )

    status = continual_ia_cli.main(["--verify", str(artifact_path)])
    emitted = json.loads(capsys.readouterr().out)

    assert status == 2
    assert emitted["valid"] is False
    assert emitted["accepted"] is False
    assert emitted["errors"] == ["registered source dependency is missing"]

def test_output_under_existing_file_is_refused_before_benchmark(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    blocker = tmp_path / "blocker"
    sentinel = b"regular file, not a directory"
    blocker.write_bytes(sentinel)
    monkeypatch.setattr(
        continual_ia_cli,
        "run_continual_ia_benchmark",
        _forbidden_run,
    )

    status = continual_ia_cli.main(
        ["--output", str(blocker / "nested" / "evidence.json")]
    )
    emitted = json.loads(capsys.readouterr().out)

    assert status == 2
    assert emitted["valid"] is False
    assert emitted["accepted"] is False
    assert "non-directory ancestor" in emitted["errors"][0]
    assert blocker.read_bytes() == sentinel


def test_output_under_missing_directories_is_still_accepted(
    tmp_path: Path,
) -> None:
    output = tmp_path / "new" / "nested" / "evidence.json"

    assert continual_ia_cli._resolved_new_output(output) == output.resolve()
