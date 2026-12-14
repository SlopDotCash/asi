"""Atomic --output publication for the continual evidence CLIs."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from alberta_framework.evaluation import (
    continual_ia_cli,
    continual_multiagent_cli,
)

pytestmark = pytest.mark.unit


def _stub_ia(monkeypatch: pytest.MonkeyPatch) -> None:
    report = SimpleNamespace(
        aggregate=SimpleNamespace(seeds=(30,)),
        acceptance=SimpleNamespace(primary_passed=True),
    )
    monkeypatch.setattr(
        continual_ia_cli, "run_continual_ia_benchmark", lambda **_: report
    )
    monkeypatch.setattr(
        continual_ia_cli,
        "build_ia_consumed_seed_replay",
        lambda report: {
            "content_digest": {"sha256": "abc"},
            "schema_version": "test",
        },
    )
    monkeypatch.setattr(
        continual_ia_cli,
        "validate_ia_evidence_artifact",
        lambda artifact: SimpleNamespace(accepted=True, valid=True, errors=[]),
    )
    monkeypatch.setattr(
        continual_ia_cli, "ia_artifact_json", lambda artifact: "{}\n"
    )


def _stub_multiagent(monkeypatch: pytest.MonkeyPatch) -> None:
    report = SimpleNamespace(
        aggregate=SimpleNamespace(seeds=tuple(range(30, 60)))
    )
    monkeypatch.setattr(
        continual_multiagent_cli,
        "run_continual_multiagent_benchmark",
        lambda **_: report,
    )
    monkeypatch.setattr(
        continual_multiagent_cli,
        "build_evidence_artifact",
        lambda report: {
            "content_digest": {"sha256": "abc"},
            "schema_version": "test",
        },
    )
    monkeypatch.setattr(
        continual_multiagent_cli,
        "validate_evidence_artifact",
        lambda artifact: SimpleNamespace(accepted=True, valid=True, errors=[]),
    )
    monkeypatch.setattr(
        continual_multiagent_cli, "artifact_json", lambda artifact: "{}\n"
    )


def _fail_link(src: Any, dst: Any, **_: Any) -> None:
    raise OSError("simulated publish failure")


def test_ia_output_published_complete_without_temp_leftovers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _stub_ia(monkeypatch)
    output = tmp_path / "evidence.json"

    assert continual_ia_cli.main(["--output", str(output)]) == 0

    assert output.read_text(encoding="utf-8") == "{}\n"
    assert list(tmp_path.iterdir()) == [output]


def test_ia_failed_publish_leaves_no_partial_output_to_block_retry(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _stub_ia(monkeypatch)
    output = tmp_path / "evidence.json"

    with monkeypatch.context() as context:
        context.setattr(os, "link", _fail_link)
        assert continual_ia_cli.main(["--output", str(output)]) == 2

    assert not output.exists()
    assert list(tmp_path.iterdir()) == []
    assert continual_ia_cli.main(["--output", str(output)]) == 0
    assert output.read_text(encoding="utf-8") == "{}\n"


def test_multiagent_output_published_complete_without_temp_leftovers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _stub_multiagent(monkeypatch)
    output = tmp_path / "evidence.json"

    assert continual_multiagent_cli.main(["--output", str(output)]) == 0

    assert output.read_text(encoding="utf-8") == "{}\n"
    assert list(tmp_path.iterdir()) == [output]


def test_multiagent_failed_publish_leaves_no_partial_output_to_block_retry(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _stub_multiagent(monkeypatch)
    output = tmp_path / "evidence.json"

    with monkeypatch.context() as context:
        context.setattr(os, "link", _fail_link)
        assert continual_multiagent_cli.main(["--output", str(output)]) == 2

    assert not output.exists()
    assert list(tmp_path.iterdir()) == []
    assert continual_multiagent_cli.main(["--output", str(output)]) == 0
    assert output.read_text(encoding="utf-8") == "{}\n"
