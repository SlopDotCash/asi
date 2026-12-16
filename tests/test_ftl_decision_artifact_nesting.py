"""Deeply nested FTL artifacts must fail closed, not crash the verifier.

``load_ftl_decision_artifact`` fed the file straight to ``json.loads``, so a
hostile artifact nested past the parser recursion limit leaked a raw
``RecursionError`` instead of the strict-JSON ``ValueError`` rejection the
loader produces for every other malformed artifact.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from alberta_framework.evaluation import ftl_decision_cli
from alberta_framework.evaluation.ftl_decision_artifact import (
    load_ftl_decision_artifact,
)

pytestmark = pytest.mark.unit


def _deeply_nested(path: Path) -> Path:
    depth = 10_000
    path.write_text(
        '{"x":' + "[" * depth + "]" * depth + "}", encoding="utf-8"
    )
    return path


def test_load_rejects_deeply_nested_artifact(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="nesting limit"):
        load_ftl_decision_artifact(_deeply_nested(tmp_path / "deep.json"))


def test_verify_cli_reports_deeply_nested_artifact_as_invalid(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    status = ftl_decision_cli.main(
        ["--verify", str(_deeply_nested(tmp_path / "deep.json"))]
    )
    emitted = json.loads(capsys.readouterr().out)
    assert status == 2
    assert emitted["valid"] is False
    assert emitted["accepted"] is False
