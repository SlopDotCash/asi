"""Deeply nested IA artifacts must fail closed, not crash the verifier.

``load_ia_evidence_artifact`` fed the file straight to ``json.loads``, so a
hostile artifact nested past the parser recursion limit raised
``RecursionError``. The CLI ``--verify`` path only converts ``OSError`` /
``ValueError`` into its JSON error payload with exit status 2, so the
recursion crash escaped as a traceback instead.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from alberta_framework.evaluation import continual_ia_cli
from alberta_framework.evaluation.continual_ia_artifact import (
    load_ia_evidence_artifact,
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
        load_ia_evidence_artifact(_deeply_nested(tmp_path / "deep.json"))


def test_verify_cli_reports_deeply_nested_artifact_as_invalid(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    status = continual_ia_cli.main(
        ["--verify", str(_deeply_nested(tmp_path / "deep.json"))]
    )
    emitted = json.loads(capsys.readouterr().out)
    assert status == 2
    assert emitted["valid"] is False
    assert emitted["accepted"] is False
