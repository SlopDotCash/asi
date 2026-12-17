"""recurring_feature_artifact surrogate JSON strings must fail closed."""

from __future__ import annotations

from pathlib import Path

import pytest

from alberta_framework.evaluation.recurring_feature_artifact import (
    load_recurring_feature_artifact,
)

pytestmark = pytest.mark.unit


def test_rejects_surrogate_value(tmp_path: Path) -> None:
    path = tmp_path / "artifact.json"
    path.write_text('{"detail": "bad\\ud800"}', encoding="utf-8")
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        load_recurring_feature_artifact(path)


def test_rejects_surrogate_key(tmp_path: Path) -> None:
    path = tmp_path / "artifact.json"
    path.write_text('{"bad\\udfff": 1}', encoding="utf-8")
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        load_recurring_feature_artifact(path)


def test_ordinary_artifact_accepted(tmp_path: Path) -> None:
    path = tmp_path / "artifact.json"
    path.write_text('{"detail": "ok"}', encoding="utf-8")
    assert load_recurring_feature_artifact(path) == {"detail": "ok"}
