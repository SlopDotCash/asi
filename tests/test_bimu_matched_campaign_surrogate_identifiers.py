"""bimu_matched_campaign surrogate JSON strings must fail closed as ValueError."""

from __future__ import annotations

from pathlib import Path

import pytest

from alberta_framework.evaluation.bimu_matched_campaign import load_json_strict

pytestmark = pytest.mark.unit


def test_rejects_surrogate_value(tmp_path: Path) -> None:
    path = tmp_path / "plan.json"
    path.write_text('{"detail": "bad\\ud800"}', encoding="utf-8")
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        load_json_strict(path, byte_ceiling=1024)


def test_rejects_surrogate_key(tmp_path: Path) -> None:
    path = tmp_path / "plan.json"
    path.write_text('{"bad\\udfff": 1}', encoding="utf-8")
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        load_json_strict(path, byte_ceiling=1024)


def test_ordinary_accepted(tmp_path: Path) -> None:
    path = tmp_path / "plan.json"
    path.write_text('{"detail": "ok"}', encoding="utf-8")
    assert load_json_strict(path, byte_ceiling=1024) == {"detail": "ok"}
