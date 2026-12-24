"""activation_feature_campaign surrogate JSON keys must fail closed."""

from __future__ import annotations

from pathlib import Path

import pytest

from alberta_framework.evaluation.activation_feature_campaign import load_json_strict

pytestmark = pytest.mark.unit


def test_rejects_surrogate_key(tmp_path: Path) -> None:
    path = tmp_path / "plan.json"
    path.write_text('{"bad\\udfff": 1}', encoding="utf-8")
    with pytest.raises(ValueError, match="invalid UTF-8"):
        load_json_strict(path, max_bytes=1024)


def test_rejects_nested_surrogate_key(tmp_path: Path) -> None:
    path = tmp_path / "plan.json"
    path.write_text('{"outer": {"bad\\ud800": 1}}', encoding="utf-8")
    with pytest.raises(ValueError, match="invalid UTF-8"):
        load_json_strict(path, max_bytes=1024)


def test_ordinary_accepted(tmp_path: Path) -> None:
    path = tmp_path / "plan.json"
    path.write_text('{"detail": "ok"}', encoding="utf-8")
    assert load_json_strict(path, max_bytes=1024) == {"detail": "ok"}
