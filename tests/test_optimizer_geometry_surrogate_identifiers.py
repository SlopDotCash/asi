"""optimizer_geometry surrogate runtime text must fail closed as ValueError."""

from __future__ import annotations

import pytest

from alberta_framework.evaluation.optimizer_geometry import _runtime_text

pytestmark = pytest.mark.unit


def test_rejects_surrogate_runtime_text() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        _runtime_text("platform", "bad\ud800")


def test_rejects_low_surrogate_runtime_text() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        _runtime_text("platform", "bad\udfff")


def test_ordinary_runtime_text_accepted() -> None:
    assert _runtime_text("platform", "linux") == "linux"
