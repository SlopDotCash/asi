"""gradual_ipmnist_nonpromoting surrogate text must fail closed as ValueError."""

from __future__ import annotations

import pytest

from alberta_framework.evaluation.gradual_ipmnist_nonpromoting import _text

pytestmark = pytest.mark.unit


def test_rejects_surrogate_text() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        _text("bad\ud800", name="platform")


def test_rejects_low_surrogate_text() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        _text("bad\udfff", name="platform")


def test_ordinary_text_accepted() -> None:
    assert _text("linux", name="platform") == "linux"
