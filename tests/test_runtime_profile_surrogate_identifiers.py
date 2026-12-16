"""runtime_profile surrogate strings must fail closed as validation errors."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.runtime_profile import _string

pytestmark = pytest.mark.unit


def test_rejects_surrogate_value() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        _string("id\ud800", label="field")


def test_rejects_surrogate_label() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        _string("id", label="field\udfff")


def test_ordinary_string_accepted() -> None:
    assert _string("id", label="field") == "id"
