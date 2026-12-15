"""forager_rng_parity surrogate strings must fail closed as validation errors."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager_rng_parity import ForagerRngParityError, _require_string

pytestmark = pytest.mark.unit


def test_rejects_surrogate_value() -> None:
    with pytest.raises(ForagerRngParityError, match="must be valid UTF-8"):
        _require_string("id\ud800", "field")


def test_rejects_surrogate_path() -> None:
    with pytest.raises(ForagerRngParityError, match="must be valid UTF-8"):
        _require_string("id", "field\udfff")


def test_ordinary_string_accepted() -> None:
    assert _require_string("id", "field") == "id"
