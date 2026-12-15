"""Surrogate identity strings must fail closed as ValueError."""

from __future__ import annotations

import pytest

from alberta_framework.utils.experiments import _require_exact_str

pytestmark = pytest.mark.unit


def test_rejects_surrogate_identity() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        _require_exact_str("config_name", "run-\ud800")


def test_ordinary_still_accepted() -> None:
    assert _require_exact_str("config_name", "run-a") == "run-a"
