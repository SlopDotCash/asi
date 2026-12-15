"""UPGD IPMNIST nonpromoting surrogate strings must fail closed as validation errors."""

from __future__ import annotations

import pytest

from alberta_framework.evaluation.upgd_ipmnist_nonpromoting import _require_exact_str

pytestmark = pytest.mark.unit


def test_rejects_surrogate_value() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        _require_exact_str("agent", "agent\ud800")


def test_rejects_surrogate_name() -> None:
    with pytest.raises(ValueError, match="name must be valid UTF-8"):
        _require_exact_str("agent\udfff", "agent")


def test_ordinary_string_accepted() -> None:
    assert _require_exact_str("agent", "agent") == "agent"
