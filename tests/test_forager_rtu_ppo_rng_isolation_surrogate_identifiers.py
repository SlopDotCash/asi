"""forager_rtu_ppo_rng_isolation surrogate strings must fail closed as validation errors."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager_rtu_ppo_rng_isolation import RTUPPORngIsolationError, _require_exact_str

pytestmark = pytest.mark.unit


def test_rejects_surrogate_value() -> None:
    with pytest.raises(RTUPPORngIsolationError, match="must be valid UTF-8"):
        _require_exact_str("field", "id\ud800")


def test_rejects_surrogate_name() -> None:
    with pytest.raises(RTUPPORngIsolationError, match="must be valid UTF-8"):
        _require_exact_str("field\udfff", "id")


def test_ordinary_string_accepted() -> None:
    assert _require_exact_str("field", "id") == "id"
