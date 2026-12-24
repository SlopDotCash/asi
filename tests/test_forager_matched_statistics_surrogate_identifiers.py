"""forager_matched_statistics surrogate JSON strings must fail closed."""

from __future__ import annotations

from typing import cast

import pytest

from alberta_framework.benchmarks.forager_matched_statistics import (
    MatchedComparisonContract,
    MatchedStatisticsError,
    load_canonical_result,
)

pytestmark = pytest.mark.unit

_CONTRACT = cast(MatchedComparisonContract, object())


def test_rejects_surrogate_value() -> None:
    with pytest.raises(MatchedStatisticsError, match="must be valid UTF-8"):
        load_canonical_result(b'{"detail":"bad\\ud800"}', _CONTRACT)


def test_rejects_surrogate_key() -> None:
    with pytest.raises(MatchedStatisticsError, match="must be valid UTF-8"):
        load_canonical_result(b'{"bad\\udfff":1}', _CONTRACT)


def test_ordinary_reaches_contract_validation() -> None:
    # Ordinary text passes the Unicode gate and fails later contract replay,
    # never with the valid-UTF-8 error.
    with pytest.raises(Exception) as excinfo:
        load_canonical_result(b'{"detail":"ok"}', _CONTRACT)
    assert "must be valid UTF-8" not in str(excinfo.value)
