"""Surrogate identity strings must fail closed as ValueError."""

from __future__ import annotations

import pytest

from alberta_framework.utils.metrics import compare_learners

pytestmark = pytest.mark.unit


def test_rejects_surrogate_learner_name() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        compare_learners({"a\ud800": [{"squared_error": 1.0}]})


def test_ordinary_still_accepted() -> None:
    assert compare_learners({"a": [{"squared_error": 1.0}]})["a"]["mean"] == 1.0
