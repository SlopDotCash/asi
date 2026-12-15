"""Surrogate reason strings must fail closed as ValueError."""

from __future__ import annotations

import pytest

from alberta_framework.reference_agent import ReferenceAgentUpdate

pytestmark = pytest.mark.unit


def _rejected(reason: str) -> ReferenceAgentUpdate:
    return ReferenceAgentUpdate(
        state=None, next_decision=None, accepted=False,
        parameters_changed=False, rejection_reason=reason,
    )


def test_rejects_surrogate_rejection_reason() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        _rejected("no\ud800")


def test_ordinary_still_accepted() -> None:
    assert _rejected("no").rejection_reason == "no"
