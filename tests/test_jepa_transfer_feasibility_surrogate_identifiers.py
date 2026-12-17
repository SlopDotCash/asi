"""jepa_transfer_feasibility surrogate research pins must fail closed."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.jepa_transfer_feasibility import (
    _research_pins_from_payload,
)

pytestmark = pytest.mark.unit


def test_rejects_surrogate_value() -> None:
    with pytest.raises(ValueError, match="research pins must be valid UTF-8"):
        _research_pins_from_payload({"commit": "abc\ud800"})


def test_rejects_surrogate_key() -> None:
    with pytest.raises(ValueError, match="research pins must be valid UTF-8"):
        _research_pins_from_payload({"commit\udfff": "abc"})


def test_ordinary_pins_accepted() -> None:
    assert _research_pins_from_payload({"commit": "abc"}) == (("commit", "abc"),)
