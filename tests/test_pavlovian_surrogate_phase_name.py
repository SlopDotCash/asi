"""Surrogate phase names must fail closed as ValueError."""

from __future__ import annotations

import pytest

from alberta_framework.streams.pavlovian import PavlovianPhase

pytestmark = pytest.mark.unit


def test_rejects_surrogate_phase_name() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        PavlovianPhase(name="acq\ud800", n_steps=1, cs_us_contingency=0.5, cs_active=(0,))


def test_ordinary_phase_name_accepted() -> None:
    phase = PavlovianPhase(name="acquisition", n_steps=1, cs_us_contingency=0.5, cs_active=(0,))
    assert phase.name == "acquisition"
