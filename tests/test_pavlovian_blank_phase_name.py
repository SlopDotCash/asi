"""Pavlovian phase blank names."""

from __future__ import annotations

import pytest

from alberta_framework.streams.pavlovian import PavlovianPhase


def test_a_blank_phase_name_is_refused() -> None:
    for name in ("", " ", "\t"):
        with pytest.raises(ValueError, match="phase name"):
            PavlovianPhase(name=name, n_steps=1, cs_us_contingency=0.5, cs_active=(0,))
    phase = PavlovianPhase(name="acquisition", n_steps=1, cs_us_contingency=0.5, cs_active=(0,))
    assert phase.name == "acquisition"
