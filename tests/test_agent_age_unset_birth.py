"""Regression tests for agent_age_s with an unset birth timestamp."""

from __future__ import annotations

import time
from types import SimpleNamespace

from alberta_framework.core.types import agent_age_s


def test_unset_birth_timestamp_reports_zero_age() -> None:
    assert agent_age_s(SimpleNamespace(birth_timestamp=0.0)) == 0.0
    assert agent_age_s(SimpleNamespace()) == 0.0


def test_future_birth_timestamp_reports_zero_age() -> None:
    assert agent_age_s(SimpleNamespace(birth_timestamp=time.time() + 3600.0)) == 0.0


def test_stamped_birth_timestamp_reports_elapsed_age() -> None:
    age = agent_age_s(SimpleNamespace(birth_timestamp=time.time() - 10.0))
    assert 10.0 <= age < 60.0
