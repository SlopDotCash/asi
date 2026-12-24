"""Surrogate identity strings must fail closed as ValueError."""

from __future__ import annotations

import pytest

from alberta_framework._scan_resources import ScanBudget, require_scan_steps

pytestmark = pytest.mark.unit


def test_rejects_surrogate_label() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        ScanBudget("budget\ud800", 10)


def test_rejects_surrogate_step_name() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        require_scan_steps("steps\ud800", 1, ScanBudget("budget", 10))


def test_ordinary_still_accepted() -> None:
    assert require_scan_steps("steps", 1, ScanBudget("budget", 10)) == 1
