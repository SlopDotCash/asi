"""ScanBudget axis bounds stay inside the signed-int32 JAX shape domain."""

from __future__ import annotations

import pytest

from alberta_framework._scan_resources import ScanBudget, require_scan_steps

_INT32_MAX = 2**31 - 1


def test_scan_budget_axes_are_capped_at_signed_int32_max() -> None:
    budget = ScanBudget("test", maximum_steps=_INT32_MAX, maximum_parallel=_INT32_MAX)
    assert require_scan_steps("steps", _INT32_MAX, budget) == _INT32_MAX
    with pytest.raises(ValueError, match="maximum_steps"):
        ScanBudget("test", maximum_steps=_INT32_MAX + 1)
    with pytest.raises(ValueError, match="maximum_parallel"):
        ScanBudget("test", maximum_steps=4, maximum_parallel=_INT32_MAX + 1)
