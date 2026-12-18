"""rule_discovery surrogate task names must fail closed as ValueError."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.rule_discovery import _require_unique_task_names

pytestmark = pytest.mark.unit


def test_rejects_surrogate_task_name() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        _require_unique_task_names(("M1", "bad\ud800"), name="task_names")


def test_rejects_non_string_task_name() -> None:
    with pytest.raises(ValueError, match="must contain exact strings"):
        _require_unique_task_names(("M1", 1), name="task_names")  # type: ignore[arg-type]


def test_ordinary_task_names_accepted() -> None:
    assert _require_unique_task_names(("M1", "M2"), name="task_names") == ("M1", "M2")
