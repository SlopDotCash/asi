"""Duplicate options must fail closed instead of last-wins."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.rule_discovery_summary import main

pytestmark = pytest.mark.unit


def test_duplicate_option_is_rejected() -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["--screen-dir", "a", "--screen-dir", "b", "--confirm-dir", "c"])
    assert excinfo.value.code == 2
