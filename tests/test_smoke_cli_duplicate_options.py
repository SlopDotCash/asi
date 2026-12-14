"""Duplicate scalar options must fail closed instead of last-wins."""

from __future__ import annotations

import pytest

from alberta_framework import cli

pytestmark = pytest.mark.unit


def test_duplicate_step1_scalar_option_is_rejected() -> None:
    with pytest.raises(SystemExit) as excinfo:
        cli.step1_smoke_main(["--seed", "1", "--seed", "2"])
    assert excinfo.value.code == 2


def test_duplicate_step2_scalar_option_is_rejected() -> None:
    with pytest.raises(SystemExit) as excinfo:
        cli.step2_smoke_main(["--steps", "8", "--steps", "16"])
    assert excinfo.value.code == 2
