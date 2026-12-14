"""Duplicate scalar options must fail closed instead of last-wins."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks import forager_scientific_rerun_preflight as preflight

pytestmark = pytest.mark.unit


def test_duplicate_scalar_option_is_rejected() -> None:
    with pytest.raises(SystemExit) as excinfo:
        preflight._cli(["--runtime", "docker", "--runtime", "podman"])
    assert excinfo.value.code == 2
