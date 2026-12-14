"""dependency_versions must bind named distributions, not characters."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.ipmnist_provenance import dependency_versions

pytestmark = pytest.mark.unit


def test_bare_dependency_name_is_refused() -> None:
    with pytest.raises(ValueError, match="sequence of names"):
        dependency_versions("numpy")  # type: ignore[arg-type]


def test_non_string_distribution_name_is_refused() -> None:
    with pytest.raises(ValueError, match="nonempty strings"):
        dependency_versions(["numpy", ""])  # type: ignore[list-item]
