"""ipmnist_screening surrogate strings must fail closed as validation errors."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.ipmnist_screening import _required_nonempty_string

pytestmark = pytest.mark.unit


def test_rejects_surrogate_value() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        _required_nonempty_string("id\ud800", context="config_name")


def test_rejects_surrogate_context() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        _required_nonempty_string("id", context="config\udfff")


def test_ordinary_string_accepted() -> None:
    assert _required_nonempty_string("id", context="config_name") == "id"
