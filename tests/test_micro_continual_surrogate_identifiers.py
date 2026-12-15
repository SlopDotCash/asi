"""micro_continual surrogate strings must fail closed as validation errors."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.micro_continual import _require_nonempty_string

pytestmark = pytest.mark.unit


def test_rejects_surrogate_value() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        _require_nonempty_string("arm\ud800", context="MicroArmSpec.name")


def test_rejects_surrogate_name() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        _require_nonempty_string("arm", context="MicroArmSpec.name\udfff")


def test_ordinary_string_accepted() -> None:
    assert _require_nonempty_string("arm", context="MicroArmSpec.name") == "arm"
