"""bounded-elastic surrogate strings must fail closed as validation errors."""

from __future__ import annotations

import pytest

from alberta_framework.evaluation.bounded_elastic_ipmnist_nonpromoting import _strings

pytestmark = pytest.mark.unit


def test_rejects_surrogate_item() -> None:
    with pytest.raises(ValueError, match="valid UTF-8"):
        _strings(["known\ud800"], context="allowed_boundary_information")


def test_rejects_surrogate_context() -> None:
    with pytest.raises(ValueError, match="valid UTF-8"):
        _strings(["known"], context="field\udfff")


def test_ordinary_strings_accepted() -> None:
    assert _strings(["known"], context="field") == ("known",)
