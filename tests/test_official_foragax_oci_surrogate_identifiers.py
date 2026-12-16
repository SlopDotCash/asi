"""official_foragax_oci surrogate strings must fail closed as validation errors."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.official_foragax_oci import OfficialForagaxOciError, _require_exact_str

pytestmark = pytest.mark.unit


def test_rejects_surrogate_value() -> None:
    with pytest.raises(OfficialForagaxOciError, match="must be valid UTF-8"):
        _require_exact_str("field", "id\ud800")


def test_rejects_surrogate_name() -> None:
    with pytest.raises(OfficialForagaxOciError, match="must be valid UTF-8"):
        _require_exact_str("field\udfff", "id")


def test_ordinary_string_accepted() -> None:
    assert _require_exact_str("field", "id") == "id"
