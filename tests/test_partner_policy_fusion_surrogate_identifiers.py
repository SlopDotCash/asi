"""partner_policy_fusion surrogate configuration must fail closed as ValueError."""

from __future__ import annotations

import pytest

from alberta_framework.core.partner_policy_fusion import _payload_digest

pytestmark = pytest.mark.unit


def test_rejects_surrogate_string_value() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        _payload_digest({"implementation_id": "bad\ud800"})


def test_rejects_surrogate_object_key() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        _payload_digest({"bad\udfff": 1})


def test_ordinary_configuration_accepted() -> None:
    assert len(_payload_digest({"a": 1})) == 64
