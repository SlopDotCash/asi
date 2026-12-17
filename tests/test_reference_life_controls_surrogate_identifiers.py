"""reference_life_controls surrogate oracle config JSON must fail closed."""

from __future__ import annotations

import pytest

from alberta_framework.reference_life_controls import _require_oracle_config_json

pytestmark = pytest.mark.unit


def test_rejects_surrogate_escape_value() -> None:
    with pytest.raises(ValueError, match="strings must be valid UTF-8"):
        _require_oracle_config_json('{"id":"\\ud800"}')


def test_rejects_surrogate_escape_key() -> None:
    with pytest.raises(ValueError, match="strings must be valid UTF-8"):
        _require_oracle_config_json('{"id\\udfff":1}')


def test_ordinary_config_accepted() -> None:
    raw = '{"id":"x"}'
    assert _require_oracle_config_json(raw) == raw
