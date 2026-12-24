"""step5 surrogate learner_config JSON must fail closed."""

from __future__ import annotations

import pytest

from alberta_framework.steps.step5 import _require_closed_json_object

pytestmark = pytest.mark.unit


def test_rejects_surrogate_value() -> None:
    with pytest.raises(ValueError, match="strings must be valid UTF-8"):
        _require_closed_json_object("learner_config", {"id": "x\ud800"})


def test_rejects_surrogate_key() -> None:
    with pytest.raises(ValueError, match="keys must be valid UTF-8"):
        _require_closed_json_object("learner_config", {"id\udfff": 1})


def test_ordinary_json_accepted() -> None:
    payload = {"id": ["x", 1, None]}
    assert _require_closed_json_object("learner_config", payload) is payload
