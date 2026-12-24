"""The checkpoint-loader copies of _exact_json_equal must not alias -0.0 to 0.0."""

import json

import pytest

from alberta_framework.core.interaction_features import (
    _exact_json_equal as interaction_exact_json_equal,
)
from alberta_framework.core.partner_policy_fusion import (
    _exact_json_equal as fusion_exact_json_equal,
)
from alberta_framework.core.world_model_ensemble import (
    _exact_json_equal as ensemble_exact_json_equal,
)

HELPERS = [
    ensemble_exact_json_equal,
    fusion_exact_json_equal,
    interaction_exact_json_equal,
]


@pytest.mark.parametrize("exact_json_equal", HELPERS)
def test_negative_zero_is_not_exact_equal_to_zero(exact_json_equal):
    negative = json.loads('{"budget": {"used": -0.0}, "steps": [1, -0.0]}')
    positive = json.loads('{"budget": {"used": 0.0}, "steps": [1, 0.0]}')
    assert exact_json_equal(negative, positive) is False
    assert exact_json_equal(-0.0, 0.0) is False


@pytest.mark.parametrize("exact_json_equal", HELPERS)
def test_genuine_trees_still_compare_equal(exact_json_equal):
    tree = json.loads('{"budget": {"used": -0.0}, "steps": [1, 1.5], "ok": true}')
    assert exact_json_equal(tree, json.loads(json.dumps(tree))) is True
    assert exact_json_equal(-0.0, -0.0) is True
    assert exact_json_equal(0.0, 0.0) is True


@pytest.mark.parametrize("exact_json_equal", HELPERS)
def test_other_aliases_stay_refused(exact_json_equal):
    assert exact_json_equal({"a": True}, {"a": 1}) is False
    assert exact_json_equal({"a": 1}, {"a": 1.0}) is False
    assert exact_json_equal({"a": float("nan")}, {"a": float("nan")}) is False
