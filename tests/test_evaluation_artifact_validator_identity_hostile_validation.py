"""Hostile artifact identities must fail closed in the evidence validators.

The five strict evidence validators consumed ``artifact.get(...)`` /
``set(artifact)`` without an identity gate, so ``None``/``str``/``list``
leaked a bare ``AttributeError``/``TypeError`` and a ``dict`` subclass
(or any other mapping) could fabricate the values validation reads
while storing something else. Valid callers pass exact dicts from the
builders/loaders, so requiring the exact type is fail-closed without
changing valid behaviour; non-exact identities return an invalid,
unaccepted validation instead of raising.
"""

from __future__ import annotations

from collections import OrderedDict
from types import MappingProxyType
from typing import Any

import pytest

from alberta_framework.evaluation.continual_ia_artifact import (
    validate_ia_evidence_artifact,
)
from alberta_framework.evaluation.continual_multiagent_artifact import (
    validate_evidence_artifact as validate_multiagent_evidence_artifact,
)
from alberta_framework.evaluation.ftl_decision_artifact import (
    validate_ftl_decision_artifact,
)
from alberta_framework.evaluation.recurring_feature_artifact import (
    validate_recurring_feature_artifact,
)
from alberta_framework.evaluation.scale_robust_feature_artifact import (
    validate_evidence_artifact as validate_scale_robust_evidence_artifact,
)

pytestmark = pytest.mark.unit

_VALIDATORS = (
    validate_ia_evidence_artifact,
    validate_multiagent_evidence_artifact,
    validate_ftl_decision_artifact,
    validate_recurring_feature_artifact,
    validate_scale_robust_evidence_artifact,
)
_VALIDATOR_IDS = ("continual_ia", "multiagent", "ftl", "recurring_feature", "scale_robust")


class _HostileDict(dict):  # type: ignore[type-arg]
    def get(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("hostile get must not run")

    def __iter__(self) -> Any:
        raise AssertionError("hostile iteration must not run")

    def keys(self) -> Any:  # type: ignore[override]
        raise AssertionError("hostile keys must not run")


@pytest.mark.parametrize("validator", _VALIDATORS, ids=_VALIDATOR_IDS)
@pytest.mark.parametrize(
    "hostile",
    [
        _HostileDict(),
        OrderedDict(),
        MappingProxyType({}),
        None,
        "artifact",
        1,
        [],
        (),
    ],
)
def test_validator_rejects_hostile_artifact_identity(validator: Any, hostile: Any) -> None:
    validation = validator(hostile)
    assert validation.valid is False
    assert validation.accepted is False
    assert validation.errors == ("artifact must be an exact dictionary",)


@pytest.mark.parametrize("validator", _VALIDATORS, ids=_VALIDATOR_IDS)
def test_validator_exact_dict_still_runs_normal_validation(validator: Any) -> None:
    validation = validator({})
    assert validation.valid is False
    assert validation.accepted is False
    assert "artifact must be an exact dictionary" not in validation.errors
    assert validation.errors
