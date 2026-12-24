"""Consistency contract for evaluation artifact validation results.

Every artifact validator computes ``valid = not errors`` and
``accepted = valid and <acceptance>``.  The result records must refuse
field combinations no validator can produce, so a forged result cannot
claim acceptance for an invalid artifact.
"""

import pytest

from alberta_framework.evaluation.continual_ia_artifact import IAArtifactValidation
from alberta_framework.evaluation.continual_multiagent_artifact import (
    ArtifactValidation as MultiagentArtifactValidation,
)
from alberta_framework.evaluation.ftl_decision_artifact import (
    ArtifactValidation as FtlArtifactValidation,
)
from alberta_framework.evaluation.recurring_feature_artifact import (
    ArtifactValidation as RecurringArtifactValidation,
)
from alberta_framework.evaluation.scale_robust_feature_artifact import (
    ArtifactValidation as ScaleRobustArtifactValidation,
)

VALIDATION_TYPES = (
    IAArtifactValidation,
    MultiagentArtifactValidation,
    FtlArtifactValidation,
    RecurringArtifactValidation,
    ScaleRobustArtifactValidation,
)


@pytest.mark.parametrize("validation_type", VALIDATION_TYPES)
@pytest.mark.parametrize(
    ("valid", "accepted", "errors"),
    [
        (True, True, ()),
        (True, False, ()),
        (False, False, ("digest mismatch",)),
    ],
)
def test_validation_accepts_producer_consistent_records(
    validation_type, valid, accepted, errors
):
    result = validation_type(valid=valid, accepted=accepted, errors=errors)
    assert result.valid is valid
    assert result.accepted is accepted
    assert result.errors == errors


@pytest.mark.parametrize("validation_type", VALIDATION_TYPES)
@pytest.mark.parametrize(
    ("valid", "accepted", "errors", "message"),
    [
        (False, True, ("digest mismatch",), "accepted requires a valid artifact"),
        (True, False, ("digest mismatch",), "valid must match whether errors is empty"),
        (True, True, ("digest mismatch",), "valid must match whether errors is empty"),
        (False, False, (), "valid must match whether errors is empty"),
    ],
)
def test_validation_refuses_contradictory_records(
    validation_type, valid, accepted, errors, message
):
    with pytest.raises(ValueError, match=message):
        validation_type(valid=valid, accepted=accepted, errors=errors)
