"""Hostile error-identity validation for evaluation artifact results."""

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


class HostileStr(str):
    """String subclass that lies/raises when consumers compare or hash it."""

    def __eq__(self, other: object) -> bool:
        raise RuntimeError("hostile __eq__")

    def __hash__(self) -> int:
        raise RuntimeError("hostile __hash__")


class PlainStrSubclass(str):
    pass


@pytest.mark.parametrize("validation_type", VALIDATION_TYPES)
@pytest.mark.parametrize(
    "errors",
    [
        (HostileStr("boom"),),
        (PlainStrSubclass("boom"),),
        ("fine", HostileStr("boom")),
        (123,),
        (None,),
    ],
)
def test_validation_rejects_non_exact_str_errors(validation_type, errors) -> None:
    with pytest.raises(ValueError, match="errors must be a tuple of strings"):
        validation_type(valid=False, accepted=False, errors=errors)


@pytest.mark.parametrize("validation_type", VALIDATION_TYPES)
def test_validation_accepts_exact_str_errors(validation_type) -> None:
    result = validation_type(valid=False, accepted=False, errors=("boom",))
    assert result.errors == ("boom",)
    empty = validation_type(valid=True, accepted=True, errors=())
    assert empty.errors == ()
