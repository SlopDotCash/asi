"""Bounded-elastic receipt bounds shared with the sibling nonpromoting validators.

The L2-ER, C-CHAIN, noise-curvature, and replay-frozen receipts all cap
``timing_seconds`` at seven days, L2-ER requires exact-string object keys, and
the L2-ER/C-CHAIN validators reject derived resource accounting outside
signed int32.  The bounded-elastic validator accepted timing values up to
1e308, str-subclass schema values and object keys, and its resource
expectations helper returned byte counts far beyond the int32 domain every
receipt field is bounded to.
"""

from __future__ import annotations

from copy import deepcopy

import pytest

from alberta_framework.evaluation.bounded_elastic_ipmnist_nonpromoting import (
    COMPARISON_ID,
    PAPER_REVISION,
    PAPER_SOURCE_SHA256,
    RESULT_SCHEMA,
    bounded_elastic_resource_expectations,
    registered_bounded_elastic_hyperparameters,
    validate_bounded_elastic_development_result,
)


class _StrSubclass(str):
    pass


def _payload() -> dict[str, object]:
    resources = bounded_elastic_resource_expectations(
        arm="bounded_elastic", n_tasks=1, input_dim=2, hidden1=3, hidden2=2, n_classes=2
    )
    return {
        "schema": RESULT_SCHEMA,
        "comparison_id": COMPARISON_ID,
        "paper_revision": PAPER_REVISION,
        "paper_source_sha256": PAPER_SOURCE_SHA256,
        "arm": "bounded_elastic",
        "seed": 17,
        "n_tasks": 1,
        "task_length": 5000,
        "input_dim": 2,
        "hidden1": 3,
        "hidden2": 2,
        "n_classes": 2,
        "observations": 5000,
        "updates": 5000,
        "allowed_boundary_information": ["known_fixed_length_task_boundary"],
        "allowed_task_information": ["current_example_label"],
        "hyperparameters": registered_bounded_elastic_hyperparameters("bounded_elastic"),
        "metrics": {
            "mean_online_accuracy": 0.5,
            "mean_loss": 1.0,
            "mean_plasticity": 0.5,
        },
        "resources": {
            **resources,
            "environment_steps": 0,
            "data_steps": 5000,
            "model_queries": 10000,
            "timing_seconds": 1.0,
            "timing_is_telemetry_only": True,
        },
        "outcome": "rejected",
        "outcome_retained": True,
        "development_only": True,
        "scientific_promotion_allowed": False,
    }


def test_valid_receipt_still_validates() -> None:
    assert validate_bounded_elastic_development_result(_payload())["arm"] == "bounded_elastic"


@pytest.mark.parametrize("timing", [604_801.0, 1e308])
def test_timing_seconds_is_bounded_to_seven_days(timing: float) -> None:
    payload = _payload()
    resources = payload["resources"]
    assert isinstance(resources, dict)
    resources["timing_seconds"] = timing
    with pytest.raises(ValueError, match="seven-day"):
        validate_bounded_elastic_development_result(payload)


def test_timing_seconds_at_bound_validates() -> None:
    payload = _payload()
    resources = payload["resources"]
    assert isinstance(resources, dict)
    resources["timing_seconds"] = 604_800.0
    validate_bounded_elastic_development_result(payload)


@pytest.mark.parametrize(
    "key", ["schema", "comparison_id", "paper_revision", "paper_source_sha256"]
)
def test_registered_strings_reject_str_subclasses(key: str) -> None:
    payload = _payload()
    payload[key] = _StrSubclass(str(payload[key]))
    with pytest.raises(ValueError, match="registered protocol"):
        validate_bounded_elastic_development_result(payload)


def test_object_keys_reject_str_subclasses() -> None:
    payload = _payload()
    payload[_StrSubclass("seed")] = payload.pop("seed")
    with pytest.raises(ValueError, match="result keys"):
        validate_bounded_elastic_development_result(payload)

    nested = _payload()
    metrics = nested["metrics"]
    assert isinstance(metrics, dict)
    metrics[_StrSubclass("mean_loss")] = metrics.pop("mean_loss")
    with pytest.raises(ValueError, match="metrics keys"):
        validate_bounded_elastic_development_result(nested)


def test_resource_expectations_reject_derived_int32_overflow() -> None:
    with pytest.raises(ValueError, match="exceeds signed int32"):
        bounded_elastic_resource_expectations(
            arm="bounded_elastic",
            n_tasks=2**31 - 1,
            input_dim=2**31 - 1,
            hidden1=2**31 - 1,
            hidden2=2**31 - 1,
            n_classes=2**31 - 1,
        )


def test_receipt_with_huge_dimensions_rejected() -> None:
    payload = deepcopy(_payload())
    payload["hidden1"] = 2**31 - 1
    with pytest.raises(ValueError, match="exceeds signed int32"):
        validate_bounded_elastic_development_result(payload)
