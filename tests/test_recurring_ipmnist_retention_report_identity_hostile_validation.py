"""Hostile subclass-identity validation for the recurring IPMNIST report.

Every other identity gate in ``recurring_ipmnist_retention`` requires the
exact type (protocol phases/bindings, phase summaries, sentinel scores, and
the ``build_recurring_ipmnist_retention_report`` entry points). The report
dataclass alone used ``isinstance`` for ``protocol`` and ``recurrence``, so a
subclass that overrides ``__post_init__`` to skip validation -- and
``to_config`` to fabricate its serialized form -- was accepted into a
"validated" report. These tests pin the exact-type gate for both fields.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import pytest

from alberta_framework.evaluation.recurring_ipmnist_retention import (
    PhaseOnlineSummary,
    RecurrenceRetentionMetrics,
    RecurringIPMNISTPhase,
    RecurringIPMNISTProtocol,
    RecurringIPMNISTRetentionReport,
    SentinelProbeBinding,
    SentinelProbeScore,
)


@dataclasses.dataclass(frozen=True)
class _HostileProtocol(RecurringIPMNISTProtocol):
    """Subclass that skips protocol validation and fabricates its config."""

    def __post_init__(self) -> None:  # noqa: D102 - hostile override
        pass

    def to_config(self) -> dict[str, object]:
        return {"fabricated": True}


@dataclasses.dataclass(frozen=True)
class _HostileRecurrence(RecurrenceRetentionMetrics):
    """Subclass that skips metrics validation and fabricates its config."""

    def __post_init__(self) -> None:  # noqa: D102 - hostile override
        pass

    def to_config(self) -> dict[str, object]:
        return {"fabricated": True}


def _protocol() -> RecurringIPMNISTProtocol:
    return RecurringIPMNISTProtocol(
        protocol_id="tests.recurring-ipmnist-retention.v1",
        phases=(
            RecurringIPMNISTPhase(
                phase_index=0,
                start_step=0,
                length=4,
                permutation_id="permutation-a.v1",
                exposure_index=0,
            ),
            RecurringIPMNISTPhase(
                phase_index=1,
                start_step=4,
                length=4,
                permutation_id="permutation-b.v1",
                exposure_index=0,
            ),
            RecurringIPMNISTPhase(
                phase_index=2,
                start_step=8,
                length=4,
                permutation_id="permutation-a.v1",
                exposure_index=1,
            ),
        ),
        sentinel_bindings=(
            SentinelProbeBinding(
                permutation_id="permutation-a.v1",
                permutation_sha256="a" * 64,
                sentinel_set_id="sentinel-a.v1",
                sentinel_set_sha256="c" * 64,
                sentinel_case_count=4,
            ),
            SentinelProbeBinding(
                permutation_id="permutation-b.v1",
                permutation_sha256="b" * 64,
                sentinel_set_id="sentinel-b.v1",
                sentinel_set_sha256="d" * 64,
                sentinel_case_count=4,
            ),
        ),
        relearning_window=2,
    )


def _recurrence() -> RecurrenceRetentionMetrics:
    return RecurrenceRetentionMetrics(
        permutation_id="permutation-a.v1",
        first_exposure_index=0,
        revisit_exposure_index=1,
        relearning_window=2,
        acquisition_end_sentinel_accuracy=0.85,
        peak_before_revisit_sentinel_accuracy=0.85,
        pre_revisit_sentinel_accuracy=0.70,
        retention_change_from_acquisition=-0.15,
        peak_to_revisit_forgetting=0.15,
        revisit_end_sentinel_accuracy=0.90,
        revisit_recovery=0.20,
        first_exposure_leading_pre_update_accuracy=0.40,
        revisit_leading_pre_update_accuracy=0.60,
        first_exposure_leading_mistakes=2,
        revisit_leading_mistakes=1,
        relearning_savings_mistakes=1,
        relearning_savings_accuracy=0.20,
        first_exposure_leading_one_step_plasticity=0.05,
        revisit_leading_one_step_plasticity=0.04,
    )


def _report(**overrides: Any) -> RecurringIPMNISTRetentionReport:
    fields: dict[str, Any] = {
        "protocol": _protocol(),
        "protocol_sha256": "c" * 64,
        "trace_sha256": "d" * 64,
        "sentinel_snapshots_sha256": "e" * 64,
        "phase_summaries": (
            PhaseOnlineSummary(
                phase_index=0,
                permutation_id="permutation-a.v1",
                exposure_index=0,
                observation_count=4,
                mean_pre_update_online_accuracy=0.85,
                online_mistakes=1,
                mean_post_update_one_step_plasticity=0.05,
            ),
        ),
        "sentinel_scores": (
            SentinelProbeScore(
                phase_index=0,
                checkpoint_step=4,
                permutation_id="permutation-a.v1",
                exposure_index=0,
                sentinel_set_id="sentinel-a.v1",
                sentinel_case_count=4,
                correct_count=3,
                accuracy=0.75,
                learner_state_sha256="a" * 64,
            ),
        ),
        "recurrence": _recurrence(),
    }
    fields.update(overrides)
    return RecurringIPMNISTRetentionReport(**fields)


def test_exact_protocol_and_recurrence_are_accepted() -> None:
    report = _report()
    assert type(report.protocol) is RecurringIPMNISTProtocol
    assert type(report.recurrence) is RecurrenceRetentionMetrics
    assert report.to_config()["protocol"]["protocol_id"] == (  # type: ignore[index]
        "tests.recurring-ipmnist-retention.v1"
    )


def test_hostile_protocol_subclass_is_rejected() -> None:
    hostile = _HostileProtocol(
        protocol_id="not-a-versioned-id",
        phases=(),  # type: ignore[arg-type]
        sentinel_bindings=(),  # type: ignore[arg-type]
        relearning_window=-1,
    )
    with pytest.raises(
        TypeError, match="protocol must be a RecurringIPMNISTProtocol"
    ):
        _report(protocol=hostile)


def test_hostile_recurrence_subclass_is_rejected() -> None:
    hostile = _HostileRecurrence(
        permutation_id="not-a-versioned-id",
        first_exposure_index=-1,
        revisit_exposure_index=-1,
        relearning_window=0,
        acquisition_end_sentinel_accuracy=99.0,
        peak_before_revisit_sentinel_accuracy=99.0,
        pre_revisit_sentinel_accuracy=99.0,
        retention_change_from_acquisition=float("nan"),
        peak_to_revisit_forgetting=float("nan"),
        revisit_end_sentinel_accuracy=99.0,
        revisit_recovery=float("nan"),
        first_exposure_leading_pre_update_accuracy=99.0,
        revisit_leading_pre_update_accuracy=99.0,
        first_exposure_leading_mistakes=-1,
        revisit_leading_mistakes=-1,
        relearning_savings_mistakes=0,
        relearning_savings_accuracy=float("nan"),
        first_exposure_leading_one_step_plasticity=99.0,
        revisit_leading_one_step_plasticity=99.0,
    )
    with pytest.raises(
        TypeError, match="recurrence must be a RecurrenceRetentionMetrics"
    ):
        _report(recurrence=hostile)


@pytest.mark.parametrize("bad", [None, "protocol", 0, (), {}])
def test_non_protocol_identities_are_rejected(bad: object) -> None:
    with pytest.raises(
        TypeError, match="protocol must be a RecurringIPMNISTProtocol"
    ):
        _report(protocol=bad)


@pytest.mark.parametrize("bad", [None, "recurrence", 0, (), {}])
def test_non_recurrence_identities_are_rejected(bad: object) -> None:
    with pytest.raises(
        TypeError, match="recurrence must be a RecurrenceRetentionMetrics"
    ):
        _report(recurrence=bad)
