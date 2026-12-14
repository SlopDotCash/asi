"""Canonical-zero storage for recurring IPMNIST retention records.

``-0.0`` passes the unit/binary float gates numerically, but the canonical
JSON digests binding traces, summaries, and scores serialize it as ``-0.0``,
so two records of identical evidence bound different ``trace_sha256`` /
``sentinel_snapshots_sha256`` digests.  Floats are now stored in the same
canonical form as every other scalar in the module.
"""

import hashlib
import json
import math

from alberta_framework.evaluation.recurring_ipmnist_retention import (
    PhaseOnlineSummary,
    RecurringIPMNISTTrace,
)


def _digest(value: object) -> str:
    canonical = json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _summary(mean_accuracy: float) -> PhaseOnlineSummary:
    return PhaseOnlineSummary(
        phase_index=0,
        permutation_id="a.v1",
        exposure_index=0,
        observation_count=4,
        mean_pre_update_online_accuracy=mean_accuracy,
        online_mistakes=4,
        mean_post_update_one_step_plasticity=0.0,
    )


def test_phase_summary_canonicalizes_negative_zero_mean() -> None:
    summary = _summary(-0.0)
    assert summary.mean_pre_update_online_accuracy == 0.0
    assert math.copysign(1.0, summary.mean_pre_update_online_accuracy) == 1.0


def test_phase_summary_digest_ignores_zero_sign_spelling() -> None:
    assert _digest(_summary(-0.0).to_config()) == _digest(_summary(0.0).to_config())


def test_trace_canonicalizes_binary_negative_zero() -> None:
    trace = RecurringIPMNISTTrace(
        pre_update_online_accuracy=(-0.0, 1.0, -0.0),
        post_update_one_step_plasticity=(-0.0, 0.5, 1.0),
    )
    assert trace.pre_update_online_accuracy == (0.0, 1.0, 0.0)
    assert all(
        math.copysign(1.0, value) == 1.0 for value in trace.pre_update_online_accuracy
    )
    assert math.copysign(1.0, trace.post_update_one_step_plasticity[0]) == 1.0


def test_trace_digest_ignores_zero_sign_spelling() -> None:
    negative = RecurringIPMNISTTrace(
        pre_update_online_accuracy=(-0.0, 1.0),
        post_update_one_step_plasticity=(0.25, -0.0),
    )
    positive = RecurringIPMNISTTrace(
        pre_update_online_accuracy=(0.0, 1.0),
        post_update_one_step_plasticity=(0.25, 0.0),
    )
    assert _digest(negative.to_config()) == _digest(positive.to_config())


def test_nonzero_values_are_stored_unchanged() -> None:
    trace = RecurringIPMNISTTrace(
        pre_update_online_accuracy=(1.0, 0.0),
        post_update_one_step_plasticity=(0.75, 0.125),
    )
    assert trace.post_update_one_step_plasticity == (0.75, 0.125)
    assert _summary(0.5).mean_pre_update_online_accuracy == 0.5
