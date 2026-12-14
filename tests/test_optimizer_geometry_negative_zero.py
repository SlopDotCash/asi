"""Negative-zero exactness gates for the frozen geometry result validator.

``validate_streaming_matrix_result`` certifies a record as the exact current
frozen-run record by recomputing the frozen stream and comparing every float
with ``_exact_equal`` / ``_same_float``.  Plain ``==`` aliases ``-0.0`` and
``0.0``, but the module's canonical JSON bytes (and therefore the
``result_sha256`` digest and the retained ``result.{digest}.json`` filename)
distinguish them, so a record whose zero sign differs from the recomputed
frozen run must be refused.
"""

import hashlib
import math

import pytest

from alberta_framework.evaluation.optimizer_geometry import (
    _canonical_json_bytes_raw,
    _exact_equal,
    _same_float,
)


def test_exact_equal_refuses_negative_zero_against_positive_zero() -> None:
    assert _exact_equal(-0.0, 0.0) is False
    assert _exact_equal(0.0, -0.0) is False


def test_exact_equal_accepts_matching_zero_signs() -> None:
    assert _exact_equal(-0.0, -0.0) is True
    assert _exact_equal(0.0, 0.0) is True


def test_exact_equal_refuses_negative_zero_inside_containers() -> None:
    assert _exact_equal({"delta": -0.0}, {"delta": 0.0}) is False
    assert _exact_equal([-0.0], [0.0]) is False
    assert _exact_equal({"delta": -0.0}, {"delta": -0.0}) is True


def test_same_float_refuses_negative_zero_against_positive_zero() -> None:
    with pytest.raises(ValueError, match="does not match the frozen evaluation"):
        _same_float(-0.0, 0.0, name="comparisons[0].final_target_mse_delta")
    with pytest.raises(ValueError, match="does not match the frozen evaluation"):
        _same_float(0.0, -0.0, name="comparisons[0].final_target_mse_delta")


def test_same_float_accepts_matching_zero_signs_and_ordinary_values() -> None:
    _same_float(-0.0, -0.0, name="metric")
    _same_float(0.0, 0.0, name="metric")
    _same_float(1.5, 1.5, name="metric")
    _same_float(-2.25, -2.25, name="metric")


def test_same_float_still_refuses_non_finite_and_mismatched_values() -> None:
    with pytest.raises(ValueError, match="does not match the frozen evaluation"):
        _same_float(math.inf, math.inf, name="metric")
    with pytest.raises(ValueError, match="does not match the frozen evaluation"):
        _same_float(math.nan, math.nan, name="metric")
    with pytest.raises(ValueError, match="does not match the frozen evaluation"):
        _same_float(1.0, 2.0, name="metric")


def test_zero_sign_changes_canonical_digest() -> None:
    # The inconsistency the gates close: the digest layer treats the two
    # zeros as different records, so the exactness layer must too.
    negative = _canonical_json_bytes_raw({"metric": -0.0})
    positive = _canonical_json_bytes_raw({"metric": 0.0})
    assert negative != positive
    assert hashlib.sha256(negative).hexdigest() != hashlib.sha256(positive).hexdigest()
