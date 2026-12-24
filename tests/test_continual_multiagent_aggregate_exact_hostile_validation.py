"""Hostile exact bindings for continual-multiagent aggregate recomputes.

``_numbers_match`` compared claimed aggregate leaves against their float64
recomputes with ``np.isclose(..., atol=1e-12)`` over an int-accepting read,
and ``_aggregate_array_matches`` did the same with ``np.allclose``. A forged
leaf sitting 5e-13 from the recompute, an int ``1`` for ``1.0``, or a
``-0.0`` for ``0.0`` therefore validated inside the digest-covered
``$.content`` and minted a second content digest for identical evidence.
Genuine producer leaves recompute bit-for-bit from the same primitives
(JSON float round-trips are exact), so exact float identity refuses only
respellings. These tests drive the two bindings directly; the retained
artifact suites cover genuine producer artifacts end to end.
"""

from __future__ import annotations

import numpy as np
import pytest

from alberta_framework.evaluation.continual_multiagent_artifact import (
    _aggregate_array_matches,
    _numbers_match,
)

pytestmark = pytest.mark.unit


def test_numbers_match_is_exact_float_identity() -> None:
    assert _numbers_match(1.0, 1.0)
    assert _numbers_match(-0.0, -0.0)
    assert not _numbers_match(1.0 + 5e-13, 1.0)
    assert not _numbers_match(1.0, 1.0 - 5e-13)
    assert not _numbers_match(-0.0, 0.0)
    assert not _numbers_match(0.0, -0.0)
    assert not _numbers_match(1, 1.0)
    assert not _numbers_match(1.0, 1)
    assert not _numbers_match(True, 1.0)
    assert not _numbers_match(float("inf"), float("inf"))
    assert not _numbers_match(float("nan"), float("nan"))
    assert not _numbers_match(None, 0.0)


def test_aggregate_vector_match_is_bitwise() -> None:
    expected = np.array([0.5, -0.25, 1.0], dtype=np.float64)
    assert _aggregate_array_matches([0.5, -0.25, 1.0], expected)
    assert not _aggregate_array_matches([0.5 + 5e-13, -0.25, 1.0], expected)
    assert not _aggregate_array_matches([0.5, -0.25, 1], expected)
    assert not _aggregate_array_matches([0.5, -0.25, True], expected)
    assert not _aggregate_array_matches([0.5, -0.25], expected)
    assert not _aggregate_array_matches([0.5, -0.25, float("nan")], expected)
    zero = np.array([0.0], dtype=np.float64)
    assert _aggregate_array_matches([0.0], zero)
    assert not _aggregate_array_matches([-0.0], zero)


def test_aggregate_matrix_match_is_bitwise() -> None:
    expected = np.array([[0.5, 0.0], [-0.25, 1.0]], dtype=np.float64)
    assert _aggregate_array_matches([[0.5, 0.0], [-0.25, 1.0]], expected)
    assert not _aggregate_array_matches([[0.5, -0.0], [-0.25, 1.0]], expected)
    assert not _aggregate_array_matches([[0.5, 5e-13], [-0.25, 1.0]], expected)
    assert not _aggregate_array_matches([[0.5, 0], [-0.25, 1.0]], expected)
    assert not _aggregate_array_matches([[0.5, 0.0], [-0.25]], expected)
    assert not _aggregate_array_matches([0.5, 0.0, -0.25, 1.0], expected)


def test_randomized_genuine_leaves_match_and_perturbed_ones_do_not() -> None:
    rng = np.random.default_rng(20261217)
    for _ in range(2000):
        value = float(rng.normal())
        assert _numbers_match(value, value)
        perturbed = float(np.nextafter(value, np.inf))
        assert not _numbers_match(perturbed, value)
        vector = rng.normal(size=4)
        assert _aggregate_array_matches([float(item) for item in vector], vector)
