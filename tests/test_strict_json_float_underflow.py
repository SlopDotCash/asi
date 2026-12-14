"""A nonzero JSON float token must not silently load as zero.

The shared strict loader already refuses exponent overflow (``1e400`` would
become ``inf``), but the symmetric underflow was accepted: ``1e-400`` loaded
as ``0.0`` and ``-1e-400`` as ``-0.0``.  For integrity-sensitive artifacts
that rewrites a configured nonzero value into a different, often specially
meaningful identity (a zero decay, rate, or tolerance) instead of failing
closed at the boundary.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from alberta_framework._strict_json import (
    load_strict_json_object,
    load_strict_json_object_from_text,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "raw",
    (
        '{"value":1e-400}',
        '{"value":-1e-400}',
        '{"value":2.4e-324}',
        '{"value":0.001e-400}',
        '{"nested":{"value":1E-999}}',
        '{"values":[1.0,1e-400]}',
    ),
)
def test_shared_strict_loader_rejects_float_underflow_to_zero(raw: str) -> None:
    with pytest.raises(ValueError, match="underflows to zero"):
        load_strict_json_object_from_text(raw, label="test")


def test_shared_strict_path_loader_rejects_float_underflow_to_zero(
    tmp_path: Path,
) -> None:
    path = tmp_path / "underflow.json"
    path.write_text('{"value":1e-400}', encoding="utf-8")

    with pytest.raises(ValueError, match="underflows to zero"):
        load_strict_json_object(path)


def test_shared_strict_loader_keeps_true_zeros_and_representable_subnormals() -> None:
    assert load_strict_json_object_from_text(
        '{"zero":0.0,"scaled_zero":0.00e-400,"negative_zero":-0.0,'
        '"smallest":5e-324,"rounds_up":2.5e-324,"small":-1e-200}',
        label="test",
    ) == {
        "zero": 0.0,
        "scaled_zero": 0.0,
        "negative_zero": -0.0,
        "smallest": 5e-324,
        "rounds_up": 5e-324,
        "small": -1e-200,
    }
