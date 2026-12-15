"""Huge-int fail-closed gate for reference-life checkpoint JSON numbers.

Checkpoint manifest numbers are read with ``_require_float`` after canonical
JSON loading. A 401-digit integer token parses to an exact ``int`` and
survives the canonical re-encode check, so its ``float(value)`` overflow
used to leak ``OverflowError`` out of checkpoint loading instead of the
checkpoint ``ValueError`` refusal.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import alberta_framework.reference_life_checkpoint as checkpoint_module
from alberta_framework.reference_life_checkpoint import _require_float

pytestmark = pytest.mark.unit

_HUGE = 10**400
_TOKEN = "1" + "0" * 400


@pytest.mark.parametrize("huge", [_HUGE, -_HUGE])
def test_require_float_refuses_huge_int(huge: int) -> None:
    with pytest.raises(ValueError, match="must be finite"):
        _require_float(huge, path="manifest.environment.reward_left")


def test_require_float_keeps_ordinary_numbers() -> None:
    assert _require_float(3, path="probe") == 3.0
    assert _require_float(1.5, path="probe") == 1.5
    with pytest.raises(ValueError, match="must be a finite JSON number"):
        _require_float(True, path="probe")
    with pytest.raises(ValueError, match="must be a finite JSON number"):
        _require_float("1.5", path="probe")


def test_huge_int_json_token_refused_after_canonical_load(tmp_path: Path) -> None:
    payload = json.loads('{"reward_left": ' + _TOKEN + "}")
    assert type(payload["reward_left"]) is int
    with pytest.raises(ValueError, match="must be finite"):
        _require_float(payload["reward_left"], path="manifest.environment.reward_left")

    canonical = tmp_path / "manifest.json"
    canonical.write_bytes(b'{"reward_left":' + _TOKEN.encode("ascii") + b"}\n")
    loaded = checkpoint_module._load_canonical_json(canonical)
    assert type(loaded["reward_left"]) is int
    with pytest.raises(ValueError, match="must be finite"):
        _require_float(loaded["reward_left"], path="manifest.environment.reward_left")
