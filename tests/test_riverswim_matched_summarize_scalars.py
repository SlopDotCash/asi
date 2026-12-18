"""Riverswim matched summarize must refuse masquerading scalar types."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

_MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "outputs/reference_life_control_calibration"
    / "riverswim-matched-optimistic-2026-11-28/summarize.py"
)
_spec = importlib.util.spec_from_file_location("riverswim_matched_summarize", _MODULE_PATH)
assert _spec is not None and _spec.loader is not None
summarize_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(summarize_mod)


def _roster(tmp_path: Path, first_row: dict[str, object]) -> Path:
    raw = tmp_path / "lives"
    raw.mkdir()
    for arm in summarize_mod.ARMS:
        for seed in summarize_mod.SEEDS:
            name = f"{arm}-{seed}.json"
            payload = first_row if name == "sarsa_q0-612670.json" else {}
            (raw / name).write_text(json.dumps(payload))
    return raw


def _first_row(**overrides: object) -> dict[str, object]:
    life_hash = hashlib.sha256(b"asi.riverswim.matched.612670").hexdigest()
    row: dict[str, object] = {
        "seed": 612670,
        "arm": "sarsa_q0",
        "horizon": 20000,
        "lifecycle_id": f"prototype.{life_hash[:16]}",
        "source_identity": {"git_head": summarize_mod.PLAN_HEAD, "files": {}},
        "evidence_policy": summarize_mod.POLICY,
        "agent_manifest_id": "manifest",
        "initial_q_value": 10.0,
    }
    row.update(overrides)
    return row


@pytest.mark.parametrize(
    "overrides",
    [
        {"seed": 612670.0},
        {"horizon": 20000.0},
        {"initial_q_value": 10},
        {"initial_q_value": True},
    ],
)
def test_masquerading_identity_scalars_are_refused(
    tmp_path: Path, overrides: dict[str, object]
) -> None:
    raw = _roster(tmp_path, _first_row(**overrides))
    with pytest.raises(ValueError):
        summarize_mod.summarize(raw, tmp_path)
