"""Hillclimb compare must refuse masquerading counts and byte totals."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

_MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "outputs/hillclimb_local/2026-11-07/compare.py"
)
_spec = importlib.util.spec_from_file_location("hillclimb_compare", _MODULE_PATH)
assert _spec is not None and _spec.loader is not None
compare = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(compare)

ARMS = ("sarsa_q0", "differential_sarsa_rbar0", "sarsa", "differential_sarsa")
SEEDS = (118331, 118332, 118333)


def _write_roster(root: Path, mutate: dict[str, object] | None = None) -> None:
    for arm in ARMS:
        for seed in SEEDS:
            outcome: dict[str, object] = {
                "status": "completed",
                "accepted_events": 5000,
                "reward_sum": 10.0,
                "parameter_change_events": 5000,
                "high_end_visit_count": 100,
                "persistent_bytes_initial": 220,
                "persistent_bytes_final": 220,
            }
            if mutate and arm == ARMS[0] and seed == SEEDS[0]:
                outcome.update(mutate)
            shard = {
                "arm": arm,
                "seed": seed,
                "horizon": 5000,
                "lifecycle_id": f"life-{seed}",
                "source_identity": {"git_head": "abc"},
                "outcome": outcome,
            }
            (root / f"riverswim.{arm}.{seed}.json").write_text(json.dumps(shard))


def test_valid_roster_is_accepted(tmp_path: Path) -> None:
    _write_roster(tmp_path)
    report = compare.compare_ref(tmp_path, "riverswim")
    assert report["arms"]["sarsa_q0"]["high_end_visit_count_by_seed"] == [100, 100, 100]


@pytest.mark.parametrize(
    "mutate",
    [
        {"high_end_visit_count": True},
        {"high_end_visit_count": 100.5},
        {"high_end_visit_count": 5001},
        {"high_end_visit_count": -1},
        {"persistent_bytes_initial": -220},
        {"persistent_bytes_final": 220.0},
        {"parameter_change_events": True},
        {"parameter_change_events": float("inf")},
        {"accepted_events": 5000.0},
        {"reward_sum": True},
    ],
)
def test_masquerading_counts_are_refused(
    tmp_path: Path, mutate: dict[str, object]
) -> None:
    _write_roster(tmp_path, mutate)
    with pytest.raises(AssertionError):
        compare.compare_ref(tmp_path, "riverswim")
