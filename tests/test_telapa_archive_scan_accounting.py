from __future__ import annotations

import pytest

from alberta_framework.benchmarks import telapa_qualification as telapa
from alberta_framework.benchmarks.telapa_qualification import TeLAPASmokeConfig, run_smoke

pytestmark = pytest.mark.unit


def test_diverse_archive_receipt_charges_retrieve_and_add_scans(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scanned: list[int] = []
    original = telapa.BoundedPolicyArchive._nearest_index_and_within_threshold

    def tracked(archive, query):  # type: ignore[no-untyped-def]
        scanned.append(len(archive.entries))
        return original(archive, query)

    monkeypatch.setattr(
        telapa.BoundedPolicyArchive, "_nearest_index_and_within_threshold", tracked
    )
    result = run_smoke(TeLAPASmokeConfig(steps=8, phase_length=2))
    diverse = [r for r in result["records"] if r["arm"] == "diverse_archive"]
    charged = sum(r["resource_receipt"]["archive_entry_queries"] for r in diverse)
    # run_smoke executes the matrix once and its validator replays it, so the
    # tracked nearest-scan entry examinations are twice the charged total.
    # Both the retrieve scan and the diverse-mode add() scan must be charged.
    assert charged > 0
    assert sum(scanned) == 2 * charged
