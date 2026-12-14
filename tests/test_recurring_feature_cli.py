"""Output-refusal contract of the recurring-feature evidence CLI.

Generation must refuse an output path that can never be written BEFORE the
frozen gate runs, matching the pinned/existing path refusals.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from alberta_framework.evaluation import recurring_feature_cli
from alberta_framework.recurring_feature_gate import RecurringFeatureGateResult

pytestmark = pytest.mark.unit


def _forbidden_run() -> RecurringFeatureGateResult:
    raise AssertionError("the frozen gate must not run when output is refused")


def test_output_under_existing_file_is_refused_before_gate(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    blocker = tmp_path / "blocker"
    sentinel = b"existing file must survive"
    blocker.write_bytes(sentinel)
    monkeypatch.setattr(
        recurring_feature_cli,
        "run_recurring_feature_gate",
        _forbidden_run,
    )

    status = recurring_feature_cli.main(
        ["--output", str(blocker / "nested" / "evidence.json")]
    )
    emitted = json.loads(capsys.readouterr().out)

    assert status == 2
    assert emitted["valid"] is False
    assert emitted["accepted"] is False
    assert "non-directory ancestor" in emitted["errors"][0]
    assert blocker.read_bytes() == sentinel


def test_output_under_missing_directories_is_still_accepted(
    tmp_path: Path,
) -> None:
    output = tmp_path / "new" / "nested" / "evidence.json"

    assert recurring_feature_cli._resolved_new_output(output) == output.resolve()
