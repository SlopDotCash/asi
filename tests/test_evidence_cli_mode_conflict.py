"""Mode-conflict contract of the evidence generate/verify CLIs.

Each CLI either generates a new artifact at ``--output`` or validates an
existing artifact with ``--verify`` ("instead of running").  Passing both
must be refused up front: silently verifying and exiting 0 would let a
caller believe the requested output artifact was generated when no file
was ever written.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import ModuleType

import pytest

from alberta_framework.evaluation import (
    continual_ia_cli,
    continual_multiagent_cli,
    ftl_decision_cli,
    recurring_feature_cli,
    scale_robust_feature_cli,
)

pytestmark = pytest.mark.unit

_CLIS = (
    continual_ia_cli,
    continual_multiagent_cli,
    ftl_decision_cli,
    recurring_feature_cli,
    scale_robust_feature_cli,
)


@pytest.mark.parametrize("cli", _CLIS, ids=lambda cli: cli.__name__.rsplit(".", 1)[-1])
def test_verify_and_output_together_are_refused_before_either_mode(
    cli: ModuleType,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    output = tmp_path / "generated.json"

    status = cli.main(
        ["--verify", str(tmp_path / "existing.json"), "--output", str(output)]
    )
    emitted = json.loads(capsys.readouterr().out)

    assert status == 2
    assert emitted["accepted"] is False
    assert emitted["valid"] is False
    assert "--verify and --output cannot be combined" in emitted["errors"][0]
    assert not output.exists()


@pytest.mark.parametrize("cli", _CLIS, ids=lambda cli: cli.__name__.rsplit(".", 1)[-1])
def test_verify_alone_still_reaches_verification(
    cli: ModuleType,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    status = cli.main(["--verify", str(tmp_path / "missing.json")])
    emitted = json.loads(capsys.readouterr().out)

    assert status == 2
    assert emitted["valid"] is False
    assert "cannot be combined" not in emitted["errors"][0]
