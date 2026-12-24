"""CLI boundary tests for ``asi-rule-discovery-summary``.

Invalid seed selections and missing campaign inputs are usage errors:
the console entry point must report them through argparse (exit 2)
instead of leaking an uncaught ``ValueError`` traceback.
"""

from pathlib import Path

import pytest

from alberta_framework.benchmarks.rule_discovery_summary import main


@pytest.mark.parametrize(
    "seed_args",
    [
        ["--seeds", "0", "0"],
        ["--seeds", "-1"],
        ["--seeds", "4294967296"],
    ],
)
def test_invalid_seeds_are_usage_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], seed_args: list[str]
) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(
            [
                "--screen-dir",
                str(tmp_path),
                "--confirm-dir",
                str(tmp_path),
                *seed_args,
            ]
        )
    assert excinfo.value.code == 2
    assert "error:" in capsys.readouterr().err


def test_missing_campaign_inputs_are_usage_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(
            [
                "--screen-dir",
                str(tmp_path / "screen"),
                "--confirm-dir",
                str(tmp_path / "confirm"),
            ]
        )
    assert excinfo.value.code == 2
    assert "missing seed" in capsys.readouterr().err
