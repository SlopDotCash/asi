"""The scale_robust_feature_cli CLI refuses duplicate/abbreviated options.

Plain argparse ``store`` is last-wins, so a repeated ``--output`` or
``--verify`` silently re-aimed generation/verification at the second
path, and ``--ver`` abbreviated ``--verify``.
"""

import pytest

from alberta_framework.evaluation.scale_robust_feature_cli import main


@pytest.mark.parametrize(
    "argv",
    [
        ["--output", "a.json", "--output", "b.json"],
        ["--verify", "a.json", "--verify", "b.json"],
    ],
)
def test_duplicate_option_is_refused(argv, capsys):
    with pytest.raises(SystemExit) as excinfo:
        main(argv)
    assert excinfo.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "may only be given once" in captured.err


def test_abbreviated_option_is_refused(capsys):
    with pytest.raises(SystemExit) as excinfo:
        main(["--ver", "a.json"])
    assert excinfo.value.code == 2
    assert "unrecognized arguments" in capsys.readouterr().err


def test_no_options_still_reports_missing_output(capsys):
    assert main([]) == 2
    assert "generation requires --output" in capsys.readouterr().out
