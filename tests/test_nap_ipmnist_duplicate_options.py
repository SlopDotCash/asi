"""The nap_ipmnist CLI refuses duplicate/abbreviated options.

Plain argparse ``store``/``store_true`` silently accept a repeated
``--dataset``, ``--seed``, ``--profile`` or ``--catalog``, so the
second spelling silently wins / is indistinguishable from one, and
``--cat`` abbreviated ``--catalog``.
"""

import pytest

from alberta_framework.benchmarks.nap_ipmnist import main


@pytest.mark.parametrize(
    "argv",
    [
        ["--dataset", "a.npz", "--dataset", "b.npz"],
        ["--seed", "1", "--seed", "2", "--catalog"],
        ["--profile", "contract-smoke", "--profile", "contract-smoke", "--catalog"],
        ["--catalog", "--catalog"],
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
        main(["--cat"])
    assert excinfo.value.code == 2
    assert "unrecognized arguments" in capsys.readouterr().err


def test_single_catalog_still_works(capsys):
    assert main(["--catalog"]) == 0
    assert "qualification_gates" in capsys.readouterr().out
