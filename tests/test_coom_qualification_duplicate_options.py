"""The coom_qualification CLI refuses duplicate options.

Plain argparse ``store``/``store_true`` silently accept a repeated
``--sequence``, ``--steps-per-task`` or ``--catalog-only``, so the
second spelling silently wins / is indistinguishable from one.
"""

import pytest

from alberta_framework.benchmarks.coom_qualification import main


@pytest.mark.parametrize(
    "argv",
    [
        ["--sequence", "CD8", "--sequence", "CO8"],
        ["--steps-per-task", "1", "--steps-per-task", "2"],
        ["--catalog-only", "--catalog-only"],
    ],
)
def test_duplicate_option_is_refused(argv, capsys):
    with pytest.raises(SystemExit) as excinfo:
        main(argv)
    assert excinfo.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "may only be given once" in captured.err


def test_single_catalog_only_still_works(capsys):
    assert main(["--catalog-only"]) == 0
    assert '"benchmark_id": "coom"' in capsys.readouterr().out
