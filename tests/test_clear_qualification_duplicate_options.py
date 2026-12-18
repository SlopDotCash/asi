"""The clear_qualification CLI refuses duplicate options.

Plain argparse ``store``/``store_true`` silently accept a repeated
``--dataset-root`` or ``--prospective-assets``, so the second
spelling silently wins / is indistinguishable from one.
"""

import pytest

from alberta_framework.benchmarks.clear_qualification import main


@pytest.mark.parametrize(
    "argv",
    [
        ["--dataset-root", "a", "--dataset-root", "b"],
        ["--prospective-assets", "--prospective-assets"],
    ],
)
def test_duplicate_option_is_refused(argv, capsys):
    with pytest.raises(SystemExit) as excinfo:
        main(argv)
    assert excinfo.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "may only be given once" in captured.err


def test_single_prospective_assets_still_works(capsys):
    assert main(["--prospective-assets"]) == 0
    assert "clear100-train-image-only.zip" in capsys.readouterr().out
