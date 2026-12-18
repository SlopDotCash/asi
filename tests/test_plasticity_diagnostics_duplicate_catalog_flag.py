"""The plasticity_diagnostics CLI refuses a duplicate --catalog.

Plain ``store_true`` silently accepts ``--catalog --catalog``, so a
duplicated flag in a scripted invocation is indistinguishable from a
single deliberate one.
"""

import pytest

from alberta_framework.benchmarks.plasticity_diagnostics import main


def test_duplicate_catalog_flag_is_refused(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["--catalog", "--catalog"])
    assert excinfo.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "may only be given once" in captured.err


def test_single_catalog_flag_still_works(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["--catalog"]) == 0
    assert '"schema": "asi.loss_of_plasticity_mnist_development.v2"' in capsys.readouterr().out
