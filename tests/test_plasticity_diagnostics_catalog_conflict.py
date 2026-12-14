"""The plasticity catalog mode must not silently ignore run options."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.plasticity_diagnostics import main

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "argv",
    [
        ["--catalog", "--dataset", "missing.npz"],
        ["--catalog", "--seed", "1"],
        ["--catalog", "--profile", "contract-smoke"],
    ],
)
def test_catalog_rejects_run_options(
    argv: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(argv)
    assert excinfo.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "--catalog cannot be combined" in captured.err


def test_catalog_alone_still_prints_catalog(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["--catalog"]) == 0
    assert capsys.readouterr().out
