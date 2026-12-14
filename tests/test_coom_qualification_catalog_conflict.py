"""The COOM catalog mode must not silently ignore run options."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.coom_qualification import main

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "argv",
    [
        ["--catalog-only", "--sequence", "CD8"],
        ["--catalog-only", "--steps-per-task", "9"],
    ],
)
def test_catalog_only_rejects_run_options(
    argv: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(argv)
    assert excinfo.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "--catalog-only cannot be combined" in captured.err


def test_catalog_only_alone_still_prints_catalog(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["--catalog-only"]) == 0
    assert capsys.readouterr().out
