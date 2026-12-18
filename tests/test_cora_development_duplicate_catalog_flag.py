"""The CORA catalog CLI refuses a duplicate --catalog flag."""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.unit


def test_duplicate_catalog_flag_is_refused(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from alberta_framework.benchmarks.cora_development import main

    with pytest.raises(SystemExit) as excinfo:
        main(["--catalog", "--catalog"])
    assert excinfo.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "may only be given once" in captured.err


def test_single_catalog_flag_still_works(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from alberta_framework.benchmarks.cora_development import main

    assert main(["--catalog"]) == 0
    assert '"schema":"asi.cora_qualification_catalog.v1"' in capsys.readouterr().out
