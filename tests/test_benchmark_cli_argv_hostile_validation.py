"""Hostile argv containers for benchmark qualification/development CLI mains."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks import (
    clear_qualification,
    coom_qualification,
    cora_development,
    jepa_transfer_feasibility,
    native_supervised_suite,
    telapa_qualification,
)

ENTRYPOINTS = [
    clear_qualification.main,
    coom_qualification.main,
    cora_development.main,
    jepa_transfer_feasibility.main,
    native_supervised_suite.main,
    telapa_qualification.main,
]


@pytest.mark.parametrize("entrypoint", ENTRYPOINTS)
@pytest.mark.parametrize("argv", ["--help", b"--help", {"--help": 1}, [1, 2], 5, {"--catalog"}])
def test_cli_argv_requires_exact_str_sequence(entrypoint, argv, capsys) -> None:
    with pytest.raises(SystemExit) as excinfo:
        entrypoint(argv)
    assert excinfo.value.code == 2
    assert "argv must be" in capsys.readouterr().err
