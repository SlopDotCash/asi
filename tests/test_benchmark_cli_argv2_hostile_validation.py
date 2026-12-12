"""Hostile argv containers for diagnostic/IPMNIST benchmark CLI mains."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks import (
    activation_feature_ipmnist,
    adamo_diagnostic,
    l2er_matched_development,
    nap_ipmnist,
    new_directions_v5_v6_audit,
    plasticity_diagnostics,
)

ENTRYPOINTS = [
    activation_feature_ipmnist.main,
    adamo_diagnostic.main,
    l2er_matched_development.main,
    nap_ipmnist.main,
    new_directions_v5_v6_audit.main,
    plasticity_diagnostics.main,
]


@pytest.mark.parametrize("entrypoint", ENTRYPOINTS)
@pytest.mark.parametrize("argv", ["--help", b"--help", {"--help": 1}, [1, 2], 5, {"--catalog"}])
def test_cli_argv_requires_exact_str_sequence(entrypoint, argv, capsys) -> None:
    with pytest.raises(SystemExit) as excinfo:
        entrypoint(argv)
    assert excinfo.value.code == 2
    assert "argv must be" in capsys.readouterr().err
