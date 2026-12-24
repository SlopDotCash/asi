"""Hostile injected-report identities for evaluation CLI entry points."""

from __future__ import annotations

import pytest

from alberta_framework.evaluation import (
    continual_ia_cli,
    continual_multiagent_cli,
    scale_robust_feature_cli,
)

_CASES = [
    (continual_ia_cli, "ContinualIAReport"),
    (continual_multiagent_cli, "ContinualMultiAgentReport"),
    (scale_robust_feature_cli, "ScaleRobustFeatureReport"),
]


@pytest.mark.parametrize(("module", "type_name"), _CASES)
@pytest.mark.parametrize("hostile", [0, False, "report", [], {}])
def test_main_rejects_hostile_report_identity(module, type_name, hostile, tmp_path) -> None:
    output = tmp_path / "evidence.json"
    with pytest.raises(TypeError, match=rf"report must be an exact {type_name}"):
        module.main(["--output", str(output)], report=hostile)
    assert not output.exists()


@pytest.mark.parametrize(("module", "type_name"), _CASES)
def test_main_rejects_hostile_report_before_verify(module, type_name, tmp_path) -> None:
    with pytest.raises(TypeError, match=rf"report must be an exact {type_name}"):
        module.main(["--verify", str(tmp_path / "missing.json")], report=0)
