"""Hostile report identities for evaluation artifact builders."""

from __future__ import annotations

import pytest

from alberta_framework.evaluation import (
    continual_ia_artifact,
    continual_multiagent_artifact,
    scale_robust_feature_artifact,
)

_CASES = [
    (continual_ia_artifact, "build_ia_consumed_seed_replay", "ContinualIAReport"),
    (continual_multiagent_artifact, "build_evidence_artifact", "ContinualMultiAgentReport"),
    (scale_robust_feature_artifact, "build_evidence_artifact", "ScaleRobustFeatureReport"),
]


@pytest.mark.parametrize(("module", "builder_name", "type_name"), _CASES)
@pytest.mark.parametrize("hostile", [None, 0, False, "report", [], {}])
def test_builder_rejects_hostile_report_identity(module, builder_name, type_name, hostile) -> None:
    with pytest.raises(TypeError, match=rf"report must be an exact {type_name}"):
        getattr(module, builder_name)(hostile)


@pytest.mark.parametrize(("module", "builder_name", "type_name"), _CASES)
def test_builder_rejects_report_subclass_identity(module, builder_name, type_name) -> None:
    report_type = getattr(module, type_name)

    class _Subclass(report_type):
        pass

    with pytest.raises(TypeError, match=rf"report must be an exact {type_name}"):
        getattr(module, builder_name)(_Subclass.__new__(_Subclass))


@pytest.mark.parametrize(
    ("module", "writer_name", "type_name"),
    [
        (continual_ia_artifact, "write_ia_consumed_seed_replay", "ContinualIAReport"),
        (continual_multiagent_artifact, "write_evidence_artifact", "ContinualMultiAgentReport"),
    ],
)
def test_writer_rejects_hostile_report_before_creating_file(
    module, writer_name, type_name, tmp_path
) -> None:
    output = tmp_path / "evidence.json"
    with pytest.raises(TypeError, match=rf"report must be an exact {type_name}"):
        getattr(module, writer_name)(output, None)
    assert not output.exists()
