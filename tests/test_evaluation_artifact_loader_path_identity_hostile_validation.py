"""Hostile path identities must fail closed in the evidence loaders.

The five strict-JSON evidence loaders called ``path.read_text(...)``
without an identity gate, so ``None``/``str``/``int`` leaked a bare
``AttributeError`` and a ``Path`` subclass could run hostile
``read_text`` code during loading. Sibling loaders
(``bimu_matched_campaign.load_json_strict``,
``activation_feature_campaign.load_json_strict``) already require the
exact platform ``Path`` type.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from alberta_framework.evaluation.continual_ia_artifact import load_ia_evidence_artifact
from alberta_framework.evaluation.continual_multiagent_artifact import (
    load_evidence_artifact as load_multiagent_evidence_artifact,
)
from alberta_framework.evaluation.ftl_decision_artifact import load_ftl_decision_artifact
from alberta_framework.evaluation.recurring_feature_artifact import (
    load_recurring_feature_artifact,
)
from alberta_framework.evaluation.scale_robust_feature_artifact import (
    load_evidence_artifact as load_scale_robust_evidence_artifact,
)

pytestmark = pytest.mark.unit

_LOADERS = (
    load_ia_evidence_artifact,
    load_recurring_feature_artifact,
    load_ftl_decision_artifact,
    load_multiagent_evidence_artifact,
    load_scale_robust_evidence_artifact,
)
_LOADER_IDS = ("continual_ia", "recurring_feature", "ftl", "multiagent", "scale")


class _HostilePath(type(Path())):  # type: ignore[valid-type,misc]
    def read_text(self, *args: Any, **kwargs: Any) -> str:
        raise AssertionError("hostile read_text must not run")


@pytest.mark.parametrize("loader", _LOADERS, ids=_LOADER_IDS)
@pytest.mark.parametrize(
    "bad_path",
    [None, "artifact.json", b"artifact.json", 0, False, [], {}],
    ids=["none", "str", "bytes", "int", "bool", "list", "dict"],
)
def test_evidence_loaders_reject_non_path_identities(loader: Any, bad_path: Any) -> None:
    with pytest.raises(ValueError, match="path must be an exact Path"):
        loader(bad_path)


@pytest.mark.parametrize("loader", _LOADERS, ids=_LOADER_IDS)
def test_evidence_loaders_reject_path_subclass_without_reading(
    tmp_path: Path, loader: Any
) -> None:
    target = tmp_path / "clean.json"
    target.write_text('{"schema_version":"honest.v1"}', encoding="utf-8")

    with pytest.raises(ValueError, match="path must be an exact Path"):
        loader(_HostilePath(target))


@pytest.mark.parametrize("loader", _LOADERS, ids=_LOADER_IDS)
def test_evidence_loaders_still_load_exact_path(tmp_path: Path, loader: Any) -> None:
    target = tmp_path / "clean.json"
    target.write_text('{"schema_version":"honest.v1"}', encoding="utf-8")

    assert loader(target) == {"schema_version": "honest.v1"}
