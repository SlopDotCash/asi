"""Hostile path identities must fail closed in the evidence writers.

The four evidence writers called ``path.parent``/``path.open`` or
``path.expanduser()``/``path.resolve()`` without an identity gate, so
``None``/``str``/``int`` leaked a bare ``AttributeError`` (after building
the artifact, in two writers) and a ``Path`` subclass could run hostile
``expanduser``/``open`` code to redirect or fake the write. The sibling
loaders are gated the same way in open #4285, and
``bimu_matched_campaign`` already requires the exact platform ``Path``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from alberta_framework.evaluation.continual_ia_artifact import (
    write_ia_consumed_seed_replay,
)
from alberta_framework.evaluation.continual_multiagent_artifact import (
    write_evidence_artifact,
)
from alberta_framework.evaluation.ftl_decision_artifact import (
    write_ftl_decision_artifact,
)
from alberta_framework.evaluation.recurring_feature_artifact import (
    write_recurring_feature_artifact,
)

pytestmark = pytest.mark.unit


def _writers() -> tuple[Any, ...]:
    return (
        lambda p: write_ia_consumed_seed_replay(p, None),  # type: ignore[arg-type]
        lambda p: write_evidence_artifact(p, None),  # type: ignore[arg-type]
        lambda p: write_ftl_decision_artifact(  # type: ignore[arg-type]
            p, None, evaluation_wall_seconds=0.0
        ),
        lambda p: write_recurring_feature_artifact(  # type: ignore[arg-type]
            p, None, gate_wall_seconds=0.0
        ),
    )


_WRITER_IDS = ("continual_ia", "multiagent", "ftl", "recurring_feature")


class _HostilePath(type(Path())):  # type: ignore[valid-type,misc]
    def expanduser(self) -> Path:  # type: ignore[override]
        raise AssertionError("hostile expanduser must not run")

    def open(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("hostile open must not run")


@pytest.mark.parametrize("writer", _writers(), ids=_WRITER_IDS)
@pytest.mark.parametrize(
    "bad_path",
    [None, "artifact.json", b"artifact.json", 0, False, [], {}],
    ids=["none", "str", "bytes", "int", "bool", "list", "dict"],
)
def test_evidence_writers_reject_non_path_identities(writer: Any, bad_path: Any) -> None:
    with pytest.raises(ValueError, match="path must be an exact Path"):
        writer(bad_path)


@pytest.mark.parametrize("writer", _writers(), ids=_WRITER_IDS)
def test_evidence_writers_reject_path_subclass_without_writing(
    tmp_path: Path, writer: Any
) -> None:
    with pytest.raises(ValueError, match="path must be an exact Path"):
        writer(_HostilePath(tmp_path / "clean.json"))
    assert not (tmp_path / "clean.json").exists()


@pytest.mark.parametrize("writer", _writers(), ids=_WRITER_IDS)
def test_evidence_writers_exact_path_passes_identity_gate(
    tmp_path: Path, writer: Any
) -> None:
    # A None report/result must fail downstream, not at the path gate.
    with pytest.raises(Exception) as excinfo:  # noqa: B017, PT011
        writer(tmp_path / "clean.json")
    assert "path must be an exact Path" not in str(excinfo.value)
