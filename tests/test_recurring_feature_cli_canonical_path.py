"""The pinned recurring-feature artifact path must not depend on the cwd."""

from pathlib import Path

import pytest

from alberta_framework.evaluation.recurring_feature_cli import (
    DEFAULT_OUTPUT,
    _resolved_new_output,
)


def test_canonical_output_is_anchored_to_repository_root() -> None:
    assert DEFAULT_OUTPUT.is_absolute()
    assert DEFAULT_OUTPUT.parts[-3:] == (
        "outputs",
        "recurring_feature",
        "evidence.v1.json",
    )
    assert DEFAULT_OUTPUT.parent.parent.parent == Path(__file__).resolve().parents[1]


def test_relative_output_from_foreign_cwd_is_not_the_pinned_artifact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    resolved = _resolved_new_output(
        Path("outputs/recurring_feature/evidence.v1.json")
    )
    assert resolved == tmp_path / "outputs/recurring_feature/evidence.v1.json"


def test_pinned_artifact_is_refused_by_absolute_path() -> None:
    with pytest.raises(FileExistsError, match="pinned canonical artifact"):
        _resolved_new_output(DEFAULT_OUTPUT)
