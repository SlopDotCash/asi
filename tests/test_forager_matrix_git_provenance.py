"""A failed git probe must not attest a clean tree (dirty=False)."""

from types import SimpleNamespace

import pytest

from alberta_framework.benchmarks import forager_matrix as matrix

pytestmark = pytest.mark.unit


def test_git_provenance_reports_unknown_dirty_when_git_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        matrix.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(returncode=128, stdout=""),
    )
    provenance = matrix._git_provenance()
    assert provenance["commit"] is None
    assert provenance["dirty"] is None
    assert provenance["status"] == []
    assert provenance["diff_sha256"] is None


def test_git_provenance_reports_unknown_dirty_when_git_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def missing_git(*args: object, **kwargs: object) -> object:
        raise FileNotFoundError("git")

    monkeypatch.setattr(matrix.subprocess, "run", missing_git)
    provenance = matrix._git_provenance()
    assert provenance["dirty"] is None
    assert provenance["commit"] is None


def test_git_provenance_reports_clean_and_dirty_trees(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def clean_git(*args: object, **kwargs: object) -> SimpleNamespace:
        command = args[0]
        stdout = "abc123\n" if "rev-parse" in command else ""
        return SimpleNamespace(returncode=0, stdout=stdout)

    monkeypatch.setattr(matrix.subprocess, "run", clean_git)
    assert matrix._git_provenance()["dirty"] is False

    def dirty_git(*args: object, **kwargs: object) -> SimpleNamespace:
        command = args[0]
        stdout = " M alberta_framework/x.py\n" if "status" in command else ""
        return SimpleNamespace(returncode=0, stdout=stdout)

    monkeypatch.setattr(matrix.subprocess, "run", dirty_git)
    provenance = matrix._git_provenance()
    assert provenance["dirty"] is True
    assert provenance["status"] == ["M alberta_framework/x.py"]
