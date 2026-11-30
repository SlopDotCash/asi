"""Every externally maintained GitHub Action must resolve to a full commit SHA.

The repository pins ``actions/checkout``, ``actions/setup-python``,
``actions/upload-artifact``, ``actions/download-artifact``, and
``astral-sh/setup-uv`` to 40-character commit SHAs (see commit ``84535b61``,
"ci: pin portability workflow actions") so a re-pointed upstream tag cannot
change what a lane executes. These tests keep that property for every workflow
and composite action instead of relying on review memory.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

WORKFLOWS = sorted(Path(".github/workflows").glob("*.yml"))
COMPOSITE_ACTIONS = sorted(Path(".github/actions").glob("*/action.yml"))
_PINNED_FILES = (*WORKFLOWS, *COMPOSITE_ACTIONS)
_USES = re.compile(r"^\s*(?:-\s+)?uses:\s*(?P<reference>\S+)", re.MULTILINE)
_FULL_SHA = re.compile(r"^[0-9a-f]{40}$")
# The maintainer-owned Claude triage lane tracks the vendor's floating major
# tag on purpose; it is the only documented exception.
_FLOATING_TAG_ALLOWLIST = frozenset(
    {(".github/workflows/claude-pr-triage.yml", "anthropics/claude-code-action")}
)


def _external_uses(path: Path) -> list[str]:
    references = []
    for match in _USES.finditer(path.read_text(encoding="utf-8")):
        reference = match.group("reference")
        if reference.startswith("./") or reference.startswith("docker://"):
            continue
        references.append(reference)
    return references


def test_workflow_and_action_inventory_is_nonempty() -> None:
    assert len(WORKFLOWS) >= 5
    assert COMPOSITE_ACTIONS


@pytest.mark.parametrize("path", _PINNED_FILES, ids=lambda path: str(path))
def test_every_external_action_resolves_to_a_commit_sha(path: Path) -> None:
    floating = []
    for reference in _external_uses(path):
        owner_repo, _, version = reference.partition("@")
        if _FULL_SHA.match(version):
            continue
        if (path.as_posix(), owner_repo) in _FLOATING_TAG_ALLOWLIST:
            continue
        floating.append(reference)
    assert not floating, f"{path} uses floating action references: {floating}"


def test_allowlisted_floating_references_still_exist() -> None:
    listed = {
        (path.as_posix(), reference.partition("@")[0])
        for path in _PINNED_FILES
        for reference in _external_uses(path)
        if not _FULL_SHA.match(reference.partition("@")[2])
    }
    assert listed == _FLOATING_TAG_ALLOWLIST


def test_slow_lane_pins_the_same_revisions_as_the_fast_lane() -> None:
    slow = Path(".github/workflows/slow.yml").read_text(encoding="utf-8")
    fast = Path(".github/workflows/ci.yml").read_text(encoding="utf-8")
    for action in ("actions/checkout", "actions/upload-artifact"):
        pinned = re.search(rf"uses:\s*{action}@(?P<sha>[0-9a-f]{{40}})", fast)
        assert pinned is not None, f"ci.yml no longer pins {action}"
        assert f"uses: {action}@{pinned.group('sha')}" in slow
        assert f"{action}@v" not in slow
