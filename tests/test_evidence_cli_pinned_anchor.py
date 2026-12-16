"""Pinned canonical paths anchor to the repository root, not the cwd.

The continual-IA, continual-multiagent, and scale-robust evidence CLIs
declared ``DEFAULT_OUTPUT`` as a relative ``outputs/...`` path, so
``_resolved_new_output`` resolved the pinned artifact against the
caller's working directory.  From any other directory the real pinned
artifact was not recognised as pinned (only the generic existing-file
refusal caught it, and only while it existed), while a brand-new file at
that relative path under the cwd was refused as if it were the promoted
artifact.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import ModuleType

import pytest

from alberta_framework.evaluation import (
    continual_ia_cli,
    continual_multiagent_cli,
    scale_robust_feature_cli,
)

pytestmark = pytest.mark.unit

_REPOSITORY_ROOT = Path(__file__).resolve().parents[1]

_CASES = (
    (
        continual_ia_cli,
        "outputs/continual_ia/evidence.json",
        "run_continual_ia_benchmark",
    ),
    (
        continual_multiagent_cli,
        "outputs/continual_multiagent/evidence.json",
        "run_continual_multiagent_benchmark",
    ),
    (
        scale_robust_feature_cli,
        "outputs/scale_robust_feature/evidence.v2.json",
        "run_scale_robust_feature_evaluation",
    ),
)


def _forbidden_run(*_args: object, **_kwargs: object) -> object:
    raise AssertionError("the frozen protocol must not run when output is refused")


@pytest.mark.parametrize(("module", "relative_pinned", "run_name"), _CASES)
def test_pinned_canonical_path_is_anchored_to_repository_not_cwd(
    module: ModuleType,
    relative_pinned: str,
    run_name: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pinned = _REPOSITORY_ROOT / relative_pinned
    assert module.DEFAULT_OUTPUT == pinned
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(module, run_name, _forbidden_run)

    status = module.main(["--output", str(pinned)])
    emitted = json.loads(capsys.readouterr().out)

    assert status == 2
    assert "pinned canonical artifact path" in emitted["errors"][0]
    # The same relative path under an unrelated cwd is a new file, not the
    # promoted artifact, so it must not be refused as pinned.
    assert module._resolved_new_output(Path(relative_pinned)) == (
        tmp_path / relative_pinned
    )
