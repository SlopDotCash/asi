"""Huge-int paired statistics must fail as ValueError, not OverflowError."""

import runpy
from pathlib import Path
from typing import Any, cast

import pytest

pytestmark = pytest.mark.unit

_ROOT = Path(__file__).resolve().parents[1]
_DRIVER = runpy.run_path(_ROOT / ".github" / "scripts" / "ipmnist_prereg.py")
_classify_outcome = cast(Any, _DRIVER["classify_outcome"])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"mean_diff": 10**400, "stderr_diff": 0.1, "per_seed_diff": (0.1,)},
        {"mean_diff": -(10**400), "stderr_diff": 0.1, "per_seed_diff": (0.1,)},
        {"mean_diff": 0.1, "stderr_diff": 10**400, "per_seed_diff": (0.1,)},
        {"mean_diff": 0.1, "stderr_diff": 0.1, "per_seed_diff": (10**400,)},
    ],
)
def test_classify_outcome_refuses_huge_int_statistics(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="must be finite|non-empty and finite"):
        _classify_outcome("issue51", **kwargs)
