"""Regression: a shard label cannot forge extra step-summary lines."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

pytestmark = pytest.mark.unit

_ROOT = Path(__file__).resolve().parents[1]
_PLANNER_PATH = _ROOT / ".github" / "scripts" / "plan_pytest_shards.py"


def _load_planner() -> ModuleType:
    spec = importlib.util.spec_from_file_location("plan_pytest_shards", _PLANNER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("label", ["", "unit\n## forged summary", "unit\rforged"])
def test_main_rejects_multiline_or_empty_label(tmp_path: Path, label: str) -> None:
    planner = _load_planner()
    nodeids = tmp_path / "nodeids.txt"
    nodeids.write_text("tests/test_a.py::test_one\n", encoding="utf-8")

    with pytest.raises(ValueError, match="single line"):
        planner.main(
            [
                "--nodeids",
                str(nodeids),
                "--shards",
                "1",
                "--python-version",
                "3.12",
                "--label",
                label,
            ]
        )
