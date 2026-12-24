"""The crossval output must never replace the search artifact it cites."""

import importlib.util
import os
from pathlib import Path

import pytest


def _crossval_module():
    path = (
        Path(__file__).parents[1]
        / "outputs/rule_discovery/crossval_gauss.py"
    )
    spec = importlib.util.spec_from_file_location("crossval_gauss", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("could not load crossval_gauss module")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_paths_accepts_distinct_input_and_output(tmp_path: Path) -> None:
    crossval = _crossval_module()
    search = tmp_path / "search.json"
    search.write_text("{}")
    out = tmp_path / "crossval.json"
    assert crossval._paths([str(search), str(out)]) == (search, out)


def test_paths_refuses_output_equal_to_search_artifact(tmp_path: Path) -> None:
    crossval = _crossval_module()
    search = tmp_path / "search.json"
    search.write_text("{}")
    with pytest.raises(SystemExit, match="must differ"):
        crossval._paths([str(search), str(search)])
    alias = tmp_path / "alias.json"
    alias.symlink_to(search)
    with pytest.raises(SystemExit, match="must differ"):
        crossval._paths([str(search), str(alias)])
    hardlink = tmp_path / "hardlink.json"
    os.link(search, hardlink)
    with pytest.raises(SystemExit, match="must differ"):
        crossval._paths([str(search), str(hardlink)])


def test_paths_refuses_wrong_argument_count(tmp_path: Path) -> None:
    crossval = _crossval_module()
    search = tmp_path / "search.json"
    with pytest.raises(SystemExit, match="usage:"):
        crossval._paths([str(search)])
    with pytest.raises(SystemExit, match="usage:"):
        crossval._paths([str(search), str(tmp_path / "out.json"), "extra"])


def test_paths_refuses_occupied_output_before_evaluation(tmp_path: Path) -> None:
    crossval = _crossval_module()
    search = tmp_path / "search.json"
    search.write_text("{}")
    occupied = tmp_path / "crossval.json"
    occupied.write_text("{}")
    with pytest.raises(SystemExit, match="already exists"):
        crossval._paths([str(search), str(occupied)])
    dangling = tmp_path / "dangling.json"
    dangling.symlink_to(tmp_path / "missing.json")
    with pytest.raises(SystemExit, match="already exists"):
        crossval._paths([str(search), str(dangling)])
    fresh = tmp_path / "fresh.json"
    assert crossval._paths([str(search), str(fresh)]) == (search, fresh)
