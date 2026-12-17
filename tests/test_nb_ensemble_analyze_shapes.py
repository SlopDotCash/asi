"""Regression tests for paired-trace shape validation in nb_ensemble_analyze."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "outputs/ipmnist_screening/nb_ensemble/nb_ensemble_analyze.py"
)


def _load_module():
    spec = importlib.util.spec_from_file_location("nb_ensemble_analyze", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_traces(root: Path, shapes: dict[str, tuple[int, int]]) -> None:
    for tag, shape in shapes.items():
        np.save(root / f"{tag}_seed0_per_step.npy", np.ones(shape, dtype=np.uint8))


def _run(module, root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(module, "OUT", root)
    monkeypatch.setattr(sys, "argv", ["nb_ensemble_analyze.py"])
    module.main()


def test_matching_paired_traces_still_report(tmp_path, monkeypatch):
    module = _load_module()
    _write_traces(
        tmp_path,
        {
            "nb_ensemble_champion": (2, 5000),
            "sigma0_shiftnorm_d099": (2, 5000),
            "naive_bayes": (2, 5000),
        },
    )
    _run(module, tmp_path, monkeypatch)
    report = json.loads(
        (tmp_path / "analysis_nb_ensemble_champion_seed0.json").read_text()
    )
    assert report["n_tasks"] == 2
    assert report["plateau_3500_5000"]["ensemble"] == 1.0


@pytest.mark.parametrize(
    "shapes",
    [
        # A shorter champion arm must not silently drop ensemble/NB tasks.
        {
            "nb_ensemble_champion": (3, 5000),
            "sigma0_shiftnorm_d099": (2, 5000),
            "naive_bayes": (3, 5000),
        },
        # A 4000-step trace has no truthful "3500-5000" bucket.
        {
            "nb_ensemble_champion": (2, 4000),
            "sigma0_shiftnorm_d099": (2, 4000),
            "naive_bayes": (2, 4000),
        },
        # Steps past 5000 must not leak into the 3500-5000 plateau.
        {
            "nb_ensemble_champion": (2, 6000),
            "sigma0_shiftnorm_d099": (2, 6000),
            "naive_bayes": (2, 6000),
        },
    ],
)
def test_mismatched_paired_traces_fail_before_writing(
    tmp_path, monkeypatch, shapes
):
    module = _load_module()
    _write_traces(tmp_path, shapes)
    with pytest.raises(ValueError, match="paired per-step traces"):
        _run(module, tmp_path, monkeypatch)
    assert not (tmp_path / "analysis_nb_ensemble_champion_seed0.json").exists()


def test_mismatched_nb_weight_trace_fails_before_writing(tmp_path, monkeypatch):
    module = _load_module()
    _write_traces(
        tmp_path,
        {
            "nb_ensemble_champion": (2, 5000),
            "sigma0_shiftnorm_d099": (2, 5000),
            "naive_bayes": (2, 5000),
        },
    )
    np.save(
        tmp_path / "nb_ensemble_champion_seed0_nb_weight.npy",
        np.ones((2, 4000), dtype=np.float16),
    )
    with pytest.raises(ValueError, match="paired per-step traces"):
        _run(module, tmp_path, monkeypatch)
    assert not (tmp_path / "analysis_nb_ensemble_champion_seed0.json").exists()
