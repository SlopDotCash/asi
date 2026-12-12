"""Hostile-input gates for micro-continual host-side helpers."""

from pathlib import Path

import numpy as np
import pytest

from alberta_framework.benchmarks.micro_continual import (
    load_digits_features,
    micro_shard_path,
    two_class_bayes_accuracy,
)


@pytest.mark.parametrize(
    ("mu0", "mu1", "sigma"),
    [
        (np.array([0.0]), np.array([1.0]), np.array([0.0])),
        (np.array([0.0]), np.array([0.0]), np.array([0.0])),
        (np.array([np.nan]), np.array([0.0]), np.array([1.0])),
        (np.array([0.0]), np.array([1.0]), np.array([-1.0])),
        (np.zeros(3), np.ones(1), np.ones(1)),
        (np.array([]), np.array([]), np.array([])),
        (["0"], ["1"], ["1"]),
        (np.zeros((2, 2)), np.ones((2, 2)), np.ones((2, 2))),
        (np.array([True]), np.array([False]), np.array([1.0])),
        (np.ma.masked_array([0.0], mask=[True]), np.array([1.0]), np.array([1.0])),
        (None, np.array([1.0]), np.array([1.0])),
        ({0: 0.0}, np.array([1.0]), np.array([1.0])),
    ],
)
def test_two_class_bayes_accuracy_rejects_hostile_geometry(
    mu0: object, mu1: object, sigma: object
) -> None:
    with pytest.raises(ValueError, match="mu0|mu1|dim_sigma"):
        two_class_bayes_accuracy(mu0, mu1, sigma)  # type: ignore[arg-type]


def test_two_class_bayes_accuracy_valid_unchanged() -> None:
    assert two_class_bayes_accuracy(
        np.array([0.0]), np.array([0.0]), np.array([1.0])
    ) == pytest.approx(0.5)
    accuracy = two_class_bayes_accuracy(
        np.array([0.0, 0.0]), np.array([2.0, 0.0]), np.array([1.0, 1.0])
    )
    assert 0.84 < accuracy < 0.85


@pytest.mark.parametrize(
    ("out_dir", "family", "arm_name", "seed"),
    [
        ("/tmp/out", "../evil", "sgd_raw", 0),
        ("/tmp/out", "input_permutation", "../../evil", 0),
        ("/tmp/out", "input_permutation", "sgd_raw", "0"),
        ("/tmp/out", "input_permutation", "sgd_raw", True),
        ("/tmp/out", "input_permutation", "sgd_raw", 1.5),
        ("/tmp/out", "input_permutation", "sgd_raw", -1),
        ("/tmp/out", None, "sgd_raw", 0),
        ("/tmp/out", "", "sgd_raw", 0),
        ("/tmp/out", "input_permutation", "", 0),
        ("/tmp/out", "a/b", "sgd_raw", 0),
        ("/tmp/out", "input_permutation", "a\\b", 0),
        (5, "input_permutation", "sgd_raw", 0),
        (None, "input_permutation", "sgd_raw", 0),
        ("", "input_permutation", "sgd_raw", 0),
    ],
)
def test_micro_shard_path_rejects_hostile_coordinates(
    out_dir: object, family: object, arm_name: object, seed: object
) -> None:
    with pytest.raises(ValueError, match="out_dir|family|arm_name|seed"):
        micro_shard_path(out_dir, family, arm_name, seed)  # type: ignore[arg-type]


def test_micro_shard_path_valid_unchanged(tmp_path: Path) -> None:
    assert micro_shard_path(tmp_path, "input_permutation", "sgd_raw", 0) == (
        tmp_path / "input_permutation_sgd_raw_seed0.json"
    )
    assert micro_shard_path("/tmp/out", "scale_shift", "gated_norm", 2) == Path(
        "/tmp/out/scale_shift_gated_norm_seed2.json"
    )


@pytest.mark.parametrize("crop", ["yes", 1, 0, None, [], np.bool_(True)])
def test_load_digits_features_rejects_non_bool_crop(crop: object) -> None:
    with pytest.raises(TypeError, match="crop must be an exact bool"):
        load_digits_features(crop)  # type: ignore[arg-type]
