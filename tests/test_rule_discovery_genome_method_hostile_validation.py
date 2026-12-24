"""Hostile-input gates for rule-discovery genome summary helpers."""

import numpy as np
import pytest

from alberta_framework.benchmarks.rule_discovery import (
    GENOME_SIZE,
    champion_form_genome,
    decode_genome,
    describe_genome,
    flag_count,
    genome_from_config,
    penalized_fitness,
)


def _genome(value: float = 0.0) -> np.ndarray:
    return np.full(GENOME_SIZE, value, dtype=np.float64)


@pytest.mark.parametrize(
    "genome",
    [
        np.full(GENOME_SIZE, np.nan),
        np.full(GENOME_SIZE, np.inf),
        ["0.5"] * GENOME_SIZE,
        np.ones(GENOME_SIZE, dtype=bool),
        np.ones(GENOME_SIZE, dtype=complex),
        {index: 0 for index in range(GENOME_SIZE)},
        np.ma.masked_array(np.ones(GENOME_SIZE), mask=np.ones(GENOME_SIZE, dtype=bool)),
        "0" * GENOME_SIZE,
        None,
    ],
)
def test_decode_genome_rejects_hostile_genomes(genome: object) -> None:
    with pytest.raises(ValueError, match="genome"):
        decode_genome(genome)  # type: ignore[arg-type]


def test_decode_genome_valid_inputs_unchanged() -> None:
    config = decode_genome(champion_form_genome())
    assert config["norm"] == 1.0
    assert config["lr"] == pytest.approx(0.01)
    assert decode_genome([0] * GENOME_SIZE)["norm"] == 0.0
    assert "norm" in describe_genome(champion_form_genome())
    with pytest.raises(ValueError, match="genome"):
        describe_genome(np.full(GENOME_SIZE, np.nan))


def _config() -> dict[str, float]:
    return decode_genome(_genome())


@pytest.mark.parametrize(
    "config",
    [
        None,
        [0.0] * GENOME_SIZE,
        {key: value for key, value in _config().items() if key != "lr"},
        {**_config(), "bogus": 1.0},
        {**_config(), "lr": "0.01"},
        {**_config(), "lr": True},
        {**_config(), "lr": float("nan")},
        {**_config(), "lr": float("inf")},
        {**_config(), "lr": 0.0},
        {**_config(), "lr": -1.0},
        {**_config(), "norm_decay": 1.0},
        {**_config(), "norm_decay": -0.5},
        {**_config(), "lr": 10**400},
    ],
)
def test_genome_from_config_rejects_hostile_configs(config: object) -> None:
    with pytest.raises(ValueError, match="config"):
        genome_from_config(config)  # type: ignore[arg-type]


def test_genome_from_config_roundtrip_unchanged() -> None:
    config = decode_genome(champion_form_genome())
    rebuilt = genome_from_config(config)
    assert decode_genome(rebuilt) == pytest.approx(config)


@pytest.mark.parametrize(
    "genome",
    [
        [],
        [1, 1],
        np.ones((3, GENOME_SIZE)),
        "111",
        {0: 1, 1: 1},
        np.full(GENOME_SIZE, np.nan),
        None,
    ],
)
def test_flag_count_rejects_hostile_genomes(genome: object) -> None:
    with pytest.raises(ValueError, match="genome"):
        flag_count(genome)  # type: ignore[arg-type]


def test_flag_count_valid_unchanged() -> None:
    assert flag_count(champion_form_genome()) == 3
    assert flag_count(_genome()) == 0


@pytest.mark.parametrize(
    ("accuracy", "genomes"),
    [
        (np.array(0.9), np.ones((2, GENOME_SIZE))),
        (np.array([0.9]), np.ones((3, GENOME_SIZE))),
        (np.array([0.9]), np.ones(GENOME_SIZE)),
        (np.array([np.nan]), np.ones((1, GENOME_SIZE))),
        (np.array([0.9, 0.8]), np.ones((2, 3))),
        (np.array(["0.9"]), np.ones((1, GENOME_SIZE))),
        (np.array([True]), np.ones((1, GENOME_SIZE))),
        ({0: 0.9}, np.ones((1, GENOME_SIZE))),
        (np.array([0.9]), np.full((1, GENOME_SIZE), np.nan)),
        (None, np.ones((1, GENOME_SIZE))),
    ],
)
def test_penalized_fitness_rejects_hostile_inputs(
    accuracy: object, genomes: object
) -> None:
    with pytest.raises(ValueError, match="accuracy|genomes"):
        penalized_fitness(accuracy, genomes)  # type: ignore[arg-type]


def test_penalized_fitness_valid_unchanged() -> None:
    result = penalized_fitness(
        np.array([0.9, 0.8]),
        np.stack([champion_form_genome(), _genome()]),
    )
    assert result == pytest.approx([0.9 - 3 * 0.0015, 0.8])
