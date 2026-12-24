"""Hostile task-name/suite identities for rule-discovery suite evaluation."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from alberta_framework.benchmarks import rule_discovery
from alberta_framework.benchmarks.rule_discovery import GENOME_SIZE, evaluate_suite

GENOMES = jnp.zeros((1, GENOME_SIZE), dtype=jnp.float32)


@pytest.mark.parametrize(
    "hostile_names",
    ["M1", {"M1": 1}, None, 5, [1], [["M1"]], {("M1",)}, b"M1", (b"M1",)],
)
def test_evaluate_suite_rejects_hostile_task_names(hostile_names) -> None:
    with pytest.raises(ValueError, match=r"task_names must be"):
        evaluate_suite(GENOMES, hostile_names, seeds=(0,))


def test_evaluate_suite_rejects_unknown_task_name() -> None:
    with pytest.raises(ValueError, match=r"task name is absent from the selected suite"):
        evaluate_suite(GENOMES, ("NOPE",), seeds=(0,))


@pytest.mark.parametrize("hostile_suite", [5, "suite", [("M1", 1)], {1: 2}, {}])
def test_evaluate_suite_rejects_hostile_suite(hostile_suite) -> None:
    with pytest.raises(ValueError, match=r"suite must be|task name is absent"):
        evaluate_suite(GENOMES, ("M1",), seeds=(0,), suite=hostile_suite)


def test_evaluate_suite_valid_names_still_run(monkeypatch) -> None:
    monkeypatch.setattr(
        rule_discovery,
        "evaluate_population",
        lambda genomes, config, **kwargs: np.full((genomes.shape[0],), 0.25),
    )
    mean, per_task = evaluate_suite(GENOMES, ["M1"], seeds=(0,))
    np.testing.assert_allclose(mean, np.asarray([0.25]))
    assert set(per_task) == {"M1"}
