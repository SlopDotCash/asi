"""IPMNIST ceiling integer options read plain decimal digits only."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.ipmnist_ceiling import _parser

pytestmark = pytest.mark.unit

_BASE = ["stationary", "--output-dir", "out"]


@pytest.mark.parametrize("bad", ["1_0", "+5", " 5", "٥"])
def test_seed_refuses_non_plain_spelling(bad: str) -> None:
    with pytest.raises(SystemExit) as excinfo:
        _parser().parse_args([*_BASE, "--seed", bad])
    assert excinfo.value.code == 2


def test_plain_spellings_still_parse() -> None:
    args = _parser().parse_args(
        [*_BASE, "--seed", "-1", "--n-tasks", "60",
         "--epochs", "30", "--batch-size", "128"])
    assert args.seed == -1
    assert args.n_tasks == 60
    assert args.epochs == 30
    assert args.batch_size == 128
