"""Regression: forager float options read plain finite decimal only."""

import pytest

from alberta_framework.forager_cli import _parser

OPTIONS = (
    "--gamma",
    "--actor-lambda",
    "--critic-lambda",
    "--temperature",
    "--actor-epsilon",
    "--actor-step-size",
    "--critic-step-size",
    "--meta-step-size",
    "--autostep-tau",
    "--sparsity",
    "--bounder-kappa",
    "--td-error-normalizer-decay",
    "--td-error-clip",
    "--actor-gradient-clip-norm",
    "--recurrent-input-scale",
    "--recurrent-scale",
    "--recurrent-update-bias",
)


@pytest.mark.parametrize("option", OPTIONS)
@pytest.mark.parametrize("spelling", ["nan", "inf", "+0.5", "0_0.5", " 0.5"])
def test_non_plain_float_spellings_refused(option: str, spelling: str) -> None:
    with pytest.raises(SystemExit) as exc:
        _parser().parse_args([option, spelling])
    assert exc.value.code == 2


def test_plain_float_spellings_still_parse() -> None:
    args = _parser().parse_args(
        ["--gamma", "0.99", "--actor-step-size", "1e-3", "--recurrent-update-bias", "-1.0"]
    )
    assert args.gamma == 0.99
    assert args.actor_step_size == 0.001
    assert args.recurrent_update_bias == -1.0


@pytest.mark.parametrize("spelling", ["nan", "0.9,inf", "0.9,+0.99"])
def test_reward_trace_decays_refuse_non_plain(spelling: str) -> None:
    with pytest.raises(SystemExit) as exc:
        _parser().parse_args(["--reward-trace-decays", spelling])
    assert exc.value.code == 2


def test_reward_trace_decays_plain_still_parse() -> None:
    args = _parser().parse_args(["--reward-trace-decays", "0.9, 0.99"])
    assert args.reward_trace_decays == (0.9, 0.99)
