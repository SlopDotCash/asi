"""Regression: micro stream float options read plain finite decimal only."""

import argparse

import pytest

from alberta_framework.benchmarks.micro_continual import _add_stream_arguments

OPTIONS = (
    "--spectrum-decades",
    "--mean-separation",
    "--component-scale",
    "--class-sparsity",
    "--noise-scale",
    "--offset-scale",
    "--scale-min",
    "--scale-max",
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    _add_stream_arguments(parser)
    return parser


@pytest.mark.parametrize("option", OPTIONS)
@pytest.mark.parametrize("spelling", ["nan", "inf", "+0.5", "0_0.5", " 0.5", "1e999"])
def test_non_plain_float_spellings_refused(option: str, spelling: str) -> None:
    with pytest.raises(SystemExit) as exc:
        _parser().parse_args([option, spelling])
    assert exc.value.code == 2


def test_plain_float_spellings_still_parse() -> None:
    args = _parser().parse_args(["--spectrum-decades", "2.5", "--scale-min", "-1e-2"])
    assert args.spectrum_decades == 2.5
    assert args.scale_min == -0.01
