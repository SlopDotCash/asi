"""Regression: official Foragax OCI CLI integer options read plain decimal only."""

import pytest

from alberta_framework.benchmarks._official_foragax_oci_cli import build_parser


def _parser():
    return build_parser(
        base_image_default="base",
        source_commit_default="0" * 40,
        uv_binary_sha256_default="0" * 64,
    )


_LAUNCH = [
    "emit-launch",
    "--image-id",
    "img",
    "--entrypoint",
    "run",
    "--config",
    "cfg",
    "--index",
    "0",
]


@pytest.mark.parametrize("value", ["+1", "0_1", " 1", "١"])
@pytest.mark.parametrize("option", ["--max-steps", "--device-index"])
def test_non_plain_launch_integer_spellings_refused(option, value) -> None:
    with pytest.raises(SystemExit) as exc:
        _parser().parse_args([*_LAUNCH, option, value])
    assert exc.value.code == 2


def test_plain_launch_integer_spellings_still_parse() -> None:
    args = _parser().parse_args(
        [*_LAUNCH, "--max-steps", "10", "--device-index", "0", "--device-index", "1"]
    )
    assert args.max_steps == 10
    assert args.device_index == [0, 1]
