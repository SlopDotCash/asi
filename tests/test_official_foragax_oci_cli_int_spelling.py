"""Foragax OCI integer options read plain decimal digits only."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks._official_foragax_oci_cli import build_parser

pytestmark = pytest.mark.unit


def _parser():
    return build_parser(
        base_image_default="base",
        source_commit_default="0" * 40,
        uv_binary_sha256_default="0" * 64,
    )


_QUALIFY = [
    "qualify", "--first", "a", "--second", "b", "--backend", "cpu",
    "--image-id", "img", "--runtime-profile-id", "prof",
    "--config-sha256", "0" * 64, "--source-archive-sha256", "0" * 64,
    "--workload-identity", "id", "--environment-profile-sha256", "0" * 64,
    "--output", "out.json",
]


@pytest.mark.parametrize("bad", ["1_0", "+5", " 5", "٥"])
def test_qualify_steps_refuses_non_plain_spelling(bad: str) -> None:
    with pytest.raises(SystemExit) as excinfo:
        _parser().parse_args(
            [*_QUALIFY, "--effective-seed", "0", "--steps", bad])
    assert excinfo.value.code == 2


def test_plain_spellings_still_parse() -> None:
    args = _parser().parse_args(
        [*_QUALIFY, "--effective-seed", "-1", "--steps", "10"])
    assert args.effective_seed == -1
    assert args.steps == 10
    launch = _parser().parse_args([
        "emit-launch", "--image-id", "img", "--entrypoint", "run",
        "--config", "cfg", "--index", "0", "--max-steps", "7",
        "--device-index", "0", "--device-index", "1",
    ])
    assert launch.max_steps == 7
    assert launch.device_index == [0, 1]
