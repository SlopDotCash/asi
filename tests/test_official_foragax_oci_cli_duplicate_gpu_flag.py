"""The OCI CLI parser refuses a duplicate --gpu flag.

Plain ``store_true`` silently accepts ``--gpu --gpu``, so a duplicated
flag in a scripted launch is indistinguishable from a single one.
"""

import pytest

from alberta_framework.benchmarks._official_foragax_oci_cli import build_parser

BASE = [
    "emit-launch", "--image-id", "img", "--entrypoint", "run",
    "--config", "cfg", "--index", "0",
]


def _parser():
    return build_parser(
        base_image_default="base",
        source_commit_default="0" * 40,
        uv_binary_sha256_default="0" * 64,
    )


def test_duplicate_gpu_flag_is_refused(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        _parser().parse_args([*BASE, "--gpu", "--gpu"])
    assert excinfo.value.code == 2
    assert "may only be given once" in capsys.readouterr().err


def test_single_gpu_flag_still_works() -> None:
    assert _parser().parse_args([*BASE, "--gpu"]).gpu is True
    assert _parser().parse_args(BASE).gpu is False
