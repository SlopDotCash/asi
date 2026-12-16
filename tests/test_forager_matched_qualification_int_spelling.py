"""Regression tests: integer options read plain decimal digits only."""

import pytest

from alberta_framework.benchmarks import forager_matched_qualification as lane


def _probe_args(seed: str) -> list[str]:
    return [
        "container-probe",
        "--candidate-id", "candidate",
        "--source-key", "alberta",
        "--source-root", ".",
        "--config", "config.json",
        "--configuration-sha256", "0" * 64,
        "--entrypoint-path", "entry.py",
        "--entrypoint-sha256", "0" * 64,
        "--entrypoint-family", "family",
        "--implementation-kind", "kind",
        "--invocation-style", "style",
        "--expected-result-root", "results",
        "--seed-transport", "transport",
        "--expected-agent", "agent",
        "--horizon", "1",
        "--seed", seed,
        "--image-sha256", "0" * 64,
        "--probe-sha256", "0" * 64,
    ]


@pytest.mark.parametrize("spelling", ["0_0", "+0", " 0", "٠"])
def test_non_plain_seed_spellings_are_refused(spelling: str, capsys) -> None:
    with pytest.raises(SystemExit) as caught:
        lane.main(_probe_args(spelling))
    assert caught.value.code == 2
    assert "invalid plain integer" in capsys.readouterr().err


def test_plain_spelling_still_parses(capsys) -> None:
    # Plain 0 passes the seed check and fails later on image identity.
    assert lane.main(_probe_args("0")) == 2
    err = capsys.readouterr().err
    assert "invalid plain integer" not in err
    assert "probe image identity drifted" in err
