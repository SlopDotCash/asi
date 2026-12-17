"""Strict JSON output contracts for the Step 1/2 smoke CLIs."""

import json
from collections.abc import Callable

import pytest

import alberta_framework.cli as cli
from alberta_framework.cli import _print_json


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_cli_json_rejects_nonfinite_numbers(value: float) -> None:
    with pytest.raises(ValueError):
        _print_json({"final_window_mse": value, "finite": False})


def test_cli_json_finite_payload_is_strict_json(
    capsys: pytest.CaptureFixture[str],
) -> None:
    _print_json({"final_window_mse": 0.125, "finite": True})
    text = capsys.readouterr().out
    assert json.loads(text) == {"final_window_mse": 0.125, "finite": True}
    assert "NaN" not in text
    assert "Infinity" not in text


@pytest.mark.parametrize(
    ("entrypoint", "runner_name"),
    [
        (cli.step1_smoke_main, "run_step1_smoke"),
        (cli.step2_smoke_main, "run_step2_smoke"),
    ],
)
def test_smoke_entrypoint_refuses_nonfinite_result(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    entrypoint: Callable[[list[str]], int],
    runner_name: str,
) -> None:
    class NonfiniteResult:
        finite = False

        def to_dict(self) -> dict[str, object]:
            return {"final_window_mse": float("nan"), "finite": False}

    monkeypatch.setattr(cli, runner_name, lambda *args, **kwargs: NonfiniteResult())
    with pytest.raises(ValueError):
        entrypoint([])
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    "argv",
    [
        ["--n-heads", "0"],
        ["--n-heads", "-1"],
        ["--n-heads", str(1 << 31)],
        ["--feature-dim", "0"],
        ["--feature-dim", "-1"],
        ["--feature-dim", str(1 << 31)],
        ["--feature-dim", "2"],
        ["--steps", "0"],
        ["--steps", "20000"],
        ["--seed", "-1"],
        ["--seed", str(1 << 32)],
        ["--final-window", "0"],
        ["--steps", "4", "--final-window", "32"],
    ],
)
def test_step2_smoke_refuses_out_of_domain_shape_options_as_usage_error(
    monkeypatch: pytest.MonkeyPatch,
    argv: list[str],
) -> None:
    def _must_not_run(*args: object, **kwargs: object) -> object:
        raise AssertionError("runner must not be called for invalid options")

    monkeypatch.setattr(cli, "run_step2_smoke", _must_not_run)
    with pytest.raises(SystemExit) as excinfo:
        cli.step2_smoke_main(argv)
    assert excinfo.value.code == 2
