"""Regression: Step 1/2 smoke CLI integer options read plain decimal only."""

import pytest

import alberta_framework.cli as cli


@pytest.mark.parametrize("value", ["+1", "0_1", " 1", "١"])
@pytest.mark.parametrize(
    ("entrypoint", "option"),
    [
        (cli.step1_smoke_main, "--seed"),
        (cli.step1_smoke_main, "--steps"),
        (cli.step2_smoke_main, "--n-heads"),
        (cli.step2_smoke_main, "--feature-dim"),
    ],
)
def test_non_plain_integer_spellings_refused(entrypoint, option, value) -> None:
    with pytest.raises(SystemExit) as exc:
        entrypoint([option, value])
    assert exc.value.code == 2


def test_plain_integer_spelling_still_parses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FiniteResult:
        finite = True

        def to_dict(self) -> dict[str, object]:
            return {"finite": True}

    monkeypatch.setattr(cli, "run_step1_smoke", lambda *args, **kwargs: FiniteResult())
    assert cli.step1_smoke_main(["--seed", "1", "--steps", "2"]) == 0
