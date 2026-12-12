"""Host-boundary leftover-identity gates for public Step 2 smoke records."""

from __future__ import annotations

import json

import pytest

from alberta_framework.steps.step2 import (
    Step2AssociativeConfig,
    Step2AssociativeSmokeResult,
    Step2KernelConfig,
    Step2SmokeResult,
    make_step2_associative_learner,
    make_step2_learner,
)

pytestmark = pytest.mark.unit


def _legal_step2_smoke_result(**overrides: object) -> Step2SmokeResult:
    config = Step2KernelConfig()
    payload: dict[str, object] = {
        "config": config,
        "steps": 8,
        "seed": 0,
        "final_window_mse": 0.25,
        "metrics_shape": (8, 2),
        "finite": True,
        "learner_config": make_step2_learner(config).to_config(),
    }
    payload.update(overrides)
    return Step2SmokeResult(**payload)  # type: ignore[arg-type]


def _legal_step2_associative_smoke_result(
    **overrides: object,
) -> Step2AssociativeSmokeResult:
    config = Step2AssociativeConfig()
    payload: dict[str, object] = {
        "config": config,
        "steps": 8,
        "seed": 0,
        "initial_window_nll": 1.5,
        "final_window_nll": 0.75,
        "metrics_shape": (8,),
        "finite": True,
        "learner_config": make_step2_associative_learner(config).to_config(),
    }
    payload.update(overrides)
    return Step2AssociativeSmokeResult(**payload)  # type: ignore[arg-type]


def test_step2_smoke_result_rejects_leftover_identities() -> None:
    """Public Step 2 smoke records must not keep leftover bool/NaN identities."""

    with pytest.raises(ValueError, match="steps"):
        _legal_step2_smoke_result(steps=True)
    with pytest.raises(ValueError, match="steps"):
        _legal_step2_smoke_result(steps=float("nan"))
    with pytest.raises(ValueError, match="seed"):
        _legal_step2_smoke_result(seed=True)
    with pytest.raises(ValueError, match="finite"):
        _legal_step2_smoke_result(finite=1)
    with pytest.raises(ValueError, match="final_window_mse"):
        _legal_step2_smoke_result(final_window_mse=True)
    with pytest.raises(ValueError, match="final_window_mse"):
        _legal_step2_smoke_result(final_window_mse=float("nan"))

    legal = _legal_step2_smoke_result()
    dumped = json.dumps(
        {
            "steps": legal.steps,
            "seed": legal.seed,
            "finite": legal.finite,
            "final_window_mse": legal.final_window_mse,
        },
        allow_nan=False,
    )
    assert '"steps": 8' in dumped
    assert '"seed": 0' in dumped
    assert '"finite": true' in dumped
    assert '"final_window_mse": 0.25' in dumped
    assert '"steps": true' not in dumped
    assert '"seed": true' not in dumped
    assert '"finite": 1' not in dumped
    assert '"final_window_mse": true' not in dumped


def test_step2_associative_smoke_result_rejects_leftover_identities() -> None:
    """Public Step 2 associative smoke records must not keep leftover identities."""

    with pytest.raises(ValueError, match="steps"):
        _legal_step2_associative_smoke_result(steps=True)
    with pytest.raises(ValueError, match="seed"):
        _legal_step2_associative_smoke_result(seed=True)
    with pytest.raises(ValueError, match="finite"):
        _legal_step2_associative_smoke_result(finite=1)
    with pytest.raises(ValueError, match="initial_window_nll"):
        _legal_step2_associative_smoke_result(initial_window_nll=True)
    with pytest.raises(ValueError, match="final_window_nll"):
        _legal_step2_associative_smoke_result(final_window_nll=float("nan"))

    legal = _legal_step2_associative_smoke_result()
    dumped = json.dumps(
        {
            "steps": legal.steps,
            "seed": legal.seed,
            "finite": legal.finite,
            "initial_window_nll": legal.initial_window_nll,
            "final_window_nll": legal.final_window_nll,
        },
        allow_nan=False,
    )
    assert '"steps": 8' in dumped
    assert '"finite": true' in dumped
    assert '"steps": true' not in dumped
    assert '"finite": 1' not in dumped


def test_step2_smoke_results_bind_learner_config_to_their_config() -> None:
    """A frozen record must not attest a learner its config contradicts."""
    legal = _legal_step2_smoke_result()
    assert legal.learner_config == make_step2_learner(legal.config).to_config()
    with pytest.raises(ValueError, match="learner_config"):
        _legal_step2_smoke_result(learner_config={"ok": True})
    other = make_step2_learner(Step2KernelConfig(step_size=0.5)).to_config()
    with pytest.raises(ValueError, match="learner_config"):
        _legal_step2_smoke_result(learner_config=other)
    with pytest.raises(ValueError, match="learner_config"):
        _legal_step2_smoke_result(learner_config={"nested": object()})
    with pytest.raises(ValueError, match="config must be an exact"):
        _legal_step2_smoke_result(config=object())

    # Caller mutation after construction cannot rewrite the frozen record.
    supplied = make_step2_learner(Step2KernelConfig()).to_config()
    record = _legal_step2_smoke_result(learner_config=supplied)
    supplied["n_heads"] = 999
    assert record.learner_config["n_heads"] != 999

    assoc = _legal_step2_associative_smoke_result()
    assert assoc.learner_config == make_step2_associative_learner(
        assoc.config
    ).to_config()
    with pytest.raises(ValueError, match="learner_config"):
        _legal_step2_associative_smoke_result(learner_config={"ok": True})
    # min_effective_budget defaults to 1, so True is a bool/int alias.
    bool_alias = make_step2_associative_learner(Step2AssociativeConfig()).to_config()
    bool_alias["config"]["min_effective_budget"] = True  # type: ignore[index]
    with pytest.raises(ValueError, match="learner_config"):
        _legal_step2_associative_smoke_result(learner_config=bool_alias)
    with pytest.raises(ValueError, match="config must be an exact"):
        _legal_step2_associative_smoke_result(config=object())

    # A single wide container must trip the node budget before its
    # children are pushed, not after allocating a stack entry per child.
    with pytest.raises(ValueError, match="learner_config"):
        _legal_step2_smoke_result(learner_config={"x": [0] * 100_000})
    with pytest.raises(ValueError, match="learner_config"):
        _legal_step2_smoke_result(
            learner_config={f"k{i}": 0 for i in range(100_000)}
        )
