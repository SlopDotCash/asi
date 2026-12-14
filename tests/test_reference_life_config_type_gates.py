"""Reference-life adapters/builders must gate optional config types."""

from __future__ import annotations

import pytest

from alberta_framework.reference_life import (
    ExactDispatchAdapter,
    ExactDispatchConfig,
    ReferenceLifeMetricsAdapter,
    ReferenceLifeMetricsConfig,
    build_prototype_riverswim_life,
    build_prototype_switching_life,
)

pytestmark = pytest.mark.unit

_BAD = (False, 0, "", "x", {})


@pytest.mark.parametrize("bad", _BAD)
def test_exact_dispatch_adapter_rejects_wrong_type_config(bad: object) -> None:
    with pytest.raises(TypeError, match="config must be an ExactDispatchConfig"):
        ExactDispatchAdapter(bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", _BAD)
def test_metrics_adapter_rejects_wrong_type_config(bad: object) -> None:
    with pytest.raises(
        TypeError, match="config must be a ReferenceLifeMetricsConfig"
    ):
        ReferenceLifeMetricsAdapter(bad)  # type: ignore[arg-type]


def test_adapters_keep_valid_and_default_configs() -> None:
    dispatch_config = ExactDispatchConfig()
    metrics_config = ReferenceLifeMetricsConfig()
    assert ExactDispatchAdapter(dispatch_config).config is dispatch_config
    assert ReferenceLifeMetricsAdapter(metrics_config).config is metrics_config
    assert isinstance(ExactDispatchAdapter().config, ExactDispatchConfig)
    assert isinstance(
        ReferenceLifeMetricsAdapter().config, ReferenceLifeMetricsConfig
    )
    # Cross-typed configs are rejected too.
    with pytest.raises(TypeError, match="ExactDispatchConfig"):
        ExactDispatchAdapter(metrics_config)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="ReferenceLifeMetricsConfig"):
        ReferenceLifeMetricsAdapter(dispatch_config)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "builder", [build_prototype_switching_life, build_prototype_riverswim_life]
)
@pytest.mark.parametrize("bad", _BAD)
def test_builders_reject_wrong_type_dispatch_config(builder, bad: object) -> None:
    with pytest.raises(
        TypeError, match="dispatch_config must be an ExactDispatchConfig"
    ):
        builder(
            agent_config=None,  # type: ignore[arg-type]
            environment_config=None,  # type: ignore[arg-type]
            lifecycle_id="prototype.0000000100000002",
            seed=0,
            max_accepted_events=1,
            dispatch_config=bad,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    "builder", [build_prototype_switching_life, build_prototype_riverswim_life]
)
@pytest.mark.parametrize("bad", _BAD)
def test_builders_reject_wrong_type_metrics_config(builder, bad: object) -> None:
    with pytest.raises(
        TypeError, match="metrics_config must be a ReferenceLifeMetricsConfig"
    ):
        builder(
            agent_config=None,  # type: ignore[arg-type]
            environment_config=None,  # type: ignore[arg-type]
            lifecycle_id="prototype.0000000100000002",
            seed=0,
            max_accepted_events=1,
            metrics_config=bad,  # type: ignore[arg-type]
        )
