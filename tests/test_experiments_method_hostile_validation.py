"""Host-method hostile containers in experiments must fail closed."""

from __future__ import annotations

import numpy as np
import pytest

from alberta_framework.utils.experiments import (
    AggregatedResults,
    aggregate_metrics,
    extract_hyperparameter_results,
    get_final_performance,
    get_metric_timeseries,
    run_multi_seed_experiment,
    run_single_experiment,
)

pytestmark = pytest.mark.unit


def _agg(name: str = "c") -> AggregatedResults:
    return AggregatedResults(
        config_name=name,
        seeds=[0, 1],
        metric_arrays={"m": np.array([[1.0, 2.0], [3.0, 4.0]])},
        summary={},
    )


@pytest.mark.parametrize("results", [None, {"a": 1}, "ab", 5, (object(),)])
def test_aggregate_metrics_rejects_non_list_results(results: object) -> None:
    with pytest.raises(ValueError, match="results must be an exact list"):
        aggregate_metrics(results)  # type: ignore[arg-type]


@pytest.mark.parametrize("results", [[None], [123], ["x"]])
def test_aggregate_metrics_rejects_non_result_elements(results: object) -> None:
    with pytest.raises(ValueError, match="SingleRunResult"):
        aggregate_metrics(results)  # type: ignore[arg-type]


@pytest.mark.parametrize("config", [None, {}, "x", 5])
def test_run_single_experiment_rejects_non_config(config: object) -> None:
    with pytest.raises(TypeError, match="config must be an ExperimentConfig"):
        run_single_experiment(config, 0)  # type: ignore[arg-type]


@pytest.mark.parametrize("configs", [[None], [123], ["x"]])
def test_run_multi_seed_rejects_non_config_elements(configs: object) -> None:
    with pytest.raises(TypeError, match="config must be an ExperimentConfig"):
        run_multi_seed_experiment(
            configs, seeds=[0], parallel=False, show_progress=False  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"parallel": "yes"},
        {"parallel": 1},
        {"show_progress": "yes"},
        {"show_progress": None},
        {"n_jobs": "x"},
        {"n_jobs": True},
        {"n_jobs": 0},
        {"n_jobs": 1.5},
    ],
)
def test_run_multi_seed_rejects_hostile_execution_options(
    kwargs: dict[str, object],
) -> None:
    """Non-bool flags used to be read by truthiness, even for an empty run."""
    with pytest.raises(ValueError, match="parallel|show_progress|n_jobs"):
        run_multi_seed_experiment([], seeds=[0], **kwargs)  # type: ignore[arg-type]


def test_run_multi_seed_empty_still_returns_empty() -> None:
    assert run_multi_seed_experiment([], seeds=[0], parallel=False) == {}


@pytest.mark.parametrize("results", [None, {"m": np.ones((2, 2))}, []])
def test_get_metric_timeseries_rejects_non_aggregate(results: object) -> None:
    with pytest.raises(TypeError, match="results must be an AggregatedResults"):
        get_metric_timeseries(results, "m")  # type: ignore[arg-type]


@pytest.mark.parametrize("metric", [None, 5, ["m"], "nope"])
def test_get_metric_timeseries_rejects_unknown_metric(metric: object) -> None:
    with pytest.raises(ValueError, match="metric"):
        get_metric_timeseries(_agg(), metric)  # type: ignore[arg-type]


@pytest.mark.parametrize("results", [None, [_agg()], "ab"])
def test_get_final_performance_rejects_non_dictionary(results: object) -> None:
    with pytest.raises(ValueError, match="results must be an exact dictionary"):
        get_final_performance(results, "m")  # type: ignore[arg-type]


@pytest.mark.parametrize("metric", [None, 5, ["m"], "nope"])
def test_get_final_performance_rejects_unknown_metric(metric: object) -> None:
    with pytest.raises(ValueError, match="metric"):
        get_final_performance({"c": _agg()}, metric)  # type: ignore[arg-type]


def test_get_final_performance_rejects_non_aggregate_value() -> None:
    with pytest.raises(TypeError, match="AggregatedResults"):
        get_final_performance({"c": 123}, "m")  # type: ignore[dict-item]


def test_get_final_performance_validates_metric_even_when_empty() -> None:
    with pytest.raises(ValueError, match="metric must be an exact string"):
        get_final_performance({}, ["m"])  # type: ignore[arg-type]
    assert get_final_performance({}, "m") == {}


def test_extract_hyperparameter_rejects_non_callable_extractor() -> None:
    with pytest.raises(ValueError, match="param_extractor must be callable"):
        extract_hyperparameter_results({"c": _agg()}, "m", param_extractor=123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="param_extractor must be callable"):
        extract_hyperparameter_results({}, "m", param_extractor=123)  # type: ignore[arg-type]


def test_experiment_surfaces_still_accept_valid_inputs() -> None:
    agg = _agg()
    mean, _, _ = get_metric_timeseries(agg, "m")
    assert mean.tolist() == [2.0, 3.0]
    assert get_final_performance({"c": agg}, "m", window=1)["c"][0] == 3.0
    assert extract_hyperparameter_results({"c": agg}, "m")["c"][0] == 2.5
