"""Hostile-input gates for ``metrics_to_dicts`` in core.learners.

The converter iterated whatever it was given: string rows were parsed
character-by-character into metrics, ``normalized="yes"``/``[]`` picked
the schema by truthiness, a 2-column array silently duplicated its last
column into ``mean_step_size`` (JAX index clamping), a 5-column array
dropped the extra column, and ``normalized=True`` on 3 columns silently
omitted ``normalizer_mean_var``.
"""

import jax.numpy as jnp
import pytest

from alberta_framework.core.learners import metrics_to_dicts

METRICS4 = jnp.array([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]])


@pytest.mark.parametrize(
    "metrics",
    [
        ["123", "456"],
        {0: [1, 2, 3], 1: [4, 5, 6]},
        [[1.0, 2.0, 3.0]],
        None,
        5,
        jnp.ones((3,)),
        jnp.ones((2, 2)),
        jnp.ones((2, 5)),
        jnp.ones((2, 3), dtype=jnp.bool_),
        jnp.ones((2, 3), dtype=jnp.complex64),
    ],
)
def test_metrics_to_dicts_rejects_hostile_containers(metrics):
    with pytest.raises(ValueError, match="metrics"):
        metrics_to_dicts(metrics)


@pytest.mark.parametrize("normalized", ["yes", 1, [], None])
def test_metrics_to_dicts_rejects_non_bool_normalized(normalized):
    with pytest.raises(ValueError, match="normalized"):
        metrics_to_dicts(METRICS4, normalized=normalized)


def test_metrics_to_dicts_normalized_requires_four_columns():
    with pytest.raises(ValueError, match="normalized"):
        metrics_to_dicts(METRICS4[:, :3], normalized=True)


def test_metrics_to_dicts_valid_inputs_unchanged():
    assert metrics_to_dicts(METRICS4[:, :3]) == [
        {"squared_error": 1.0, "error": 2.0, "mean_step_size": 3.0},
        {"squared_error": 5.0, "error": 6.0, "mean_step_size": 7.0},
    ]
    assert metrics_to_dicts(METRICS4, normalized=True)[0]["normalizer_mean_var"] == 4.0
    # Four columns without the flag keep the historical ignore-extra shape.
    assert "normalizer_mean_var" not in metrics_to_dicts(METRICS4)[0]
    assert metrics_to_dicts(jnp.zeros((0, 3))) == []
