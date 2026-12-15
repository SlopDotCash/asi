import pytest

from alberta_framework.utils.experiments import run_multi_seed_experiment


@pytest.mark.parametrize(
    "kwargs",
    [
        {"parallel": "false"},
        {"parallel": 1},
        {"show_progress": "no"},
        {"n_jobs": 0},
        {"n_jobs": 2.0},
        {"n_jobs": True},
    ],
)
def test_a_mistyped_parallel_flag_is_refused_before_any_run(kwargs):
    with pytest.raises(ValueError):
        run_multi_seed_experiment([], **kwargs)


def test_plain_flags_still_run():
    assert run_multi_seed_experiment([], parallel=False, n_jobs=1,
                                     show_progress=False) == {}
