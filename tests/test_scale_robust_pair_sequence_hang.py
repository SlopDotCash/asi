"""Scale-robust pair sequences reject oversized host collections before traversal."""

from __future__ import annotations

import pytest

from alberta_framework.evaluation.scale_robust_feature import (
    _MAX_INTEGER_PAIRS,
    CONDITION_PRIMARY,
    ConditionSeedRecord,
    count_relevant_context_pairs,
    count_relevant_context_pairs_by_task,
)

pytestmark = pytest.mark.unit

_PAIR = (0, 12)


class _HostileMeta(type):
    calls = 0

    def __eq__(cls, other: object) -> bool:
        del other
        cls.calls += 1
        raise AssertionError("hostile metaclass equality must not run")

    def __hash__(cls) -> int:
        cls.calls += 1
        raise AssertionError("hostile metaclass hashing must not run")


class _HostileSequence(tuple[object, ...], metaclass=_HostileMeta):
    pass


def test_frozen_pair_count_bound() -> None:
    assert _MAX_INTEGER_PAIRS == 4096


def test_last_fit_pair_count_is_accepted() -> None:
    pairs = (_PAIR,) * _MAX_INTEGER_PAIRS
    record = ConditionSeedRecord(
        seed=0,
        condition=CONDITION_PRIMARY,
        phases=(),
        end_segment_5_active_pairs=pairs,
        end_segment_7_active_pairs=(),
        final_active_pairs=(),
    )
    assert len(record.end_segment_5_active_pairs) == _MAX_INTEGER_PAIRS
    assert count_relevant_context_pairs(pairs) == 1
    assert count_relevant_context_pairs_by_task(pairs) == (1, 0)
    assert count_relevant_context_pairs(list(pairs)) == 1
    assert count_relevant_context_pairs_by_task(list(pairs)) == (1, 0)


def test_condition_record_rejects_oversized_pairs_before_inspecting_elements() -> None:
    pairs = (object(),) * (_MAX_INTEGER_PAIRS + 1)
    with pytest.raises(ValueError, match="4096-pair limit"):
        ConditionSeedRecord(
            seed=0,
            condition=CONDITION_PRIMARY,
            phases=(),
            end_segment_5_active_pairs=pairs,  # type: ignore[arg-type]
            end_segment_7_active_pairs=(),
            final_active_pairs=(),
        )


def test_pair_counters_reject_oversized_pairs_before_inspecting_elements() -> None:
    pairs = [object()] * (_MAX_INTEGER_PAIRS + 1)
    with pytest.raises(ValueError, match="4096-pair limit"):
        count_relevant_context_pairs(pairs)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="4096-pair limit"):
        count_relevant_context_pairs_by_task(pairs)  # type: ignore[arg-type]


def test_pair_admission_rejects_hostile_sequence_without_type_hooks() -> None:
    _HostileMeta.calls = 0
    hostile = _HostileSequence((_PAIR,))
    with pytest.raises(TypeError, match="exact tuple or list"):
        count_relevant_context_pairs(hostile)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="exact tuple or list"):
        count_relevant_context_pairs_by_task(hostile)  # type: ignore[arg-type]
    assert _HostileMeta.calls == 0


def test_pair_counters_reject_hostile_nested_values_before_comparison() -> None:
    class HostileInt(int):
        def __lt__(self, other: object) -> bool:
            del other
            raise AssertionError("hostile comparison must not run")

        def __hash__(self) -> int:
            raise AssertionError("hostile hashing must not run")

    pairs = ((HostileInt(0), 12),)
    with pytest.raises(ValueError, match="must contain integers"):
        count_relevant_context_pairs(pairs)
    with pytest.raises(ValueError, match="must contain integers"):
        count_relevant_context_pairs_by_task(pairs)


@pytest.mark.parametrize(
    "counter", [count_relevant_context_pairs, count_relevant_context_pairs_by_task]
)
@pytest.mark.parametrize("name", ["relevant_dim", "input_dim"])
def test_pair_counters_reject_hostile_dimensions_without_comparison_hooks(
    counter: object, name: str
) -> None:
    class HostileInt(int):
        calls = 0

        def __lt__(self, other: object) -> bool:
            del other
            type(self).calls += 1
            raise AssertionError("hostile comparison must not run")

    arguments = {name: HostileInt(8 if name == "relevant_dim" else 12)}
    with pytest.raises(TypeError, match=rf"{name} must be an exact int"):
        counter((_PAIR,), **arguments)  # type: ignore[operator]
    assert HostileInt.calls == 0


def test_pair_counters_ignore_negative_relevant_channels() -> None:
    pairs = ((-1, 12), (-2, 13), (0, 12))
    assert count_relevant_context_pairs(pairs) == 1
    assert count_relevant_context_pairs_by_task(pairs) == (1, 0)


def test_pair_counter_total_counts_only_the_two_context_cues() -> None:
    pairs = ((0, 14), (0, 99), (0, 12))
    assert count_relevant_context_pairs(pairs) == 1
    assert count_relevant_context_pairs_by_task(pairs) == (1, 0)


def test_pair_counter_total_equals_sum_of_by_task_counts() -> None:
    pairs = ((-1, 12), (0, 14), (1, 13), (2, 12), (8, 12), (0, 8))
    by_task = count_relevant_context_pairs_by_task(pairs)
    assert by_task == (1, 1)
    assert count_relevant_context_pairs(pairs) == sum(by_task)
