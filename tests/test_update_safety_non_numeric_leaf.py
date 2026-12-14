from alberta_framework.core.update_safety import floating_tree_is_finite


def test_non_numeric_leaf_fails_closed():
    assert bool(floating_tree_is_finite({"w": "nan"})) is False
    assert bool(floating_tree_is_finite({"w": None})) is False
    assert bool(floating_tree_is_finite({"w": 1.0, "n": 3, "b": True})) is True
